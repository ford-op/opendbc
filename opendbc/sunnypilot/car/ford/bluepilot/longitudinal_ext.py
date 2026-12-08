"""
BluePilot (full BluePilot only): Ford highway following, from BluePilot 7.

On top of upstream's accel/gas, above 50 mph (off again below 45) it classifies the lead as gaining,
pacing or trailing and limits gas and accel for each, rate-limits the start of braking unless a
collision is close, and replaces upstream's brake request with separate brake and pre-charge
hysteresis. Applies only while openpilot longitudinal is active.

Called at 50 Hz from the longitudinal block of opendbc/car/ford/carcontroller.py. The lead comes
from CarControlSP.leadOne (sunnypilot copies radarState.leadOne into it); the settings from
CarControlSP.params (BPX_LONG_PARAMS), which the host publishes.
"""
import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.carlog import carlog
from opendbc.car.ford.values import CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.published import published_bool

# The F-150 2021-23 under the core's ACC command (carcontroller.py AccCommand), fork only: braking to the ABS's own clamp
# (PL34-2D053-CD, executed: -5.0 m/s^2 up to 5 m/s, -4.5 at 10, -4.0 at 15, -3.5 from 20 m/s) instead of comma's -3.5.
# The panda's floor (safety/modes/ford.h ford_min_accel) is the same line on the highest recent speed in AccBrkTot_A_Rq
# steps, so the command stays a step and 1 m/s of speed above it
FORK_ACCEL_MIN = -4.99
FORK_FLOOR_SPEED_MARGIN = 1.0  # m/s: the panda reads the highest of its recent speed samples
ACCEL_STEP = 0.0039  # AccBrkTot_A_Rq resolution, m/s^2


def fork_brake_floor(v_ego: float) -> float:
  """The panda's floor at v_ego + the margin, as ford_min_accel computes it, one step above, m/s^2"""
  below = min(max(20000 - int((v_ego + FORK_FLOOR_SPEED_MARGIN) * 1000), 0), 15000)
  raw = 4231 - (below * 384) // 15000
  return max(raw * ACCEL_STEP - 20.0 + ACCEL_STEP, FORK_ACCEL_MIN)


class PitchLogExt:
  """For each hand-back from braking to propulsion, logs openpilot's pitch estimate beside what the truck then does for
  3 s (the wanted and measured acceleration, aEgo, the gas sent, the speed), as one carlog line. A slope term on the gas
  after braking would rest on this pitch; one drive's lines show how good it is (the term is not in the build)"""
  WINDOW_S = 3.0
  FIELDS = ("pitch", "accel_wanted", "accel_measured", "a_ego", "gas", "v_ego")

  def __init__(self):
    self.braking_last = False
    self.samples: list | None = None

  def update(self, CC, CS, braking: bool, gas: float) -> None:
    if self.samples is not None and (braking or len(self.samples) * DT_CTRL * CarControllerParams.ACC_CONTROL_STEP >= self.WINDOW_S):
      carlog.info({"event": "ford_lon_handback", "dt": DT_CTRL * CarControllerParams.ACC_CONTROL_STEP, "fields": self.FIELDS,
                   "samples": self.samples})
      self.samples = None
    if self.braking_last and not braking:
      self.samples = []
    self.braking_last = braking
    if self.samples is not None:
      pitch = round(float(CC.orientationNED[1]), 4) if len(CC.orientationNED) == 3 else None
      self.samples.append((pitch, round(float(CC.actuators.accel), 3), round(float(CS.acc_feedback["accel"]), 3),
                           round(float(CS.out.aEgo), 3), round(float(gas), 3), round(float(CS.out.vEgo), 2)))

# setting: BP7's default when the host doesn't publish it
BPX_LONG_PARAMS = {
  "disable_BP_long_UI": False,
  "disable_downhill_comp_UI": False,
}

MAX_URBAN_SPEED_MPH = 45.0
FOLLOWING_ACCEL_ROC = 0.002  # max accel change per step in following mode

# brake and pre-charge hysteresis, m/s^2
BRAKE_ACTUATE_TARGET = -0.14
BRAKE_ACTUATE_RELEASE = -0.06
PRECHARGE_ACTUATE_TARGET = -0.12
PRECHARGE_ACTUATE_RELEASE = -0.06


class LongitudinalExt:
  def __init__(self):
    self.bp_accel_last = 0.0
    self.bp_speed_allow = False
    self.op_brake_actuate_last = False

  def update(self, CC, CC_SP, CS, op_accel: float, op_gas: float, accel_due_to_pitch: float):
    """Returns (accel, gas, brake_actuate, precharge_actuate) for the ACCDATA message."""
    disable_bp_long = published_bool(CC_SP, "disable_BP_long_UI", BPX_LONG_PARAMS)
    if published_bool(CC_SP, "disable_downhill_comp_UI", BPX_LONG_PARAMS) and accel_due_to_pitch < 0:
      accel_due_to_pitch = 0.

    accel_pitch_compensated = op_accel + accel_due_to_pitch
    op_brake_actuate = self.op_brake_actuate_last
    if accel_pitch_compensated > BRAKE_ACTUATE_RELEASE or not CC.longActive:
      op_brake_actuate = False
    elif accel_pitch_compensated < BRAKE_ACTUATE_TARGET:
      op_brake_actuate = True

    # speed deadband: engage above 50 mph, disallow below 45 mph
    v_ego_mph = CS.out.vEgo * 2.23694
    if v_ego_mph > MAX_URBAN_SPEED_MPH + 5:
      self.bp_speed_allow = True
    if v_ego_mph < MAX_URBAN_SPEED_MPH:
      self.bp_speed_allow = False

    accel, gas = op_accel, op_gas
    brake_actuate = precharge_actuate = op_brake_actuate
    if not disable_bp_long:
      lead = CC_SP.leadOne if CC_SP.leadOne.status else None
      v_ego = max(CS.out.vEgo, 0.5)
      lead_time_sec = 999.0
      v_rel = v_lead = 0.0
      if lead is not None:
        v_rel, v_lead = float(lead.vRel), float(lead.vLead)
        if lead.dRel > 0:
          lead_time_sec = float(lead.dRel) / v_ego
      lead_time_sec = float(np.clip(lead_time_sec, 0.0, 999.0))

      ttc_sec = 120.0
      if lead is not None:
        ttc_sec = float(lead.dRel) / -v_rel if (lead.dRel > 0 and v_rel < 0) else 60.0
      ttc_sec = float(np.clip(ttc_sec, 0.2, 120.0))

      # gas/accel limits by lead state: gaining, pacing or trailing
      min_gas = max_gas = op_gas
      min_accel = max_accel = op_accel
      if lead is not None:
        if v_rel < -0.1:  # gaining: no gas within 1.5 s
          if lead_time_sec < 1.5:
            min_gas = max_gas = 0.0
        elif v_rel <= 0.1:  # pacing: capped gas
          min_gas, max_gas = 0.0, 0.2 + accel_due_to_pitch
      else:
        # BP7 behavior, kept for the port: with no lead, accel is held at 0 (no braking) while BP
        # longitudinal applies (#16 follow-up)
        min_accel = max_accel = 0

      bp_gas = float(np.clip(op_gas, min_gas, max_gas))
      bp_accel = float(np.clip(op_accel, min_accel, max_accel))

      # dampen the initial brake hit unless a collision is close
      if ttc_sec > 8.0 and lead_time_sec > 0.5:
        bp_accel = float(np.clip(bp_accel, self.bp_accel_last - FOLLOWING_ACCEL_ROC, 999))

      bp_brake_actuate = bp_accel < BRAKE_ACTUATE_TARGET
      bp_precharge_actuate = bp_accel < PRECHARGE_ACTUATE_TARGET

      apply_bp_long = (self.bp_speed_allow and not CS.out.gasPressed and not CS.out.brakePressed and
                       (lead is None or v_lead * 2.23694 > 40.0))
      if apply_bp_long and CC.longActive:
        accel, gas = bp_accel, bp_gas
        brake_actuate, precharge_actuate = bp_brake_actuate, bp_precharge_actuate
      self.bp_accel_last = bp_accel

    # no brake and gas at the same time; pre-charge set and cleared with the brake request, as Ford's camera does
    if brake_actuate:
      gas = CarControllerParams.INACTIVE_GAS
    precharge_actuate = brake_actuate

    # clip to the panda's ACCDATA limits
    accel = float(np.clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
    if gas != CarControllerParams.INACTIVE_GAS:
      gas = float(np.clip(gas, CarControllerParams.MIN_GAS, CarControllerParams.ACCEL_MAX))

    self.op_brake_actuate_last = op_brake_actuate
    return accel, gas, brake_actuate, precharge_actuate
