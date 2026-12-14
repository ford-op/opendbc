"""BluePilot (bp-full): Veoneer TriCore ACC command, F-150 auto-resume, and ACC target speed.

Used on F-150 2021-23 and F-150 Lightning (Veoneer TriCore ABS):
- AccCommandVeoneer: split-range ACC command deciding propulsion vs brake handover from PCM/ABS
  feedback (PrplTqMnSat_B_Actl, AccBrkTotTqMn_B_Actl, AccBrkActv_B_Actl, VehLongOvrGnd_A_Est),
  never commanding propulsion and braking simultaneously.
- AutoResumeExt: F-150 2021-23 zero-button PCM standstill hold release via ACCDATA.AccAutoResum_D_Rq
  (1 -> 2 with AccStopStat_B_Rq = 0), keeping 0x083 RES button presses as a 0.30 s fallback.
- AccTargetSpeed: rate-limited AccVeh_V_Trg (<= 0.5 km/h per 50 Hz frame) tracking set speed free-running
  and min(set speed, plan speed) behind a lead.
"""
# ---- plain-English guide ----
# This module runs inside the 50 Hz longitudinal loop (CarController.update in opendbc/car/ford/carcontroller.py)
# whenever the opt-in ford_firmware_long setting is enabled on a Veoneer TriCore Ford (2021-23 F-150, F-150 Lightning).
# It has three independent control blocks:
#   1. AccCommandVeoneer: a split-range controller turning openpilot's single acceleration setpoint (m/s^2) into
#      mutually exclusive propulsion (AccPrpl_A_Rq) and brake (AccBrkTot_A_Rq, AccBrkDecel_B_Rq, AccStopStat_B_Rq)
#      signals on ACCDATA (0x186), gated by PCM/ABS feedback from EngBrakeData (0x165) and DesiredTorqBrk (0x213).
#   2. AutoResumeExt: releases standstill hold on 2021-23 F-150 via ACCDATA (0x186) AccAutoResum_D_Rq (1 -> 2)
#      while holding back Steering_Data_FD1 (0x083) RES button presses for 0.30 s as a fallback.
#   3. AccTargetSpeed: rate-limits the target speed AccVeh_V_Trg (km/h) sent on ACCDATA (0x186) to 0.5 km/h per frame.
# ---------------------------------
import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.ford.values import CAR, CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.acc_continental import ACCEL_MEAS_MAX_VALID

# Speed-indexed coasting threshold (m/s -> m/s^2): mild deceleration gentler than this stays on engine braking/coast.
COAST_BP, COAST_V = [1.0, 2.2, 4.2, 9.7, 27.8, 38.9, 52.8], [0.0, 0.0, 0.0, -0.05, -0.10, -0.15, -0.30]
# Minimum time (s) in propulsion by speed (m/s) before PCM PrplTqMnSat_B_Actl (0x165) alone may latch braking.
PROPULSION_MIN_TIME_BP, PROPULSION_MIN_TIME_V = [0.0, 5.0, 15.0], [0.0, 0.0, 0.7]
# Integrated deceleration shortfall threshold (m/s) by speed (m/s) that latches braking when coasting is not enough.
SHORTFALL_BP, SHORTFALL_V = [0.0, 2.0], [5.0, 0.15]
SHORTFALL_OFFSET = 0.05  # m/s^2 deadband subtracted before integrating accel shortfall so noise does not latch braking
SHORTFALL_HOLD_TIME, SHORTFALL_HOLD_ACCEL = 0.2, 0.1  # s / m/s^2: clear shortfall briefly after positive accel requests
BRAKE_RELEASE_MARGIN = 0.2  # m/s^2 hysteresis: setpoint must exceed measured accel by this before releasing braking
BRAKE_ABOVE_MEASURED, BRAKE_ABOVE_MEASURED_TIME = 0.7, 0.8  # m/s^2 / s: fallback release if brake cmd sits above measured
# Speed-dependent lower brake clamp (m/s -> m/s^2): soft near rest, ACCEL_MIN (-3.5 m/s^2) above 1.9 m/s.
BRAKE_MIN_BP, BRAKE_MIN_V = [0.0, 1.9], [-0.1, CarControllerParams.ACCEL_MIN]
# Speed-dependent upward brake release rate limit (m/s -> m/s^3) to avoid abrupt brake drop-off.
BRAKE_RISE_BP, BRAKE_RISE_V = [0.5, 1.0, 10.0, 25.0, 40.0, 55.0], [0.5, 3.5, 3.0, 2.7, 2.4, 2.3]
LAUNCH_END_SPEED = 2.0  # m/s: leave standstill launch state once rolling past this speed

AUTO_RESUME_OFF = 0      # ACCDATA (0x186) AccAutoResum_D_Rq: idle
AUTO_RESUME_PENDING = 1  # ACCDATA (0x186) AccAutoResum_D_Rq: armed while stopped, waiting for resume trigger
AUTO_RESUME_ACTIVE = 2   # ACCDATA (0x186) AccAutoResum_D_Rq: actively releasing standstill hold
AUTO_RESUME_MIN_PENDING_TIME = 0.10  # s minimum Pending dwell before 1 -> 2 transition
AUTO_RESUME_FALLBACK_FRAMES = round(0.30 / DT_CTRL)  # 0.30 s at 100 Hz before 0x083 RES fallback

ACC_TARGET_SPEED_MAX = 255.5  # km/h (9-bit 0.5 km/h signal ceiling on ACCDATA 0x186 AccVeh_V_Trg)
ACC_TARGET_SPEED_STEP = 0.5   # km/h max step per 50 Hz ACCDATA frame (25 km/h/s rate limit)


class AccCommandVeoneer:
  # ---- plain-English guide ----
  # Split-range longitudinal actuator controller for Veoneer TriCore ABS (2021-23 F-150 & F-150 Lightning).
  # Runs at 50 Hz and outputs (gas, brake_accel, decel_bit, stop_bit) for ACCDATA (0x186). Propulsion and braking
  # are kept strictly mutually exclusive using a hysteresis latch driven by PCM/ABS feedback.
  # ---------------------------------
  """Veoneer TriCore split-range ACC command (2021-23 F-150 & F-150 Lightning)."""

  def __init__(self, accel_min: float = CarControllerParams.ACCEL_MIN,
               accel_max: float = CarControllerParams.ACCEL_MAX):
    self.accel_min = accel_min  # m/s^2 lower acceleration clamp (panda safety limit)
    self.accel_max = accel_max  # m/s^2 upper acceleration clamp (panda safety limit)
    self.dt = DT_CTRL * CarControllerParams.ACC_CONTROL_STEP  # s per 50 Hz step (0.02 s)
    self.brake_request = False  # True while the braking branch of the split-range latch is active
    self.brake_accel = 0.0  # m/s^2 last rate-limited brake deceleration command
    self.shortfall = 0.0  # m/s integrated accel deficit while waiting to hand over from coast to brake
    self.time_since_accel_request = SHORTFALL_HOLD_TIME  # s elapsed since last positive accel request
    self.propulsion_time = 0.0  # s spent continuously in propulsion
    self.brake_above_frames = 0  # 50 Hz frames where brake command stayed well above measured accel
    self.stopping_last = False  # True if the previous 50 Hz frame was in stopping state
    self.launch = False  # True while pulling away from a complete stop

  def brake_min(self, v_ego: float) -> float:
    # Lower deceleration limit (m/s^2) at current speed v_ego (m/s), clamped inside safety accel_min.
    return max(float(np.interp(v_ego, BRAKE_MIN_BP, BRAKE_MIN_V)), self.accel_min)

  def reset(self) -> None:
    # Clear brake latch, shortfall integrator, and handover timers when disengaging or leaving stop.
    self.brake_request = False
    self.shortfall = 0.0
    self.propulsion_time = 0.0
    self.brake_above_frames = 0

  def _update_brake_latch(self, accel: float, v_ego: float, accel_meas: float,
                          accel_meas_valid: bool, feedback: dict, is_coasting: bool = False) -> None:
    # ---- plain-English guide ----
    # Decides whether to latch into braking or release back to propulsion/coasting using hysteresis:
    # - When Coast Downhills is active with accel >= 0.0, releases the brake latch immediately and suppresses re-latching.
    # - Latches braking when setpoint is below the coasting curve AND either PCM reports minimum propulsion torque
    #   (EngBrakeData 0x165 PrplTqMnSat_B_Actl) after propulsion dwell, or integrated decel shortfall crosses threshold.
    # - Releases braking when setpoint rises BRAKE_RELEASE_MARGIN above measured accel AND ABS reports minimum brake
    #   torque (DesiredTorqBrk 0x213 AccBrkTotTqMn_B_Actl) or brake command has sat above measured accel for 0.8 s.
    # ---------------------------------
    if accel > SHORTFALL_HOLD_ACCEL:  # positive accel demand: restart quiet hold timer so brief dips do not integrate
      self.time_since_accel_request = 0.0
    else:  # otherwise count up to SHORTFALL_HOLD_TIME (0.2 s)
      self.time_since_accel_request = min(self.time_since_accel_request + self.dt, SHORTFALL_HOLD_TIME)

    if is_coasting and accel >= 0.0:  # Coast Downhills releases brake latch immediately and suppresses re-latching
      self.brake_request = False
      self.shortfall = 0.0
      self.brake_above_frames = 0
    elif not self.brake_request:  # currently in propulsion/coast: check whether braking must latch
      if self.time_since_accel_request < SHORTFALL_HOLD_TIME:  # still within post-accel holdout: keep shortfall at zero
        self.shortfall = 0.0
      elif accel_meas_valid:  # integrate deceleration deficit (m/s) beyond the deadband
        self.shortfall = max(0.0, self.shortfall + (accel_meas - accel - SHORTFALL_OFFSET) * self.dt)
      below_coasting = (not accel_meas_valid or accel < accel_meas) and accel < np.interp(v_ego, COAST_BP, COAST_V)
      propulsion_at_min = feedback["propulsion_at_min"] and self.propulsion_time >= np.interp(
        v_ego, PROPULSION_MIN_TIME_BP, PROPULSION_MIN_TIME_V)
      if below_coasting and (propulsion_at_min or self.shortfall >= np.interp(v_ego, SHORTFALL_BP, SHORTFALL_V)):
        self.brake_request = True
        self.brake_accel = accel
    elif accel_meas_valid and accel > accel_meas + BRAKE_RELEASE_MARGIN and (
      feedback["brake_at_min"] or self.brake_above_frames * self.dt >= BRAKE_ABOVE_MEASURED_TIME - self.dt / 2
    ):  # currently braking and setpoint rose above measured accel with brakes unloaded: release back to propulsion
      self.brake_request = False
      self.shortfall = 0.0
      self.brake_above_frames = 0

  def update(self, long_active: bool, accel: float, v_ego: float, stopping: bool, standstill: bool,
             feedback: dict, is_coasting: bool = False) -> tuple[float, float, bool, bool]:
    # ---- plain-English guide ----
    # One 50 Hz step of the split-range controller. Returns (gas, brake_accel, decel_bit, stop_bit) for ACCDATA (0x186):
    # - Inactive or standstill: send INACTIVE_GAS and zero brake bits.
    # - Stopping: send INACTIVE_GAS, clamped brake accel, decel_bit=True, stop_bit=True.
    # - Braking latched: rate-limit upward brake release and keep gas at INACTIVE_GAS.
    # - Propulsion: wait until ABS clears brake_active / sets brake_at_min (unless launching), then send gas >= MIN_GAS.
    # ---------------------------------
    """50 Hz ACCDATA step: returns (gas, brake_accel, decel_bit, stop_bit)."""
    gas = CarControllerParams.INACTIVE_GAS  # m/s^2 sentinel (-5.0) meaning "no propulsion request"
    if not long_active:  # openpilot longitudinal disengaged: reset state and send neutral frame
      self.reset()
      self.launch = False
      return gas, 0.0, False, False

    accel = float(np.clip(accel, self.accel_min, self.accel_max))  # clamp setpoint to safety limits (m/s^2)
    accel_meas = feedback["accel"]  # DesiredTorqBrk (0x213) VehLongOvrGnd_A_Est (m/s^2)
    accel_meas_valid = abs(accel_meas) < ACCEL_MEAS_MAX_VALID  # reject Fault/Unknown/uninitialized sentinel values
    brake_min = self.brake_min(v_ego)  # speed-dependent lower deceleration limit (m/s^2)

    if stopping:  # openpilot requests a stop: hold stop_bit and decel_bit high with clamped brake command
      self.reset()
      self.brake_request = self.stopping_last = True
      self.launch = feedback["stopped"]  # arm launch handover if ABS already reports vehicle stopped
      self.brake_accel = max(min(accel, 0.0), brake_min)
      return gas, self.brake_accel, True, True
    if self.stopping_last:  # first frame leaving stopping: clear stop latch so launch can begin cleanly
      self.stopping_last = False
      self.reset()
    if self.launch and (feedback["brake_active"] or feedback["brake_at_min"] or v_ego > LAUNCH_END_SPEED):
      # Exit launch bypass once brakes confirm release or vehicle rolls past 2.0 m/s
      self.launch = False

    if standstill:  # PCM standstill flag active: hold neutral output while waiting for auto-resume
      self.propulsion_time = 0.0
      return gas, 0.0, False, False

    self._update_brake_latch(accel, v_ego, accel_meas, accel_meas_valid, feedback, is_coasting=is_coasting)

    if self.brake_request:  # braking branch: rate-limit upward release (m/s^3) and hold gas inactive
      self.brake_accel = min(accel, self.brake_accel + float(np.interp(v_ego, BRAKE_RISE_BP, BRAKE_RISE_V)) * self.dt)
      self.brake_accel = max(self.brake_accel, brake_min)
      if accel_meas_valid:  # count frames where brake setpoint sits well above measured accel (fallback release timer)
        self.brake_above_frames = self.brake_above_frames + 1 if self.brake_accel > accel_meas + BRAKE_ABOVE_MEASURED else 0
      self.propulsion_time = 0.0
      self.launch = False
      return gas, self.brake_accel, True, False

    if not self.launch and (feedback["brake_active"] or not feedback["brake_at_min"]):
      # Wait for ABS brakes to finish unloading before commanding engine torque
      self.propulsion_time = 0.0
      return gas, 0.0, False, False
    self.propulsion_time += self.dt  # accumulate continuous propulsion dwell (s)
    return max(accel, CarControllerParams.MIN_GAS), 0.0, False, False


class AutoResumeExt:
  # ---- plain-English guide ----
  # Zero-button standstill hold release for 2021-23 F-150. While stopped, it arms ACCDATA (0x186) AccAutoResum_D_Rq = 1
  # (Pending) for at least 0.10 s, then pulses AccAutoResum_D_Rq = 2 (Active) with AccStopStat_B_Rq = 0 when openpilot
  # requests resume, suppressing Steering_Data_FD1 (0x083) RES button presses for 0.30 s before allowing button fallback.
  # ---------------------------------
  """F-150 2021-23 zero-button PCM standstill hold release via ACCDATA.AccAutoResum_D_Rq (1 -> 2
  with AccStopStat_B_Rq = 0), retaining 0x083 RES button presses as a 0.30 s fallback."""

  def __init__(self, CP):
    # Enable only on 2021-23 F-150 running openpilot longitudinal control
    self.enabled = bool(CP.openpilotLongitudinalControl) and CP.carFingerprint == CAR.FORD_F_150_MK14
    self.pending_time = 0.0  # s spent in Pending (AccAutoResum_D_Rq = 1)
    self.active_frames = 0   # 100 Hz frames spent in Active (AccAutoResum_D_Rq = 2)
    self.active = False      # True while commanding 1 -> 2 hold release

  def suppress_resume_button(self, CC, CS) -> bool:
    """100 Hz button step: arm active 1 -> 2 release and suppress 0x083 RES for 0.30 s before fallback."""
    armed = self.enabled and self.pending_time >= AUTO_RESUME_MIN_PENDING_TIME - 1e-6
    self.active = armed and bool(CC.longActive) and bool(CC.cruiseControl.resume) and bool(CS.out.cruiseState.standstill)
    suppress = self.active and self.active_frames < AUTO_RESUME_FALLBACK_FRAMES
    self.active_frames = self.active_frames + 1 if self.active else 0
    return suppress

  def update_acc(self, CC, CS, stopping: bool) -> tuple[int, bool]:
    """50 Hz ACC step: returns (AccAutoResum_D_Rq, acc_stopping)."""
    if not self.enabled:  # non-F-150 or stock ACC: pass stopping through unchanged with AccAutoResum_D_Rq = 0
      return AUTO_RESUME_OFF, stopping
    if not CC.longActive:  # longitudinal disengaged: reset Pending dwell
      self.pending_time = 0.0
      return AUTO_RESUME_OFF, stopping
    if self.active:  # active release: send AccAutoResum_D_Rq = 2 and clear AccStopStat_B_Rq
      return AUTO_RESUME_ACTIVE, False
    if (stopping and CS.acc_feedback["stopped"]) or (CS.out.cruiseState.standstill and not CC.cruiseControl.resume):
      # Stopped or held at standstill: send Pending (1) and accumulate dwell up to 0.10 s
      self.pending_time = min(self.pending_time + DT_CTRL * CarControllerParams.ACC_CONTROL_STEP,
                              AUTO_RESUME_MIN_PENDING_TIME)
      return AUTO_RESUME_PENDING, stopping
    self.pending_time = 0.0  # rolling normally: return to Off (0)
    return AUTO_RESUME_OFF, stopping


class AccTargetSpeed:
  # ---- plain-English guide ----
  # Computes ACCDATA (0x186) AccVeh_V_Trg (km/h) at 50 Hz. Tracks set speed when clear ahead (or on Explorer while
  # asking for real acceleration > 0.1 m/s^2 so the PCM downshifts behind a lead), or min(set, plan) speed behind a
  # lead, rate-limited to 0.5 km/h per frame (25 km/h/s) so the PCM sees smooth target transitions.
  # ---------------------------------
  """AccVeh_V_Trg: openpilot's set speed (or min(set speed, planned speed) behind a lead; on Explorer only while
  no real acceleration > 0.1 m/s^2 is requested), in km/h, rate-limited to ACC_TARGET_SPEED_STEP per 50 Hz frame."""

  def __init__(self, set_speed_while_accelerating: bool = False):
    self.last: float | None = None  # km/h previous output for 0.5 km/h per-frame rate limit
    self.set_speed_while_accelerating = set_speed_while_accelerating  # Explorer: climb to set speed while accelerating

  def update(self, set_speed: float, plan_speed: float, lead: bool, accel: float = 0.0) -> float:
    following = lead and not (self.set_speed_while_accelerating and accel > SHORTFALL_HOLD_ACCEL)
    target = min(set_speed, plan_speed) if following else set_speed  # m/s: follow plan speed when behind a lead
    target = float(np.clip(target * CV.MS_TO_KPH, 0.0, ACC_TARGET_SPEED_MAX))  # convert to km/h and clamp to 9-bit range
    if self.last is not None:  # rate-limit target speed to +/- 0.5 km/h per 50 Hz frame
      target = float(np.clip(target, self.last - ACC_TARGET_SPEED_STEP, self.last + ACC_TARGET_SPEED_STEP))
    self.last = target
    return target
