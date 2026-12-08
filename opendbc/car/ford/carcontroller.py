import math
import numpy as np
from opendbc.can import CANPacker
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, Bus, DT_CTRL, apply_hysteresis, structs
from opendbc.car.ford import fordcan
from opendbc.car.ford.values import CarControllerParams, FordFlags, CAR
from opendbc.car.interfaces import CarControllerBase, V_CRUISE_MAX
from opendbc.safety import ALTERNATIVE_EXPERIENCE  # BluePilot
from opendbc.bluepilot_lateral.hosts.sunnypilot.lateral import BluePilotLateral  # BluePilot
from opendbc.bluepilot_lateral.core.values_ext import FordLateralFlagsSP  # BluePilot
from opendbc.bluepilot_lateral.can.fordcan_ext import with_angle_mode_bits  # BluePilot
from opendbc.sunnypilot.car.ford.bluepilot import fordcan_ext  # BluePilot (bp-full)
from opendbc.sunnypilot.car.ford.bluepilot.longitudinal_ext import FORK_ACCEL_MIN, LongitudinalExt, PitchLogExt, \
  fork_brake_floor  # BluePilot (bp-full)
from opendbc.sunnypilot.car.ford.bluepilot.icbm import IcbmExt, SetSpeedStepExt  # BluePilot (bp-full)
from opendbc.sunnypilot.car.ford.bluepilot.hud_ext import HudExt  # BluePilot (bp-full)
from opendbc.sunnypilot.car.ford.bluepilot.lka_ext import LkaExt  # BluePilot (bp-full)
from opendbc.sunnypilot.car.ford.bluepilot import turn_request  # BluePilot (bp-full)

LongCtrlState = structs.CarControl.Actuators.LongControlState
VisualAlert = structs.CarControl.HUDControl.VisualAlert

def anti_overshoot(apply_curvature, apply_curvature_last, v_ego):
  diff = 0.1
  tau = 5  # 5s smooths over the overshoot
  dt = DT_CTRL * CarControllerParams.STEER_STEP
  alpha = 1 - np.exp(-dt / tau)

  lataccel = apply_curvature * (v_ego ** 2)
  last_lataccel = apply_curvature_last * (v_ego ** 2)
  last_lataccel = apply_hysteresis(lataccel, last_lataccel, diff)
  last_lataccel = alpha * lataccel + (1 - alpha) * last_lataccel

  output_curvature = last_lataccel / (max(v_ego, 1) ** 2)

  return float(np.interp(v_ego, [5, 10], [apply_curvature, output_curvature]))


def apply_creep_compensation(accel: float, v_ego: float) -> float:
  creep_accel = np.interp(v_ego, [1., 3.], [0.6, 0.])
  creep_accel = np.interp(accel, [0., 0.2], [creep_accel, 0.])
  accel -= creep_accel
  return float(accel)


# The F-150 2021-23's ACC command, built as its camera (IPMA) builds it, for the ABS (PL34-2D053-CD) and the
# PCM (ML3A-14C204-NSP) as they run it. The tables are the camera's (RJ6T-14H102-BBC with PL3T-14H103-BBN):
# the request must be below the coasting level for the speed before the brakes are asked for
COAST_BP, COAST_V = [1.0, 2.2, 4.2, 9.7, 27.8, 38.9, 52.8], [0.0, 0.0, 0.0, -0.05, -0.10, -0.15, -0.30]
# how long propulsion must have been allowed before the PCM's minimum-torque flag alone may start braking, s
PROPULSION_MIN_TIME_BP, PROPULSION_MIN_TIME_V = [0.0, 5.0, 15.0], [0.0, 0.0, 0.7]
# or: the shortfall of the car's acceleration against the request (less 0.05 m/s^2), summed until this, m/s
SHORTFALL_BP, SHORTFALL_V = [0.0, 2.0], [5.0, 0.15]
SHORTFALL_OFFSET = 0.05
SHORTFALL_HOLD_TIME, SHORTFALL_HOLD_ACCEL = 0.2, 0.1  # the sum restarts for 0.2 s after a request above 0.1 m/s^2
# the brakes are released only once the request is this far above the car's acceleration and the ABS reports
# its ACC torque at the minimum, so there is nothing left for it to ramp out
BRAKE_RELEASE_MARGIN = 0.2
# with the brake bit set, the bit is dropped without that report once the brake request has been more than
# BRAKE_ABOVE_MEASURED above the car's acceleration for BRAKE_ABOVE_MEASURED_TIME. The ABS's ACC monitor (PL34-2D053-CD,
# executed) latches its ACC braking off for the key cycle once its target and its own measured acceleration are
# 1.0 m/s^2 or more apart for 1.5 s on end; one call under 1.0 starts it again, and it counts only while the bit is
# set. Brakes cannot make the car faster, so a request this far above the car's acceleration for this long comes from
# a report that never arrives (AccBrkTotTqMn_B_Actl, whose place in DesiredTorqBrk is read from the ABS, not executed)
# or a car that slows more than asked. The gas still waits for the report, so the car then coasts. 0.7 leaves 0.3 for
# what the ABS's measured acceleration has moved since the one sent to us; 0.8 s, 0.7 s for the frames each way
BRAKE_ABOVE_MEASURED, BRAKE_ABOVE_MEASURED_TIME = 0.7, 0.8
# the lowest brake request by speed: soft for the last half meter per second of a stop, the ABS's own clamp above
BRAKE_MIN_BP, BRAKE_MIN_V = [0.0, 2.7, 5.0, 20.0], [-0.1, -5.0, -5.0, -3.5]
# how fast the brake request may rise while braking, m/s^3: a faster rise makes the ABS drop its torque and reapply
BRAKE_RISE_BP, BRAKE_RISE_V = [0.5, 1.0, 10.0, 25.0, 40.0, 55.0], [0.5, 3.5, 3.0, 2.7, 2.4, 2.3]
# a launch from a stop: the ABS (PL34-2D053-CD, executed) keeps its stop hold on a grade, reporting neither braking nor
# its torque at the minimum, until the drive torque covers the grade, and gives up 3.0 s after the release (the truck
# then rolls back). So when a stop ends with the truck at rest (the ABS's VehStop_D_Stat), the gas goes out with the
# brake bit's drop while the ABS reports that hold: until it reports braking or its torque at the minimum, the brake
# bit is asked again, or this speed (m/s; a host choice, no firmware edge there: the ABS enters its stop hold at about
# 1.11 m/s and reports its release at any speed tried from 1.10 to 2.40, executed). A stop left while still rolling
# keeps the wait: the ABS may still be braking
LAUNCH_END_SPEED = 2.0


class AccCommand:
  """One acceleration in; the gas, brake request and brake bit of ACCDATA out. The brake bit follows what the PCM
  and the ABS report, not a fixed acceleration, and is never sent together with a live gas request."""

  def __init__(self, accel_min: float):
    self.accel_min = accel_min
    self.dt = DT_CTRL * CarControllerParams.ACC_CONTROL_STEP
    self.brake_request = False
    self.brake_accel = 0.0
    self.shortfall = 0.0
    self.time_since_accel_request = SHORTFALL_HOLD_TIME
    self.propulsion_time = 0.0
    self.brake_above_frames = 0
    self.stopping_last = False
    self.launch = False

  def brake_min(self, v_ego: float) -> float:
    return max(float(np.interp(v_ego, BRAKE_MIN_BP, BRAKE_MIN_V)), self.accel_min)

  def reset(self):
    self.brake_request = False
    self.shortfall = 0.0
    self.propulsion_time = 0.0
    self.brake_above_frames = 0

  def update(self, long_active: bool, accel: float, v_ego: float, stopping: bool, standstill: bool,
             feedback: dict) -> tuple[float, float, bool, bool]:
    """Returns the gas, the brake request, the brake bit and the stop request."""
    gas = CarControllerParams.INACTIVE_GAS
    if not long_active:
      self.reset()
      self.launch = False
      return gas, 0.0, False, False

    accel = float(np.clip(accel, self.accel_min, CarControllerParams.ACCEL_MAX))
    accel_meas = feedback["accel"]
    brake_min = self.brake_min(v_ego)

    # Stopping: the brake bit with the stop request. Below 4 km/h the ABS then holds the car, and leaves the hold in
    # 0.1 s once both drop together (1.5 s without the stop request)
    if stopping:
      self.reset()
      self.brake_request = self.stopping_last = True
      self.launch = feedback["stopped"]
      self.brake_accel = max(min(accel, 0.0), brake_min)
      return gas, self.brake_accel, True, True
    if self.stopping_last:
      self.stopping_last = False
      self.reset()
    if self.launch and (feedback["brake_active"] or feedback["brake_at_min"] or v_ego > LAUNCH_END_SPEED):
      self.launch = False

    # After 4 s at a standstill the PCM holds the car and only the resume button brings propulsion back
    if standstill:
      self.propulsion_time = 0.0
      return gas, 0.0, False, False

    if accel > SHORTFALL_HOLD_ACCEL:
      self.time_since_accel_request = 0.0
    else:
      self.time_since_accel_request = min(self.time_since_accel_request + self.dt, SHORTFALL_HOLD_TIME)
    if not self.brake_request:
      if self.time_since_accel_request < SHORTFALL_HOLD_TIME:
        self.shortfall = 0.0
      else:
        self.shortfall = max(0.0, self.shortfall + (accel_meas - accel - SHORTFALL_OFFSET) * self.dt)
      below_coasting = accel < accel_meas and accel < np.interp(v_ego, COAST_BP, COAST_V)
      propulsion_at_min = feedback["propulsion_at_min"] and self.propulsion_time >= np.interp(v_ego, PROPULSION_MIN_TIME_BP,
                                                                                               PROPULSION_MIN_TIME_V)
      if below_coasting and (propulsion_at_min or self.shortfall >= np.interp(v_ego, SHORTFALL_BP, SHORTFALL_V)):
        self.brake_request = True
        self.brake_accel = accel
    elif accel > accel_meas + BRAKE_RELEASE_MARGIN and (feedback["brake_at_min"] or
                                                       self.brake_above_frames * self.dt >= BRAKE_ABOVE_MEASURED_TIME - self.dt / 2):
      self.brake_request = False
      self.shortfall = 0.0
      self.brake_above_frames = 0

    if self.brake_request:
      # the request whatever its sign: positive, it holds the car's acceleration down to it while the engine pushes
      self.brake_accel = min(accel, self.brake_accel + float(np.interp(v_ego, BRAKE_RISE_BP, BRAKE_RISE_V)) * self.dt)
      self.brake_accel = max(self.brake_accel, brake_min)
      self.brake_above_frames = self.brake_above_frames + 1 if self.brake_accel > accel_meas + BRAKE_ABOVE_MEASURED else 0
      self.propulsion_time = 0.0
      self.launch = False
      return gas, self.brake_accel, True, False

    # propulsion returns once the ABS has let go; at a launch from rest, with the brake bit's drop
    if not self.launch and (feedback["brake_active"] or not feedback["brake_at_min"]):
      self.propulsion_time = 0.0
      return gas, 0.0, False, False
    self.propulsion_time += self.dt
    return max(accel, CarControllerParams.MIN_GAS), 0.0, False, False


class AccCommandFork(AccCommand):
  """BluePilot (bp-full): the core's ACC command braking to the ABS's own floor by speed (-5.0 m/s^2 up to 5 m/s,
  -3.5 from 20 m/s), kept inside the fork panda's floor"""
  def brake_min(self, v_ego: float) -> float:
    return max(super().brake_min(v_ego), fork_brake_floor(v_ego))


class CarController(CarControllerBase):
  def __init__(self, dbc_names, CP, CP_SP):
    super().__init__(dbc_names, CP, CP_SP)
    self.packer = CANPacker(dbc_names[Bus.pt])
    self.CAN = fordcan.CanBus(CP)
    self.bp = BluePilotLateral(CP, CP_SP, self.packer, self.CAN)  # BluePilot
    self.bp_long = LongitudinalExt()  # BluePilot (bp-full)
    self.bp_icbm = IcbmExt()  # BluePilot (bp-full)
    self.bp_hud = HudExt(CP)  # BluePilot (bp-full)
    self.bp_lka = LkaExt(CP)  # BluePilot (bp-full): Ford's own lane keeping while openpilot isn't steering
    self.bp_set_speed = SetSpeedStepExt(CP)  # BluePilot (bp-full): the PCM's set speed kept at openpilot's
    self.bp_pitch = PitchLogExt()  # BluePilot (bp-full): pitch beside what the truck does after braking

    self.apply_curvature_last = 0
    self.anti_overshoot_curvature_last = 0
    # BluePilot: "Disable BP Lateral Control" on: comma's code exactly, its smoothing included. Without it and without
    # BluePilot lateral (the fallback), the smoothing is left out
    self.comma_smoothing = bool(CP_SP.flags & FordLateralFlagsSP.BP_LATERAL_SWITCHED_OFF)
    self.accel = 0.0
    self.gas = 0.0
    self.brake_request = False
    self.acc_command = None
    if CP.openpilotLongitudinalControl and CP.carFingerprint == CAR.FORD_F_150_MK14:
      self.acc_command = AccCommandFork(FORK_ACCEL_MIN)  # BluePilot (bp-full): Ford's braking floor by speed, not comma's -3.5
    self.main_on_last = False
    self.lkas_enabled_last = False
    self.steer_alert_last = False
    self.lead_distance_bars_last = None
    self.distance_bar_frame = 0

  def update(self, CC, CC_SP, CS, now_nanos):
    can_sends = []
    bp_active = self.bp.update(CC_SP)  # BluePilot

    actuators = CC.actuators
    hud_control = CC.hudControl

    main_on = CS.out.cruiseState.available
    steer_alert = hud_control.visualAlert in (VisualAlert.steerRequired, VisualAlert.ldw)
    fcw_alert = hud_control.visualAlert == VisualAlert.fcw

    ### acc buttons ###
    if CC.cruiseControl.cancel:
      can_sends.append(fordcan.create_button_msg(self.packer, self.CAN.camera, CS.buttons_stock_values, cancel=True))
      can_sends.append(fordcan.create_button_msg(self.packer, self.CAN.main, CS.buttons_stock_values, cancel=True))
    elif CC.cruiseControl.resume and (self.frame % CarControllerParams.BUTTONS_STEP) == 0:
      can_sends.append(fordcan.create_button_msg(self.packer, self.CAN.camera, CS.buttons_stock_values, resume=True))
      can_sends.append(fordcan.create_button_msg(self.packer, self.CAN.main, CS.buttons_stock_values, resume=True))
    # if stock lane centering isn't off, send a button press to toggle it off
    # the stock system checks for steering pressed, and eventually disengages cruise control
    elif CS.acc_tja_status_stock_values["Tja_D_Stat"] != 0 and (self.frame % CarControllerParams.ACC_UI_STEP) == 0:
      can_sends.append(fordcan.create_button_msg(self.packer, self.CAN.camera, CS.buttons_stock_values, tja_toggle=True))
    if not self.CP.openpilotLongitudinalControl:
      can_sends.extend(self.bp_icbm.update(CC_SP, CS, self.packer, self.CAN, self.frame))  # BluePilot (bp-full): ICBM set-speed presses
    can_sends.extend(self.bp_set_speed.update(CC, CS, self.packer, self.CAN, self.frame))  # BluePilot (bp-full)
    can_sends.extend(CS.bp_mads_main_off.update_controller(CC, CC_SP, CS, self.packer, self.CAN, self.frame))  # BluePilot (bp-full): TRON main ends MADS

    # send lka msg at 33Hz
    # BluePilot (bp-full): upstream's where the status isn't read; elsewhere openpilot's own from the frame it starts
    # sending one, ahead of that frame's steering message (lka_ext.py)
    lka_sends = self.bp_lka.update(CC, CS, self.packer, self.CAN, (self.frame % CarControllerParams.LKA_STEP) == 0)
    # BluePilot (bp-full): on TRON, the turn request holds the blinker through openpilot's lane change (turn_request.py)
    lka_turn_request = turn_request.turn_request(self.CP, CC, CC_SP)
    lka_sends = [turn_request.with_turn_request(msg, lka_turn_request) for msg in lka_sends]
    # BluePilot: BluePilot's own lateral (classic) tells the panda in that frame whether angle mode is engaged
    # (bluepilot_lateral/can/LANE_ASSIST_DATA1.md). Byte 4 is shared with the turn request: angle mode is bit 0, the
    # turn request bits 3-4, and each keeps the other's bits
    lka_bits = self.bp.lka_bits() if bp_active else None
    if lka_bits is not None:
      lka_sends = [with_angle_mode_bits(msg, *lka_bits) for msg in lka_sends]
    can_sends.extend(lka_sends)

    ### lateral control ###
    # send steer msg at 20Hz
    if bp_active and (self.frame % CarControllerParams.STEER_STEP) == 0:  # BluePilot
      lat_sends, self.apply_curvature_last = self.bp.step_lateral(CC, CS, self.apply_curvature_last)
      can_sends.extend(lat_sends)
    elif (self.frame % CarControllerParams.STEER_STEP) == 0:
      # BluePilot: with sunnypilot's MADS on, lateral-only or with openpilot engaged too, the stock path stops asking once
      # the panda withdraws lateral control, as the BluePilot path does: a speed mismatch ends it on the panda about 2 s
      # before the host's alert ends latActive, and the refused frames meanwhile are a gap the module times out on
      # (LJ9C-GA, executed: 1 s, then 5 s to come back). With MADS off it is comma's controller, unchanged (lateral-only
      # engagement is MADS's, so not CC.enabled means MADS). MADS on is the bit the panda was configured with
      # (CarParams.alternativeExperience, card's snapshot of the setting), not the host's own later read of it
      mads = bool(self.CP.alternativeExperience & ALTERNATIVE_EXPERIENCE.ENABLE_MADS)
      follow_panda = mads or not CC.enabled
      lat_active = CC.latActive and (not follow_panda or CC_SP.lateralInputs.pandaLateralAllowed)
      # Bronco and some other cars consistently overshoot curv requests
      # Apply some deadzone + smoothing convergence to avoid oscillations
      if self.comma_smoothing and self.CP.carFingerprint in (CAR.FORD_BRONCO_SPORT_MK1, CAR.FORD_F_150_MK14, CAR.FORD_F_150_MK14_5):
        self.anti_overshoot_curvature_last = anti_overshoot(actuators.curvature, self.anti_overshoot_curvature_last, CS.out.vEgoRaw)
        apply_curvature = self.anti_overshoot_curvature_last
      else:
        # BluePilot, the fallback: no extra smoothing. BD's command path can't overshoot a curvature request
        # (executed: a slew, then a first-order low-pass); what overshoots is the vehicle (removing it cleared 3 of 5
        # runaways with this port on executed BD, BDL and RL14). The Bronco Sport's module (LX6C) was not run
        apply_curvature = actuators.curvature

      # apply rate limits, curvature error limit, and clip to signal range
      # BluePilot: on the compensated yaw rate (0x077), the one the PSCM steers on and the panda measures (modes/ford.h),
      # over each speed the panda can have divided it by (CarState.yaw_rate_meas_speeds): the band is where all agree
      currents = [-CS.yaw_rate_meas / max(v, 0.1) for v in CS.yaw_rate_meas_speeds]
      # No blending at low speed due to lack of torque wind-up and inaccurate current curvature
      if CS.out.vEgoRaw > 9:
        apply_curvature = float(np.clip(apply_curvature, max(currents) - CarControllerParams.CURVATURE_ERROR,
                                        min(currents) + CarControllerParams.CURVATURE_ERROR))
      apply_curvature = CarControllerParams.CURVATURE_LIMITS.apply_limits(apply_curvature, self.apply_curvature_last, CS.out.vEgoRaw,
                                                                          0., lat_active, CarControllerParams.STEER_STEP)
      self.apply_curvature_last = apply_curvature

      if self.CP.flags & FordFlags.CANFD:
        # TODO: extended mode
        # Ford uses four individual signals to dictate how to drive to the car. Curvature alone (limited to 0.02 m^-1)
        # can actuate the steering for a large portion of any lateral movements. However, in order to get further control on
        # steer actuation, the other three signals are necessary. Ford controls vehicles differently than most other makes.
        # A detailed explanation on ford control can be found here:
        # https://www.f150gen14.com/forum/threads/introducing-bluepilot-a-ford-specific-fork-for-comma3x-openpilot.24241/#post-457706
        mode = 1 if lat_active else 0
        counter = (self.frame // CarControllerParams.STEER_STEP) % 0x10
        can_sends.append(fordcan.create_lat_ctl2_msg(self.packer, self.CAN, mode, 0., 0., -self.apply_curvature_last, 0., counter))
      else:
        can_sends.append(fordcan.create_lat_ctl_msg(self.packer, self.CAN, lat_active, 0., 0., -self.apply_curvature_last, 0.))

    ### longitudinal control ###
    # send acc msg at 50Hz
    if self.CP.openpilotLongitudinalControl and (self.frame % CarControllerParams.ACC_CONTROL_STEP) == 0:
      accel = actuators.accel
      gas = accel

      if CC.longActive:
        # Compensate for engine creep at low speed.
        # Either the ABS does not account for engine creep, or the correction is very slow
        # TODO: verify this applies to EV/hybrid
        accel = apply_creep_compensation(accel, CS.out.vEgo)

        # The stock system has been seen rate limiting the brake accel to 5 m/s^3,
        # however even 3.5 m/s^3 causes some overshoot with a step response.
        accel = max(accel, self.accel - (3.5 * CarControllerParams.ACC_CONTROL_STEP * DT_CTRL))

      accel = float(np.clip(accel, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))
      gas = float(np.clip(gas, CarControllerParams.ACCEL_MIN, CarControllerParams.ACCEL_MAX))

      # Both gas and accel are in m/s^2, accel is used solely for braking
      if not CC.longActive or gas < CarControllerParams.MIN_GAS:
        gas = CarControllerParams.INACTIVE_GAS

      # PCM applies pitch compensation to gas/accel, but we need to compensate for the brake/pre-charge bits
      accel_due_to_pitch = 0.0
      if len(CC.orientationNED) == 3:
        accel_due_to_pitch = math.sin(CC.orientationNED[1]) * ACCELERATION_DUE_TO_GRAVITY

      accel_pitch_compensated = accel + accel_due_to_pitch
      if accel_pitch_compensated > 0.3 or not CC.longActive:
        self.brake_request = False
      elif accel_pitch_compensated < 0.0:
        self.brake_request = True

      stopping = CC.actuators.longControlState == LongCtrlState.stopping
      if self.acc_command is not None:
        gas, accel, brake_actuate, stopping = self.acc_command.update(CC.longActive, actuators.accel, CS.out.vEgo, stopping,
                                                                      CS.out.cruiseState.standstill, CS.acc_feedback)
        precharge_actuate = brake_actuate
        self.bp_pitch.update(CC, CS, brake_actuate, gas)  # BluePilot (bp-full)
      else:
        # TODO: look into using the actuators packet to send the desired speed
        # BluePilot (bp-full): BP longitudinal and its own brake/pre-charge requests replace brake_request above
        accel, gas, brake_actuate, precharge_actuate = self.bp_long.update(CC, CC_SP, CS, accel, gas, accel_due_to_pitch)
      can_sends.append(fordcan_ext.create_acc_msg(self.packer, self.CAN, CC.longActive, gas, accel, stopping,
                                                  brake_actuate, precharge_actuate, v_ego_kph=V_CRUISE_MAX))

      self.accel = accel
      self.gas = gas

    ### ui ###
    # BluePilot (bp-full): BP7's cluster display replaces upstream's UI block (sunnypilot/car/ford/bluepilot/hud_ext.py)
    # the camera's IPMA_Data and ACCDATA_3 are not replaced on TRON platforms
    if not self.CP.flags & FordFlags.TRON:
      can_sends.extend(self.bp_hud.update(CC, CC_SP, CS, main_on, steer_alert, fcw_alert, self.packer, self.CAN, self.frame))

    new_actuators = actuators.as_builder()
    new_actuators.curvature = self.apply_curvature_last
    new_actuators.accel = self.accel
    new_actuators.gas = self.gas

    self.frame += 1
    return new_actuators, can_sends
