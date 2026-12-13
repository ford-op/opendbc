"""BluePilot (bp-full): Continental VLE ACC command (Explorer, Escape, Bronco Sport, Maverick).

Split-range longitudinal command builder (AccCommandExplorer) translating one acceleration setpoint
into ACCDATA propulsion (AccPrpl_A_Rq), brake accel (AccBrkTot_A_Rq), decel bit (AccBrkDecel_B_Rq),
stop bit (AccStopStat_B_Rq), and pre-charge bit (AccBrkPrchg_B_Rq) at 50 Hz:
- E1: drop decel only once AccBrkTotTqMn_B_Actl == 1 and BrkTot_Tq_Actl <= 150 Nm (0.8 s timeout),
      with a bounded 120 ms (6-frame) cancel pulse if residual torque > 150 Nm remains while moving.
- E2/E7: coasting threshold and 0.3 m/s shortfall latch; falling brake slew 3.5 m/s^3 (5.0 m/s^3
      below -2.2 m/s^2); pre-charge only for firm braking (<= -0.8 m/s^2) or stopping/pre-build.
- E3: 0.1 s low-bit re-arm after disengage/standby/override/driver-brake or 0.5 s unanswered braking.
- E4: stop bit only below 1.1 m/s (~4 km/h) with low-torque (< 400 Nm) pre-build to >= 1,300 Nm
      (0.60 s cap) near rest; never hold at rest on decel alone; post-gas-tap override launch guard.
- E5: single-frame stop-exit drop; bleed-aware launch gas shaping with breakaway cap <= 0.40 m/s^2
      until v_ego >= 0.25 m/s, climb bypass, stall rescue, and 1.5 m/s^3 release ramp.
"""
# ---- plain-English guide ----
# This module runs at 50 Hz inside CarController.update() (opendbc/car/ford/carcontroller.py) when the opt-in
# ford_firmware_long setting is enabled on a Continental VLE ABS Ford (Explorer, Escape, Bronco Sport, Maverick).
# It is a split-range longitudinal actuator controller that converts openpilot's single acceleration setpoint (m/s^2)
# into mutually exclusive ACCDATA (0x186) signals:
#   - Propulsion: AccPrpl_A_Rq (m/s^2), set to INACTIVE_GAS (-5.0) whenever braking or stopping.
#   - Braking: AccBrkTot_A_Rq (m/s^2), AccBrkDecel_B_Rq (decel bit), AccStopStat_B_Rq (stop bit),
#     and AccBrkPrchg_B_Rq (pre-charge bit).
# State transitions are gated by live ABS/PCM feedback from DesiredTorqBrk (0x213), EngBrakeData (0x165), and
# BrakeSnData_4 (0x07D BrkTot_Tq_Actl, Nm) so the Continental ABS never traps residual brake torque or rejects
# re-engagement after an override or stop-and-go cycle.
# ---------------------------------
from collections import deque

import numpy as np

from opendbc.car import DT_CTRL
from opendbc.car.ford.values import CarControllerParams

ACCEL_MEAS_MAX_VALID = 15.0  # m/s^2: ignore Fault (+17.905), Unknown (+17.87), and zero-frame (-17.9) on 0x213

_VLE_COAST_BP = [1.0, 2.2, 4.2, 9.7, 27.8, 38.9, 52.8]  # m/s speed breakpoints for coasting deadband
_VLE_PROPULSION_MIN_TIME_BP, _VLE_PROPULSION_MIN_TIME_V = [0.0, 5.0, 15.0], [0.0, 0.0, 0.7]  # m/s -> s propulsion dwell
_VLE_SHORTFALL_OFFSET = 0.05  # m/s^2 deadband before integrating deceleration shortfall
_VLE_SHORTFALL_HOLD_TIME, _VLE_SHORTFALL_HOLD_ACCEL = 0.2, 0.1  # s / m/s^2 quiet holdout after positive accel
_VLE_BRAKE_RELEASE_MARGIN = 0.2  # m/s^2 hysteresis above measured accel required before releasing brake latch
_VLE_BRAKE_ABOVE_MEASURED, _VLE_BRAKE_ABOVE_MEASURED_TIME = 0.7, 0.8  # m/s^2 / s stuck-above fallback release timer
_VLE_BRAKE_MIN_BP, _VLE_BRAKE_MIN_V = [0.0, 2.7, 5.0, 20.0], [-0.1, -5.0, -5.0, -3.5]  # m/s -> m/s^2 lower brake clamp
_VLE_BRAKE_RISE_BP, _VLE_BRAKE_RISE_V = [0.5, 1.0, 10.0, 25.0, 40.0, 55.0], [0.5, 3.5, 3.0, 2.7, 2.4, 2.3]  # m/s^3
_VLE_LAUNCH_END_SPEED = 2.0  # m/s: leave stop-and-go launch shaping once rolling past this speed

EXPLORER_COAST_V = [0.0, 0.0, 0.0, -0.05, -0.15, -0.20, -0.30]  # m/s^2 coasting curve across _VLE_COAST_BP
EXPLORER_SHORTFALL_V = 0.3  # m/s integrated accel deficit that latches braking when coasting is insufficient

# E1: residual torque release gate and moving cancel pulse
EXPLORER_BRAKE_RELEASE_TORQUE = 150.0  # Nm (BrakeSnData_4 0x07D BrkTot_Tq_Actl) floor for clean brake release
EXPLORER_BRAKE_RELEASE_TIMEOUT = 0.8   # s bounded timeout if torque sensor stays high while brake_at_min is True
EXPLORER_CANCEL_PULSE_FRAMES = 6       # 50 Hz frames (0.12 s) max cancel pulse to clear stuck moving brake torque
EXPLORER_CANCEL_PULSE_MARGIN = 0.6     # m/s^2 above measured accel commanded during cancel pulse
EXPLORER_CANCEL_PULSE_MIN_SPEED = 0.5  # m/s: never fire cancel pulse at or near standstill

# E2/E7: falling brake slew limits and firm pre-charge threshold
EXPLORER_BRAKE_FALL_RATE = 3.5            # m/s^3 normal downward brake rate limit
EXPLORER_BRAKE_FALL_EMERGENCY_RATE = 5.0  # m/s^3 faster downward rate limit for emergency braking
EXPLORER_BRAKE_FALL_EMERGENCY_ACCEL = -2.2  # m/s^2 setpoint below which emergency fall rate applies
EXPLORER_PRECHARGE_ACCEL = -0.8           # m/s^2 setpoint at or below which AccBrkPrchg_B_Rq (0x186) is set

# E3: ABS low-bit re-arm and unanswered-braking watchdog
EXPLORER_REARM_TIME = 0.1      # s (5 frames at 50 Hz) with all brake bits low so ABS cleanly re-arms
EXPLORER_UNANSWERED_TIME = 0.5  # s (25 frames at 50 Hz) before dropping unanswered braking to force a re-arm

# E4: standstill stop-bit speed cap, low-torque pre-build, and post-gas-tap launch guard
EXPLORER_STOP_BIT_MAX_SPEED = 1.1         # m/s (~4 km/h): highest speed at which AccStopStat_B_Rq may be set
EXPLORER_HOLD_AT_REST_SPEED = 0.1         # m/s: below this with <= 0 accel, route into stopping hold rather than decel alone
EXPLORER_STOP_PREBUILD_MAX_SPEED = 0.4    # m/s: only pre-build holding pressure when nearly stopped
EXPLORER_STOP_PREBUILD_MAX_ACCEL = 0.10   # m/s^2: skip pre-build if car is still accelerating forward
EXPLORER_STOP_PREBUILD_START_TORQUE = 400.0   # Nm: below this delivered brake torque, pre-build before setting stop bit
EXPLORER_STOP_PREBUILD_TARGET_TORQUE = 1300.0  # Nm: delivered brake torque target that finishes pre-build
EXPLORER_STOP_PREBUILD_ACCEL = -0.70      # m/s^2 deceleration command used during low-torque pre-build
EXPLORER_STOP_PREBUILD_MAX_TIME = 0.60    # s hard cap on pre-build dwell before setting stop bit
EXPLORER_OVERRIDE_LAUNCH_ACCEL = -0.35    # m/s^2: braking harder than this ends post-override launch guard immediately
EXPLORER_OVERRIDE_LAUNCH_MAX_TIME = 0.90  # s max duration of post-gas-tap launch guard
EXPLORER_OVERRIDE_LAUNCH_EXIT_GRACE = 0.04  # s (2 frames at 50 Hz) grace after standstill flag clears

# E5: stop-and-go launch shaping
EXPLORER_LAUNCH_HOLD_TORQUE = 150.0           # Nm: brake torque above this means ABS hold is still bleeding off
EXPLORER_LAUNCH_CLIMB_PITCH = 0.15            # m/s^2 (~1.5% uphill grade): bypass bleed cap so car does not roll back
EXPLORER_LAUNCH_DOWNHILL_PITCH = -0.35        # m/s^2 (~-3.6% downhill grade): hold 0.0 m/s^2 gas while bleeding
EXPLORER_LAUNCH_DOWNHILL_GAS_CAP = 0.0        # m/s^2 launch gas cap on real downhills while brakes bleed
EXPLORER_LAUNCH_FLAT_GAS_CAP = 0.20           # m/s^2 launch gas cap on flat ground while brakes bleed
EXPLORER_LAUNCH_HOLD_RAMP_DELAY = 0.40        # s stall-rescue delay if torque stops bleeding
EXPLORER_LAUNCH_HOLD_RAMP_RATE = 1.2          # m/s^3 ramp rate for climb and stall-rescue gas cap
EXPLORER_LAUNCH_BLEED_WINDOW = 14             # 50 Hz samples (0.26 s) sliding window to detect active brake bleed
EXPLORER_LAUNCH_BLEED_DROP = 100.0            # Nm torque drop across window confirming brakes are actively bleeding
EXPLORER_LAUNCH_BREAKAWAY_SPEED = 0.25        # m/s: release breakaway gas cap once vehicle rolls past this speed
EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP = 0.40      # m/s^2 max gas right after hold release to prevent jackrabbit launch
EXPLORER_LAUNCH_BREAKAWAY_CLIMB_PITCH = 0.25  # m/s^2 (~2.5% uphill grade): skip breakaway cap on climbs
EXPLORER_LAUNCH_BREAKAWAY_STALL_DELAY = 0.60  # s delay before ramping breakaway cap if car has not started rolling
EXPLORER_LAUNCH_RELEASE_RATE = 1.5            # m/s^3 upward gas ramp rate after hold finishes bleeding


class AccCommandExplorer:
  # ---- plain-English guide ----
  # Split-range 50 Hz ACC actuator state machine for Continental VLE ABS (Explorer, Escape, Bronco Sport, Maverick).
  # Outputs (gas, brake_accel, decel_bit, stop_bit, precharge_bit) for ACCDATA (0x186). Coordinates low-bit re-arm,
  # low-torque stop pre-build, floor-gated brake release, moving cancel pulse, and bleed-aware stop-and-go launch.
  # ---------------------------------
  """Continental VLE ACC command (Explorer, Escape, Bronco Sport, Maverick)."""

  def __init__(self, accel_min: float = CarControllerParams.ACCEL_MIN,
               accel_max: float = CarControllerParams.ACCEL_MAX):
    self.accel_min = accel_min  # m/s^2 lower acceleration clamp (panda safety limit)
    self.accel_max = accel_max  # m/s^2 upper acceleration clamp (panda safety limit)
    self.dt = DT_CTRL * CarControllerParams.ACC_CONTROL_STEP  # s per 50 Hz step (0.02 s)
    self.brake_request = False  # True while split-range latch is on the braking branch
    self.brake_accel = 0.0  # m/s^2 last rate-limited brake command
    self.shortfall = 0.0  # m/s integrated accel shortfall waiting to latch braking
    self.time_since_accel_request = _VLE_SHORTFALL_HOLD_TIME  # s since last positive accel request
    self.propulsion_time = 0.0  # s continuously spent in propulsion
    self.brake_above_frames = 0  # 50 Hz frames where brake cmd sat well above measured accel
    self.stopping_last = False  # True if previous frame was in stopping state
    self.launch = False  # True while shaping stop-and-go launch torque
    self.need_rearm = True  # True until 0.1 s of all-low brake bits completes ABS re-arm
    self.low_for = 0.0  # s accumulated with all brake bits low
    self.stop_bit_sent = False  # True once AccStopStat_B_Rq = 1 was actually sent this stop
    self.stop_prebuild = False  # True while pre-building brake torque toward 1,300 Nm near rest
    self.stop_prebuild_time = 0.0  # s elapsed in pre-build
    self.stop_prebuild_done = False  # True once pre-build completed or stop bit was sent
    self.override_launch = False  # True during post-gas-tap launch guard while PCM standstill clears
    self.override_launch_time = 0.0  # s elapsed in post-override launch guard
    self.override_launch_exit_time = 0.0  # s elapsed since standstill cleared during override launch guard
    self.brake_release_wait = 0.0  # s waiting for BrkTot_Tq_Actl <= 150 Nm while brake_at_min is True
    self.brake_unanswered_time = 0.0  # s of commanded braking with neither brake_active nor stop_active
    self.cancel_pulse_frames = 0  # remaining 50 Hz frames in active moving cancel pulse
    self.cancel_pulse_spent = False  # prevents infinite cancel-pulse loops if torque remains high
    self.launch_time = 0.0  # s elapsed since stop-and-go launch began
    self.launch_stall_time = 0.0  # s spent with non-bleeding hold torque during launch
    self.launch_breakaway_time = 0.0  # s spent below 0.25 m/s after hold released
    self.launch_breakaway_base = EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP  # m/s^2 starting cap for breakaway ramp
    self.launch_breakaway_done = False  # True once v_ego >= 0.25 m/s cleared breakaway cap
    self.launch_gas = 0.0  # m/s^2 previous launch gas command for 1.5 m/s^3 release ramp
    self.launch_torque_history: deque[float] = deque(maxlen=EXPLORER_LAUNCH_BLEED_WINDOW)  # recent Nm samples

  def brake_min(self, v_ego: float) -> float:
    # Speed-dependent lower deceleration clamp (m/s^2), bounded by safety accel_min.
    return max(float(np.interp(v_ego, _VLE_BRAKE_MIN_BP, _VLE_BRAKE_MIN_V)), self.accel_min)

  def _reset_launch(self) -> None:
    # Clear stop-and-go launch shaping timers, ramp state, and bleed torque history.
    self.launch_time = 0.0
    self.launch_stall_time = 0.0
    self.launch_breakaway_time = 0.0
    self.launch_breakaway_base = EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP
    self.launch_breakaway_done = False
    self.launch_gas = 0.0
    self.launch_torque_history.clear()

  def _reset_stop_prebuild(self) -> None:
    # Clear near-rest low-torque pre-build state.
    self.stop_prebuild = False
    self.stop_prebuild_time = 0.0
    self.stop_prebuild_done = False

  def _reset_override_launch(self) -> None:
    # Clear post-gas-tap launch guard timers.
    self.override_launch = False
    self.override_launch_time = 0.0
    self.override_launch_exit_time = 0.0

  def reset(self) -> None:
    # Clear active brake latch, shortfall integrator, release/watchdog timers, and cancel pulse state.
    self.brake_request = False
    self.shortfall = 0.0
    self.propulsion_time = 0.0
    self.brake_above_frames = 0
    self.brake_release_wait = 0.0
    self.brake_unanswered_time = 0.0
    self.cancel_pulse_frames = 0
    self.cancel_pulse_spent = False

  def _tick_override_launch_timer(self) -> None:
    # Advance the post-override launch guard timeout and expire it once 0.90 s elapses.
    if self.override_launch:
      self.override_launch_time += self.dt
      if self.override_launch_time >= EXPLORER_OVERRIDE_LAUNCH_MAX_TIME - self.dt / 2:
        self._reset_override_launch()

  def _start_brake_latch(self, accel: float, accel_meas: float, accel_meas_valid: bool, brake_min: float) -> None:
    # ---- plain-English guide ----
    # Enters the braking branch starting from min(measured_accel, 0) slewed downward by one 50 Hz step (3.5 m/s^3
    # normal, 5.0 m/s^3 emergency below -2.2 m/s^2) so braking onset is smooth and never jumps downward in one frame.
    # ---------------------------------
    self.brake_request = True
    brake_start = min(accel_meas, 0.0) if accel_meas_valid else 0.0
    fall_rate = EXPLORER_BRAKE_FALL_EMERGENCY_RATE if accel < EXPLORER_BRAKE_FALL_EMERGENCY_ACCEL else EXPLORER_BRAKE_FALL_RATE
    self.brake_accel = float(np.clip(max(accel, brake_start - fall_rate * self.dt), brake_min, 0.0))
    self.brake_release_wait = 0.0
    self.brake_unanswered_time = 0.0

  def _handle_inactive(self, cruise_active: bool, override: bool, brake_pressed: bool) -> tuple[float, float, bool, bool, bool]:
    # ---- plain-English guide ----
    # Runs whenever openpilot longitudinal is disengaged, cruise is off, driver overrides gas, or driver presses brake.
    # Resets brake/stop/launch state, counts low-bit re-arm dwell up to 0.10 s, and arms the post-gas-tap launch guard
    # if the driver tapped gas while cruise stayed active without touching the brake pedal.
    # ---------------------------------
    self.reset()
    self.low_for = min(self.low_for + self.dt, EXPLORER_REARM_TIME)  # accumulate all-low re-arm time (s)
    self.need_rearm = self.low_for < EXPLORER_REARM_TIME - self.dt / 2  # keep re-arming until 0.10 s reached
    self.stopping_last = False
    self.stop_bit_sent = False
    self._reset_stop_prebuild()
    self.launch = False
    self._reset_launch()
    if override and cruise_active and not brake_pressed:  # driver gas tap: arm launch guard so stop bit does not re-grab
      self.override_launch = True
      self.override_launch_time = 0.0
      self.override_launch_exit_time = 0.0
    elif not cruise_active or brake_pressed:  # cruise off or driver braked: cancel any override launch guard
      self._reset_override_launch()
    else:  # inactive for another reason: let existing override timer tick down
      self._tick_override_launch_timer()
    return CarControllerParams.INACTIVE_GAS, 0.0, False, False, False

  def _handle_override_launch(self, accel: float, v_ego: float, standstill: bool,
                              stop_active: bool, brake_torque: float | None) -> tuple[float, float, bool, bool, bool] | None:
    # ---- plain-English guide ----
    # Suppresses mild stopping commands (> -0.35 m/s^2) right after a driver gas tap while PCM standstill clears and
    # brake torque is free (< 400 Nm), bounded to 0.90 s total and 0.04 s after standstill clears. Returns a neutral
    # coast frame while active, or None to fall through to normal stopping.
    # ---------------------------------
    low_torque_free = not stop_active and (brake_torque is None or brake_torque < EXPLORER_STOP_PREBUILD_START_TORQUE)
    within_time = self.override_launch_time < EXPLORER_OVERRIDE_LAUNCH_MAX_TIME - self.dt / 2
    within_exit = standstill or self.override_launch_exit_time < EXPLORER_OVERRIDE_LAUNCH_EXIT_GRACE - self.dt / 2
    if (low_torque_free and v_ego < EXPLORER_STOP_BIT_MAX_SPEED and
        accel > EXPLORER_OVERRIDE_LAUNCH_ACCEL and within_time and within_exit):  # hold neutral while car rolls away
      self.override_launch_time += self.dt
      if not standstill:  # standstill cleared: count 2-frame exit grace
        self.override_launch_exit_time += self.dt
      self.propulsion_time = 0.0
      self.low_for = min(self.low_for + self.dt, EXPLORER_REARM_TIME)
      return CarControllerParams.INACTIVE_GAS, 0.0, False, False, False
    self._reset_override_launch()  # guard expired or firmer braking requested: resume normal stopping
    return None

  def _handle_stopping(self, accel: float, v_ego: float, accel_meas: float, accel_meas_valid: bool,
                       brake_min: float, brake_torque: float | None, stop_active: bool,
                       stopped: bool, accel_due_to_pitch: float) -> tuple[float, float, bool, bool, bool]:
    # ---- plain-English guide ----
    # Rule E4 stopping handler. Keeps AccStopStat_B_Rq = 0 above 1.1 m/s (~4 km/h). Below 0.4 m/s with low brake
    # torque (< 400 Nm) and not accelerating forward, pre-builds pressure at <= -0.70 m/s^2 (D=1, S=0, P=1) until
    # BrkTot_Tq_Actl >= 1,300 Nm or 0.60 s elapses, then latches AccStopStat_B_Rq = 1 to hold cleanly at rest.
    # ---------------------------------
    gas = CarControllerParams.INACTIVE_GAS
    self.reset()
    self._reset_override_launch()
    self.brake_request = self.stopping_last = True
    self.low_for = 0.0
    self._reset_launch()

    if v_ego < EXPLORER_STOP_BIT_MAX_SPEED:  # slow enough (< 1.1 m/s) to consider stop-bit hold or pre-build
      accelerating_forward = accel_meas_valid and accel_meas > EXPLORER_STOP_PREBUILD_MAX_ACCEL
      low_torque_unheld = (not self.stop_bit_sent and not self.stop_prebuild_done and not stop_active and
                           brake_torque is not None and brake_torque < EXPLORER_STOP_PREBUILD_START_TORQUE)
      if not self.stop_prebuild and low_torque_unheld:  # brakes are still unloaded: pre-build near rest or brake normally
        if v_ego < EXPLORER_STOP_PREBUILD_MAX_SPEED and not accelerating_forward:
          self.stop_prebuild = True
          self.stop_prebuild_time = 0.0
        else:  # still rolling (> 0.4 m/s) or accelerating forward: decelerate on D=1, S=0 without premature stop bit
          self.stop_bit_sent = False
          self.launch = False
          self.brake_accel = max(min(accel, 0.0), brake_min)
          return gas, self.brake_accel, True, False, self.brake_accel <= EXPLORER_PRECHARGE_ACCEL

      if self.stop_prebuild:  # building brake line pressure toward 1,300 Nm before setting stop bit
        prebuild_done = (stop_active or brake_torque is None or
                         brake_torque >= EXPLORER_STOP_PREBUILD_TARGET_TORQUE or
                         self.stop_prebuild_time >= EXPLORER_STOP_PREBUILD_MAX_TIME - self.dt / 2)
        if prebuild_done:  # pressure built or 0.60 s cap reached: allow stop bit on this frame
          self.stop_prebuild = False
          self.stop_prebuild_done = True
        else:  # hold D=1, S=0, P=1 at <= -0.70 m/s^2 (plus downhill grade compensation on steep downhills)
          self.stop_prebuild_time += self.dt
          self.stop_bit_sent = False
          self.launch = False
          prebuild_accel = (EXPLORER_STOP_PREBUILD_ACCEL + accel_due_to_pitch
                            if accel_due_to_pitch < EXPLORER_LAUNCH_DOWNHILL_PITCH
                            else EXPLORER_STOP_PREBUILD_ACCEL)
          self.brake_accel = max(min(accel, prebuild_accel), self.accel_min)
          return gas, self.brake_accel, True, False, True

      self.stop_bit_sent = True  # safe to assert AccStopStat_B_Rq = 1
      self.stop_prebuild_done = True
    else:  # above 1.1 m/s: decelerate with stop bit held low
      self.stop_prebuild = False
      self.stop_prebuild_time = 0.0
      self.stop_bit_sent = False

    self.launch = self.stop_bit_sent and (stopped or stop_active)  # arm stop-and-go launch shaping once held at rest
    self.brake_accel = max(min(accel, 0.0), brake_min)
    return gas, self.brake_accel, True, self.stop_bit_sent, True

  def _handle_cancel_pulse(self, accel: float, v_ego: float, accel_meas: float, accel_meas_valid: bool,
                           brake_min: float) -> tuple[bool, tuple[float, float, bool, bool, bool] | None]:
    # ---- plain-English guide ----
    # Rule E1 moving cancel pulse (up to 6 frames / 120 ms). Sends D=1, S=0, P=0 with brake accel >= measured + 0.6 m/s^2
    # to prompt Continental ABS out of a stuck residual-torque state. If braking is demanded mid-pulse, aborts into the
    # normal brake latch immediately.
    # ---------------------------------
    want_brake_now = (not accel_meas_valid or accel < accel_meas) and accel < np.interp(v_ego, _VLE_COAST_BP, EXPLORER_COAST_V)
    if want_brake_now:  # driver/planner asked for real braking mid-pulse: hand over to normal brake latch
      self.cancel_pulse_frames = 0
      self._start_brake_latch(accel, accel_meas, accel_meas_valid, brake_min)
      return True, None
    self.cancel_pulse_frames -= 1
    self.low_for = 0.0
    self.propulsion_time = 0.0
    pulse_ref = (accel_meas + EXPLORER_CANCEL_PULSE_MARGIN) if accel_meas_valid else EXPLORER_CANCEL_PULSE_MARGIN
    pulse_accel = float(np.clip(max(accel, pulse_ref), brake_min, self.accel_max))
    return False, (CarControllerParams.INACTIVE_GAS, pulse_accel, True, False, False)

  def _update_brake_latch(self, accel: float, v_ego: float, accel_meas: float, accel_meas_valid: bool,
                          brake_min: float, brake_torque: float | None, feedback: dict) -> bool:
    # ---- plain-English guide ----
    # Split-range hysteresis latch (Rules E1, E2, E3):
    # - Latches braking only once re-armed (>= 0.1 s low bits), below the coasting curve, and either PCM is at minimum
    #   propulsion torque after dwell or integrated shortfall reaches 0.3 m/s.
    # - Releases braking only when setpoint > measured + 0.2 m/s^2 AND either brake torque is at floor
    #   (AccBrkTotTqMn_B_Actl == 1 and BrkTot_Tq_Actl <= 150 Nm), 0.8 s release timeout elapsed, or stuck above measured.
    # Returns True on the exact frame braking latches so _step_active_braking preserves the initial slew step.
    # ---------------------------------
    if accel > _VLE_SHORTFALL_HOLD_ACCEL:  # positive accel demand: hold shortfall at zero for 0.2 s
      self.time_since_accel_request = 0.0
    else:  # count up holdout timer
      self.time_since_accel_request = min(self.time_since_accel_request + self.dt, _VLE_SHORTFALL_HOLD_TIME)

    torque_at_floor = feedback["brake_at_min"] and (brake_torque is None or brake_torque <= EXPLORER_BRAKE_RELEASE_TORQUE)
    if not self.brake_request:  # currently in propulsion/coast: check brake latch criteria
      if self.time_since_accel_request < _VLE_SHORTFALL_HOLD_TIME:  # inside post-accel quiet window
        self.shortfall = 0.0
      elif accel_meas_valid:  # integrate accel deficit (m/s) beyond 0.05 m/s^2 deadband
        self.shortfall = max(0.0, self.shortfall + (accel_meas - accel - _VLE_SHORTFALL_OFFSET) * self.dt)
      below_coasting = (not accel_meas_valid or accel < accel_meas) and accel < np.interp(v_ego, _VLE_COAST_BP, EXPLORER_COAST_V)
      propulsion_at_min = feedback["propulsion_at_min"] and self.propulsion_time >= np.interp(
        v_ego, _VLE_PROPULSION_MIN_TIME_BP, _VLE_PROPULSION_MIN_TIME_V)
      rearmed = self.low_for >= EXPLORER_REARM_TIME - self.dt / 2  # Rule E3: require 0.1 s low bits before re-latching
      if below_coasting and (propulsion_at_min or self.shortfall >= EXPLORER_SHORTFALL_V) and rearmed:
        self._start_brake_latch(accel, accel_meas, accel_meas_valid, brake_min)
        self.cancel_pulse_spent = False
        return True
      return False

    want_release = accel_meas_valid and accel > accel_meas + _VLE_BRAKE_RELEASE_MARGIN
    self.brake_release_wait = self.brake_release_wait + self.dt if (want_release and feedback["brake_at_min"]) else 0.0
    release_timed_out = self.brake_release_wait >= EXPLORER_BRAKE_RELEASE_TIMEOUT - self.dt / 2
    stuck_above = self.brake_above_frames * self.dt >= _VLE_BRAKE_ABOVE_MEASURED_TIME - self.dt / 2
    if want_release and (torque_at_floor or release_timed_out or stuck_above):  # Rule E1: safe to drop decel bit
      self.brake_request = False
      self.shortfall = 0.0
      self.brake_above_frames = 0
      self.brake_release_wait = 0.0
      self.brake_unanswered_time = 0.0
      self.cancel_pulse_spent = False
      self.low_for = 0.0
    return False

  def _step_active_braking(self, accel: float, v_ego: float, accel_meas: float, accel_meas_valid: bool,
                           brake_min: float, brake_just_latched: bool, brake_active: bool,
                           stop_active: bool) -> tuple[float, float, bool, bool, bool]:
    # ---- plain-English guide ----
    # Rate-limits brake commands while latched (Rules E2/E7: 3.5 m/s^3 normal falling, 5.0 m/s^3 emergency below
    # -2.2 m/s^2, speed-indexed rising release rate), sets AccBrkPrchg_B_Rq only for firm braking (<= -0.8 m/s^2),
    # and runs the Rule E3 0.5 s unanswered-braking watchdog to force a clean re-arm if ABS ignores decel.
    # ---------------------------------
    gas = CarControllerParams.INACTIVE_GAS
    if not brake_just_latched:  # already latched on previous frame: apply falling or rising slew rate limit
      if accel < self.brake_accel:  # deepening brake demand: rate-limit downward (m/s^3)
        fall_rate = EXPLORER_BRAKE_FALL_EMERGENCY_RATE if accel < EXPLORER_BRAKE_FALL_EMERGENCY_ACCEL else EXPLORER_BRAKE_FALL_RATE
        fall_base = min(self.brake_accel, 0.0) if accel < 0.0 else self.brake_accel
        self.brake_accel = max(accel, fall_base - fall_rate * self.dt)
        if accel <= 0.0:  # never command positive brake_accel when braking setpoint is non-positive
          self.brake_accel = min(self.brake_accel, 0.0)
      else:  # easing off brakes: rate-limit upward (m/s^3) by speed
        self.brake_accel = min(accel, self.brake_accel + float(np.interp(v_ego, _VLE_BRAKE_RISE_BP, _VLE_BRAKE_RISE_V)) * self.dt)
    self.brake_accel = max(self.brake_accel, brake_min)  # enforce speed-dependent lower brake clamp (m/s^2)
    self.brake_above_frames = (self.brake_above_frames + 1
                               if (accel_meas_valid and self.brake_accel > accel_meas + _VLE_BRAKE_ABOVE_MEASURED) else 0)
    self.propulsion_time = 0.0
    self.low_for = 0.0
    self.launch = False

    if accel_meas_valid and self.brake_accel < accel_meas - 0.1 and not (brake_active or stop_active):
      # Watchdog (Rule E3): ABS did not acknowledge commanded braking; after 0.5 s drop bits and force 0.1 s re-arm
      self.brake_unanswered_time += self.dt
      if self.brake_unanswered_time >= EXPLORER_UNANSWERED_TIME - self.dt / 2:
        self.reset()
        self.need_rearm = True
        self.low_for = 0.0
        return gas, 0.0, False, False, False
    else:  # ABS acknowledged braking or demand is mild: reset watchdog timer
      self.brake_unanswered_time = 0.0
    return gas, self.brake_accel, True, False, self.brake_accel <= EXPLORER_PRECHARGE_ACCEL

  def _step_launch(self, accel: float, v_ego: float, brake_torque: float | None,
                   stop_active: bool, accel_due_to_pitch: float) -> tuple[float, float, bool, bool, bool]:
    # ---- plain-English guide ----
    # Rule E5 stop-and-go launch shaping. While ABS hold torque (> 150 Nm or stop_active) bleeds off:
    # - Real downhill (< -0.35 m/s^2): hold gas at 0.0 m/s^2.
    # - Flat ground: cap gas at 0.20 m/s^2 while torque actively bleeds, with a stall-rescue ramp after 0.40 s.
    # - Real climb (> 0.15 m/s^2): allow climb-compensated torque immediately so the car does not roll back.
    # Once hold releases, ramps gas at 1.5 m/s^3 with a <= 0.40 m/s^2 breakaway cap until v_ego >= 0.25 m/s.
    # ---------------------------------
    self.launch_time += self.dt
    self.propulsion_time += self.dt
    brake_holding = stop_active or (brake_torque is not None and brake_torque > EXPLORER_LAUNCH_HOLD_TORQUE)
    bleed_gas_cap = (EXPLORER_LAUNCH_DOWNHILL_GAS_CAP if accel_due_to_pitch < EXPLORER_LAUNCH_DOWNHILL_PITCH
                     else EXPLORER_LAUNCH_FLAT_GAS_CAP)
    if accel <= 0.0:  # setpoint dropped non-positive during launch: reset ramp and coast
      self.launch_gas = 0.0
      self.launch_stall_time = 0.0
      self.launch_breakaway_time = 0.0
      self.launch_breakaway_base = EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP
      self.launch_breakaway_done = False
      self.launch_torque_history.clear()
      if not brake_holding:
        self.launch = False
      return max(accel, CarControllerParams.MIN_GAS), 0.0, False, False, False

    if brake_holding:  # ABS still holding/bleeding brake pressure
      self.launch_breakaway_time = 0.0
      self.launch_breakaway_done = False
      if brake_torque is not None:
        self.launch_torque_history.append(brake_torque)
      actively_bleeding = (brake_torque is not None and len(self.launch_torque_history) >= 2 and
                           (self.launch_torque_history[0] - brake_torque) >= EXPLORER_LAUNCH_BLEED_DROP)
      if accel_due_to_pitch > EXPLORER_LAUNCH_CLIMB_PITCH:  # uphill grade: provide climb feed-forward + ramp
        gas_cap = max(0.35 + accel_due_to_pitch, 0.35 + EXPLORER_LAUNCH_HOLD_RAMP_RATE * self.launch_time)
      else:  # flat or downhill: stay at bleed_gas_cap while torque drops, else ramp after 0.40 s stall delay
        if actively_bleeding:
          if self.launch_stall_time <= EXPLORER_LAUNCH_HOLD_RAMP_DELAY:
            self.launch_stall_time = 0.0
        else:
          self.launch_stall_time += self.dt
        overtime = max(0.0, self.launch_stall_time - EXPLORER_LAUNCH_HOLD_RAMP_DELAY)
        gas_cap = bleed_gas_cap + EXPLORER_LAUNCH_HOLD_RAMP_RATE * overtime
      self.launch_gas = min(accel, gas_cap)
      return self.launch_gas, 0.0, False, False, False

    # Hold released: ramp gas smoothly at 1.5 m/s^3, honoring <= 0.40 m/s^2 breakaway cap below 0.25 m/s
    ramp_base = max(self.launch_gas, min(accel, bleed_gas_cap))
    gas_out = min(accel, ramp_base + EXPLORER_LAUNCH_RELEASE_RATE * self.dt)
    if v_ego >= EXPLORER_LAUNCH_BREAKAWAY_SPEED:  # car is rolling: breakaway phase complete
      self.launch_breakaway_done = True
    breakaway_capped = False
    if not self.launch_breakaway_done and accel_due_to_pitch <= EXPLORER_LAUNCH_BREAKAWAY_CLIMB_PITCH:
      if self.launch_breakaway_time == 0.0:
        self.launch_breakaway_base = max(EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP, self.launch_gas)
      self.launch_breakaway_time += self.dt
      overtime = max(0.0, self.launch_breakaway_time - EXPLORER_LAUNCH_BREAKAWAY_STALL_DELAY)
      breakaway_cap = self.launch_breakaway_base + EXPLORER_LAUNCH_HOLD_RAMP_RATE * overtime
      gas_out = min(gas_out, breakaway_cap)
      breakaway_capped = breakaway_cap < accel - 1e-6 or overtime == 0.0
    self.launch_gas = gas_out
    if not breakaway_capped and gas_out >= accel - 1e-6:  # caught up to planner setpoint: exit launch shaping
      self.launch = False
    return gas_out, 0.0, False, False, False

  def _step_propulsion(self, accel: float, v_ego: float, accel_meas: float, accel_meas_valid: bool,
                       brake_min: float, brake_torque: float | None, stop_active: bool,
                       feedback: dict) -> tuple[float, float, bool, bool, bool]:
    # ---- plain-English guide ----
    # Propulsion branch: keeps gas at INACTIVE_GAS while ABS reports brakes still active/unreleased. If moving above
    # 0.5 m/s with residual brake torque > 150 Nm and positive accel requested, fires one bounded 6-frame cancel pulse
    # (Rule E1) before sending normal AccPrpl_A_Rq >= MIN_GAS.
    # ---------------------------------
    gas = CarControllerParams.INACTIVE_GAS
    if feedback["brake_active"] or not feedback["brake_at_min"] or stop_active:
      # Wait for ABS brakes to unload before commanding propulsion torque
      self.propulsion_time = 0.0
      return gas, 0.0, False, False, False
    if brake_torque is not None and brake_torque > EXPLORER_BRAKE_RELEASE_TORQUE:  # residual brake torque still present
      if v_ego > EXPLORER_CANCEL_PULSE_MIN_SPEED and not self.cancel_pulse_spent:  # moving and pulse not yet used
        if accel > 0.0:  # positive gas requested against stuck brake torque: fire 6-frame cancel pulse
          self.cancel_pulse_frames = EXPLORER_CANCEL_PULSE_FRAMES - 1
          self.cancel_pulse_spent = True
          self.low_for = 0.0
          self.propulsion_time = 0.0
          pulse_ref = (accel_meas + EXPLORER_CANCEL_PULSE_MARGIN) if accel_meas_valid else EXPLORER_CANCEL_PULSE_MARGIN
          pulse_accel = float(np.clip(max(accel, pulse_ref), brake_min, self.accel_max))
          return gas, pulse_accel, True, False, False
        self.propulsion_time = 0.0
        return gas, 0.0, False, False, False
    else:  # residual torque cleared below 150 Nm: re-enable cancel pulse for any future event
      self.cancel_pulse_spent = False
    self.propulsion_time += self.dt  # track continuous propulsion dwell (s)
    return max(accel, CarControllerParams.MIN_GAS), 0.0, False, False, False

  def update(self, long_active: bool, accel: float, v_ego: float, stopping: bool, standstill: bool,
             feedback: dict, accel_due_to_pitch: float = 0.0) -> tuple[float, float, bool, bool, bool]:
    # ---- plain-English guide ----
    # Top-level 50 Hz step returning (gas, brake_accel, decel_bit, stop_bit, precharge_bit) for ACCDATA (0x186).
    # Priority order:
    #   1. Disengaged / cruise off / override / driver brake -> _handle_inactive
    #   2. Low-bit ABS re-arm (0.1 s) -> neutral frame
    #   3. Post-gas-tap override launch guard -> _handle_override_launch
    #   4. Stopping or holding at rest (< 0.1 m/s with <= 0 accel) -> _handle_stopping
    #   5. PCM standstill hold -> neutral frame
    #   6. Active cancel pulse -> _handle_cancel_pulse
    #   7. Brake latch update & active braking -> _update_brake_latch / _step_active_braking
    #   8. Stop-and-go launch shaping -> _step_launch
    #   9. Normal propulsion -> _step_propulsion
    # ---------------------------------
    """50 Hz ACCDATA step: returns (gas, brake_accel, decel_bit, stop_bit, precharge_bit)."""
    cruise_active = feedback.get("cruise_active", True)
    override = feedback.get("override", False)
    brake_pressed = feedback.get("brake_pressed", False)

    if not long_active or not cruise_active or override or brake_pressed:
      return self._handle_inactive(cruise_active, override, brake_pressed)

    if self.need_rearm:  # Rule E3: hold all brake bits low for 0.1 s after disengage/watchdog before commanding
      self.low_for = min(self.low_for + self.dt, EXPLORER_REARM_TIME)
      self._tick_override_launch_timer()
      if self.low_for >= EXPLORER_REARM_TIME - self.dt / 2:
        self.need_rearm = False
      return CarControllerParams.INACTIVE_GAS, 0.0, False, False, False

    accel = float(np.clip(accel, self.accel_min, self.accel_max))  # clamp setpoint to safety limits (m/s^2)
    accel_meas = feedback["accel"]  # DesiredTorqBrk (0x213) VehLongOvrGnd_A_Est (m/s^2)
    accel_meas_valid = abs(accel_meas) < ACCEL_MEAS_MAX_VALID  # reject Fault/Unknown/uninitialized sentinels
    brake_min = self.brake_min(v_ego)  # speed-dependent lower brake limit (m/s^2)
    brake_torque = feedback.get("brake_torque")  # BrakeSnData_4 (0x07D) BrkTot_Tq_Actl (Nm) or None
    stop_active = feedback.get("stop_active", False)  # DesiredTorqBrk (0x213) AccStopActv_B_ActlBrk

    if self.override_launch and stopping:  # check post-gas-tap launch guard before re-entering stopping
      if (guard_out := self._handle_override_launch(accel, v_ego, standstill, stop_active, brake_torque)) is not None:
        return guard_out

    # Rule E4: never hold at rest on decel alone; route near-rest non-positive demand into stopping hold
    hold_at_rest = v_ego < EXPLORER_HOLD_AT_REST_SPEED and accel <= 0.0 and (self.brake_request or self.stopping_last)
    if stopping or hold_at_rest:
      return self._handle_stopping(accel, v_ego, accel_meas, accel_meas_valid, brake_min,
                                   brake_torque, stop_active, feedback["stopped"], accel_due_to_pitch)

    if self.stopping_last:  # Rule E5: leaving stopping on a single frame; arm launch shaping if stop bit was sent
      self.stopping_last = False
      self._reset_stop_prebuild()
      if self.stop_bit_sent:
        self.launch = self.launch or feedback["stopped"] or stop_active
        self.stop_bit_sent = False
        self.reset()
        self.low_for = 0.0
        self._reset_launch()

    if standstill:  # PCM standstill active: hold neutral output while waiting for resume
      self.propulsion_time = 0.0
      self.cancel_pulse_frames = 0
      self._tick_override_launch_timer()
      self.low_for = min(self.low_for + self.dt, EXPLORER_REARM_TIME)
      return CarControllerParams.INACTIVE_GAS, 0.0, False, False, False
    self._reset_override_launch()

    if self.launch and (feedback["brake_active"] or v_ego > _VLE_LAUNCH_END_SPEED):
      # Exit launch shaping once rolling past 2.0 m/s or if brakes become active again
      self.launch = False

    brake_just_latched = False
    if self.cancel_pulse_frames > 0:  # continue active moving cancel pulse (Rule E1)
      brake_just_latched, pulse_out = self._handle_cancel_pulse(accel, v_ego, accel_meas, accel_meas_valid, brake_min)
      if pulse_out is not None:
        return pulse_out

    if not brake_just_latched:  # update split-range hysteresis latch
      brake_just_latched = self._update_brake_latch(accel, v_ego, accel_meas, accel_meas_valid,
                                                    brake_min, brake_torque, feedback)

    if self.brake_request:  # braking branch active
      return self._step_active_braking(accel, v_ego, accel_meas, accel_meas_valid, brake_min,
                                       brake_just_latched, feedback["brake_active"], stop_active)

    self.low_for = min(self.low_for + self.dt, EXPLORER_REARM_TIME)  # all brake bits low on this frame
    if not self.launch and stop_active and not feedback["brake_active"] and v_ego <= _VLE_LAUNCH_END_SPEED:
      # ABS standstill hold still active while trying to pull away: engage launch shaping
      self.launch = True
      self._reset_launch()
    if self.launch:  # stop-and-go launch shaping branch
      return self._step_launch(accel, v_ego, brake_torque, stop_active, accel_due_to_pitch)

    return self._step_propulsion(accel, v_ego, accel_meas, accel_meas_valid, brake_min,
                                 brake_torque, stop_active, feedback)
