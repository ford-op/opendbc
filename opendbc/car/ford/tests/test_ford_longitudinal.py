import math
import os
import unittest

import numpy as np

from opendbc import DBC_PATH
from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, structs
from opendbc.car.carlog import carlog
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.ford.carcontroller import BRAKE_RISE_BP, BRAKE_RISE_V
from opendbc.car.ford.fordcan import CanBus
from opendbc.car.ford.interface import CarInterface
from opendbc.car.ford.values import CAR, DBC

LongCtrlState = structs.CarControl.Actuators.LongControlState

DT_ACC = 0.02  # ACCDATA period


class FordLongitudinalHarness:
  """The car interface with openpilot longitudinal, fed the frames the ACC command reads back from the car,
  returning the ACCDATA it sends."""

  def __init__(self, car=CAR.FORD_F_150_MK14):
    CP = CarInterface.get_non_essential_params(car)
    CP.openpilotLongitudinalControl = True
    self.CP_SP = CarInterface.get_non_essential_params_sp(CP, car)
    self.CI = CarInterface(CP, self.CP_SP)
    self.CAN = CanBus(CP)
    self.packer = CANPacker(DBC[car][Bus.pt])
    self.acc_parser = CANParser(DBC[car][Bus.pt], [("ACCDATA", float('nan'))], self.CAN.main)
    self.nanos = 0
    self.frame_sends: list = []  # what each control frame sent, in order
    # the parsers register the messages the car state reads on its first update
    self.CI.update([(self.nanos, [])])

  def step(self, accel: float, v_ego: float, long_active: bool = True, stopping: bool = False, a_meas: float = 0.0,
           prpl_tq_min: bool = False, brk_tq_min: bool = True, brk_active: bool = False, deny: bool = False,
           cc_stat: int = 5, stop_mode: int = 0, set_speed: float = 0.0, pcm_set_mph: int = 0, wheel: dict | None = None,
           standstill: bool = False) -> dict:
    self.sends = []
    frames = [] if wheel is None else [self.packer.make_can_msg("Steering_Data_FD1", self.CAN.main, wheel)]
    frames += [
      self.packer.make_can_msg("BrakeSysFeatures", self.CAN.main, {"Veh_V_ActlBrk": v_ego * 3.6, "VehVActlBrk_D_Qf": 3}),
      self.packer.make_can_msg("EngBrakeData", self.CAN.main, {"CcStat_D_Actl": cc_stat, "AccStopMde_D_Rq": stop_mode,
                                                               "PrplTqMnSat_B_Actl": int(prpl_tq_min), "Veh_V_DsplyCcSet": pcm_set_mph}),
      self.packer.make_can_msg("DesiredTorqBrk", self.CAN.main, {"VehLongOvrGnd_A_Est": a_meas, "AccBrkDeny_B_Actl": int(deny),
                                                                 "AccBrkTotTqMn_B_Actl": int(brk_tq_min),
                                                                 "AccBrkActv_B_Actl": int(brk_active),
                                                                 "VehStop_D_Stat": int(standstill)}),
    ]
    CC = structs.CarControl(enabled=long_active, longActive=long_active)
    CC.actuators.accel = accel
    CC.actuators.longControlState = LongCtrlState.stopping if stopping else LongCtrlState.pid
    CC.hudControl.setSpeed = set_speed
    CC = CC.as_reader()
    # ACCDATA goes out every other control frame
    for _ in range(2):
      self.CI.update([(self.nanos, frames)])
      _, sends = self.CI.apply(CC, structs.CarControlSP(), self.nanos)
      self.sends += sends
      self.frame_sends.append(sends)
      self.nanos += 10_000_000
      if self.acc_parser.update([(self.nanos, list(sends))]):
        return dict(self.acc_parser.vl["ACCDATA"])
    raise AssertionError("no ACCDATA sent")


# the ABS's ACC monitor (PL34-2D053-CD): its target and its own measured acceleration 1.0 m/s^2 or more apart for 1.5 s on
# end, while the brake bit is set, latch its ACC braking off for the key cycle; one call under 1.0 starts it again
MONITOR_GAP, MONITOR_TIME = 1.0, 1.5
# the speed past which a launch from rest waits for the ABS again: the guide's host choice, pinned here on its own
LAUNCH_END_SPEED = 2.0
# the ABS's measured acceleration is its speed's derivative filtered, 0.2 s behind the car's (the logs show the same
# delay on VehLongOvrGnd_A_Est)
ACCEL_DELAY = 0.2


def drive(h: FordLongitudinalHarness, request, car, seconds: float, v_ego: float = 20.0, noise=lambda t: 0.0):
  """request(t) -> the planner's acceleration; car(t, acc) -> (the car's acceleration, AccBrkTotTqMn_B_Actl) given the
  ACCDATA last sent. The ABS's measured acceleration follows the car's through ACCEL_DELAY; the port reads it with
  noise(t) added. Returns each ACCDATA with the ABS's own measured acceleration and the monitor's time"""
  out, acc, a_abs, monitor = [], None, 0.0, 0.0
  for k in range(int(round(seconds / DT_ACC))):
    t = k * DT_ACC
    a_car, tq_min = car(t, acc)
    a_abs += (a_car - a_abs) * DT_ACC / ACCEL_DELAY
    acc = h.step(request(t), v_ego, a_meas=a_abs + noise(t), prpl_tq_min=True, brk_tq_min=tq_min,
                 brk_active=bool(acc and acc["AccBrkDecel_B_Rq"]))
    monitor = monitor + DT_ACC if acc["AccBrkDecel_B_Rq"] and abs(acc["AccBrkTot_A_Rq"] - a_abs) >= MONITOR_GAP else 0.0
    out.append(dict(acc, t=t, a_abs=a_abs, monitor=monitor))
  return out


class TestFordLongitudinal(unittest.TestCase):
  def assertNoGasWithBrake(self, acc: dict):
    if acc["AccBrkDecel_B_Rq"]:
      self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)
      self.assertEqual(acc["AccPrpl_A_Pred"], -5.0)

  def test_no_gas_while_the_pcm_holds(self):
    # after 4 s at a standstill the PCM holds the truck (AccStopMde_D_Rq = 3) until resume is pressed. openpilot's
    # controller does not ask for gas then (it stays stopping while cruiseState.standstill); the port sends none
    # whatever it is asked
    h = FordLongitudinalHarness()
    for _ in range(10):
      acc = h.step(0.8, 0.0, stop_mode=3)
      self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)
    acc = h.step(0.8, 0.0, stop_mode=0)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.8, delta=0.01)

  def test_no_gas_with_brake_at_low_speed(self):
    # creeping at 1 m/s with a small positive request: the brake bit with a live gas makes the PCM push against
    # the brakes, more the longer it lasts
    h = FordLongitudinalHarness()
    for _ in range(50):
      self.assertNoGasWithBrake(h.step(0.1, 1.0, a_meas=0.0))

  def test_brake_released_into_propulsion(self):
    # braking at 20 m/s, then the request turns positive: the brake bit drops once the request is 0.2 above the
    # car's acceleration and the ABS reports its ACC torque at the minimum, and the gas follows
    h = FordLongitudinalHarness()
    for _ in range(50):
      acc = h.step(-1.0, 20.0, a_meas=-0.5, prpl_tq_min=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    acc = h.step(0.2, 20.0, a_meas=-0.9, brk_tq_min=False, brk_active=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    self.assertNoGasWithBrake(acc)
    acc = h.step(0.2, 20.0, a_meas=-0.9, brk_tq_min=True, brk_active=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 0)
    self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)  # the ABS still brakes
    acc = h.step(0.2, 20.0, a_meas=-0.9, brk_tq_min=True, brk_active=False)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.2, delta=0.01)
    self.assertAlmostEqual(acc["AccPrpl_A_Pred"], 0.2, delta=0.01)

  def test_launch_brake_request_is_the_request(self):
    # braking at walking pace, then a small positive request while the engine's creep pushes: the brakes hold the
    # car to the request itself, never to a creep offset below it, so nothing is left to release as a burst
    h = FordLongitudinalHarness()
    for _ in range(10):
      acc = h.step(-0.3, 1.5, a_meas=0.0, prpl_tq_min=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    for _ in range(50):
      acc = h.step(0.1, 1.5, a_meas=0.0, prpl_tq_min=True)
      self.assertNoGasWithBrake(acc)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    self.assertAlmostEqual(acc["AccBrkTot_A_Rq"], 0.1, delta=0.01)

  def test_following_swing_stays_on_propulsion(self):
    # at 20 m/s a request of -0.35 is above the coasting level: the powertrain alone follows it
    h = FordLongitudinalHarness()
    for _ in range(100):
      acc = h.step(-0.35, 20.0, a_meas=-0.3)
      self.assertEqual(acc["AccBrkDecel_B_Rq"], 0)

  def test_brake_on_propulsion_at_min(self):
    # below the coasting level and the car faster than asked: the brakes once the PCM reports its minimum torque
    # and propulsion has been allowed 0.7 s
    h = FordLongitudinalHarness()
    for _ in range(int(0.7 / DT_ACC) + 1):
      acc = h.step(0.0, 20.0, a_meas=0.0)
    acc = h.step(-1.0, 20.0, a_meas=-0.3, prpl_tq_min=False)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 0)
    acc = h.step(-1.0, 20.0, a_meas=-0.3, prpl_tq_min=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    self.assertEqual(acc["AccBrkPrchg_B_Rq"], 1)
    self.assertAlmostEqual(acc["AccBrkTot_A_Rq"], -1.0, delta=0.01)
    self.assertNoGasWithBrake(acc)

  def test_brake_on_shortfall(self):
    # without the PCM's flag the shortfall against the request, summed, starts braking at 0.15 m/s
    h = FordLongitudinalHarness()
    frames = 0
    while not h.step(-1.0, 20.0, a_meas=-0.295)["AccBrkDecel_B_Rq"]:
      frames += 1
    # (-0.295 - -1.0 - 0.05) m/s^2 for 12 frames reaches 0.15 m/s, the flag goes up on the 12th
    self.assertEqual(frames, math.ceil(0.15 / 0.655 / DT_ACC) - 1)

  def test_stopping(self):
    # the stop: the brake bit with the stop request, softly in the last half meter per second; leaving it drops both.
    # The truck is not reported at rest and the ABS still brakes, so the gas waits for it
    h = FordLongitudinalHarness()
    acc = h.step(-1.0, 0.2, a_meas=-0.5, stopping=True)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"]), (1, 1))
    self.assertGreater(acc["AccBrkTot_A_Rq"], -1.0)
    acc = h.step(0.5, 0.0, a_meas=0.0, brk_active=True)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"], acc["AccPrpl_A_Rq"]), (0, 0, -5.0))

  def stop(self, h: FordLongitudinalHarness, v_ego: float = 0.0):
    # a cruise stop held by the ABS: the truck at rest (VehStop_D_Stat), and in its stop hold (PL34-2D053-CD's state 3,
    # executed) the ABS reports neither braking nor its ACC torque at the minimum
    for _ in range(50):
      acc = h.step(-0.5, v_ego, stopping=True, brk_tq_min=False, standstill=True)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"], acc["AccPrpl_A_Rq"]), (1, 1, -5.0))

  def test_an_interrupted_rolling_stop_waits_for_the_abs(self):
    # a stop asked at 1.48 m/s on flat ground and left before the truck is at rest (the lead moves on): the ABS is
    # still braking (PL34-2D053-CD state 2, executed), so the gas waits for its
    # report that it has let go, as after any braking
    h = FordLongitudinalHarness()
    for _ in range(3):
      acc = h.step(-0.4, 1.48, a_meas=-1.0, stopping=True, brk_active=True, brk_tq_min=False)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"]), (1, 1))
    for _ in range(int(1.42 / DT_ACC)):
      acc = h.step(0.31, 1.48, a_meas=-0.9, brk_active=True, brk_tq_min=False)
      self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"]), (0, 0))
      self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)
    # its torque out of the active band but not yet at the minimum: still waiting; then at the minimum, the gas
    acc = h.step(0.31, 1.2, a_meas=0.0, brk_tq_min=False)
    self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)
    acc = h.step(0.31, 1.2, a_meas=0.0)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.31, delta=0.01)

  def test_the_launch_arms_only_at_rest(self):
    # the stop's last frame decides: at rest earlier in the stop but rolling again when it ends, the gas waits
    h = FordLongitudinalHarness()
    self.stop(h)
    h.step(-0.5, 0.3, stopping=True, brk_tq_min=False)
    acc = h.step(0.5, 0.3, a_meas=0.0, brk_tq_min=False)
    self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)

  def test_a_launch_from_rest_waits_while_the_abs_brakes(self):
    # at rest, but the ABS reports braking at the release: the launch is over, the gas waits for the ABS
    h = FordLongitudinalHarness()
    self.stop(h)
    for brk_tq_min, brk_active in ((False, True), (False, False)):
      acc = h.step(0.5, 0.0, a_meas=0.0, brk_tq_min=brk_tq_min, brk_active=brk_active)
      self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccPrpl_A_Rq"]), (0, -5.0))
    acc = h.step(0.5, 0.0, a_meas=0.0)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)

  def test_the_launch_ends_at_disengagement(self):
    # cruise off and on again at rest: no launch until a new stop
    h = FordLongitudinalHarness()
    self.stop(h)
    h.step(0.5, 0.0, long_active=False, brk_tq_min=False)
    acc = h.step(0.5, 0.0, a_meas=0.0, brk_tq_min=False)
    self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)

  def test_a_hold_that_comes_back(self):
    # the planner lets go, asks to stop again (one frame of its own -0.01 between, as controlsd sends the previous
    # control state with the new acceleration), holds, and lets go again: each launch from rest sends the gas
    h = FordLongitudinalHarness()
    for _ in range(2):
      self.stop(h)
      acc = h.step(0.25, 0.0, a_meas=0.0, brk_tq_min=False)
      self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"]), (0, 0))
      self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.25, delta=0.01)
      acc = h.step(-0.01, 0.0, a_meas=0.0, brk_tq_min=False)
      self.assertAlmostEqual(acc["AccPrpl_A_Rq"], -0.01, delta=0.01)

  def test_launch_on_a_climb_sends_gas_while_the_abs_holds(self):
    # openpilot launches from a stop on a climb. The ABS keeps its hold until the drive torque covers the grade, and
    # gives up 3.0 s after the release, when the truck rolls back (executed). Waiting for its report
    # that it has let go, the gas would never come while it holds: it goes out with the brake bit's drop instead
    h = FordLongitudinalHarness()
    self.stop(h)
    for k in range(int(3.0 / DT_ACC)):
      accel = min(0.1 + 0.02 * k, 2.0)
      acc = h.step(accel, 0.0, a_meas=0.0, brk_tq_min=False, brk_active=False)
      self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"]), (0, 0))
      self.assertAlmostEqual(acc["AccPrpl_A_Rq"], accel, delta=0.01)
      self.assertAlmostEqual(acc["AccPrpl_A_Pred"], accel, delta=0.01)
    # the hold lets go: the ABS's torque at the minimum, the gas goes on
    acc = h.step(2.0, 0.0, a_meas=0.0, brk_tq_min=True)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 2.0, delta=0.01)

  def test_the_launch_ends_at_the_abs_report(self):
    # after the ABS's first report of its torque at the minimum the gas waits for it again, as after any braking
    h = FordLongitudinalHarness()
    self.stop(h)
    acc = h.step(0.5, 0.0, a_meas=0.0, brk_tq_min=False)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)
    acc = h.step(0.5, 0.3, a_meas=0.3, brk_tq_min=True)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)
    for brk_tq_min, brk_active in ((False, False), (True, True)):
      acc = h.step(0.5, 1.0, a_meas=0.3, brk_tq_min=brk_tq_min, brk_active=brk_active)
      self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccPrpl_A_Rq"]), (0, -5.0))
    acc = h.step(0.5, 1.0, a_meas=0.3)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)

  def test_the_launch_end_speed_is_strict(self):
    # at exactly the speed the launch goes on, above it the gas waits (the command alone, the speed as it reads it)
    from opendbc.car.ford.carcontroller import AccCommandFork
    from opendbc.sunnypilot.car.ford.bluepilot.longitudinal_ext import FORK_ACCEL_MIN
    hold = {"accel": 0.0, "propulsion_at_min": False, "brake_at_min": False, "brake_active": False, "stopped": True}
    for v_ego, gas in ((LAUNCH_END_SPEED, 0.5), (LAUNCH_END_SPEED + 1e-6, -5.0)):
      cmd = AccCommandFork(FORK_ACCEL_MIN)
      cmd.update(True, -0.5, 0.0, True, False, hold)
      self.assertEqual(cmd.update(True, 0.5, v_ego, False, False, hold)[0], gas)

  def test_the_launch_ends_at_its_speed(self):
    # moving past 2 m/s without that report, the gas waits for the ABS again, and keeps waiting below it
    h = FordLongitudinalHarness()
    self.stop(h)
    waited = False
    for v_ego in [1.5] * 50 + [3.0] * 50 + [1.5] * 100:
      acc = h.step(0.5, v_ego, a_meas=0.3, brk_tq_min=False)
      waited = waited or h.CI.CS.out.vEgo > LAUNCH_END_SPEED  # the speed the command reads (filtered)
      self.assertAlmostEqual(acc["AccPrpl_A_Rq"], -5.0 if waited else 0.5, delta=0.01)
    self.assertTrue(waited)
    self.assertLess(h.CI.CS.out.vEgo, LAUNCH_END_SPEED)
    acc = h.step(0.5, 1.5, a_meas=0.3)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)

  def braking_again(self, h: FordLongitudinalHarness):
    # openpilot brakes again at walking pace, then asks for gas: the hand-back waits for the ABS as after any braking
    acc = h.step(-1.0, 0.5, a_meas=0.0, prpl_tq_min=True, brk_tq_min=False)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccStopStat_B_Rq"]), (1, 0))
    self.assertNoGasWithBrake(acc)
    acc = h.step(0.5, 0.5, a_meas=-0.5, brk_tq_min=False, brk_active=True)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccPrpl_A_Rq"]), (1, -5.0))
    acc = h.step(0.5, 0.5, a_meas=-0.5, brk_tq_min=True, brk_active=True)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccPrpl_A_Rq"]), (0, -5.0))  # the ABS still brakes
    acc = h.step(0.5, 0.5, a_meas=-0.5, brk_tq_min=False, brk_active=False)
    self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)
    acc = h.step(0.5, 0.5, a_meas=-0.5)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)

  def test_a_stop_that_ends_in_braking_again(self):
    # braking asked in the first frame after the stop: unchanged by the launch rule
    h = FordLongitudinalHarness()
    self.stop(h)
    self.braking_again(h)

  def test_the_launch_ends_when_braking_again(self):
    # braking asked during a launch, before the ABS reported its torque at the minimum: the launch is over
    h = FordLongitudinalHarness()
    self.stop(h)
    acc = h.step(0.3, 0.2, a_meas=0.0, brk_tq_min=False)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.3, delta=0.01)
    self.braking_again(h)

  def test_a_launch_after_the_pcm_hold(self):
    # after 4 s the PCM holds (no gas whatever is asked); once it lets go, the launch rule is the same
    h = FordLongitudinalHarness()
    self.stop(h)
    for _ in range(10):
      acc = h.step(0.5, 0.0, a_meas=0.0, brk_tq_min=False, stop_mode=3)
      self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccPrpl_A_Rq"]), (0, -5.0))
    acc = h.step(0.5, 0.0, a_meas=0.0, brk_tq_min=False)
    self.assertAlmostEqual(acc["AccPrpl_A_Rq"], 0.5, delta=0.01)

  def test_explorer_launch_unchanged(self):
    # the other Fords keep BluePilot's sender: the gas in the frame its brake bit drops, whatever the ABS reports
    for brk_tq_min, brk_active in ((False, False), (True, False), (True, True)):
      h = FordLongitudinalHarness(CAR.FORD_EXPLORER_MK6)
      for _ in range(20):
        h.step(-0.5, 0.0, stopping=True, brk_tq_min=brk_tq_min, brk_active=brk_active)
      seen = []
      for k in range(15):
        acc = h.step(0.1 + 0.05 * k, 0.0, brk_tq_min=brk_tq_min, brk_active=brk_active)
        self.assertNoGasWithBrake(acc)
        seen.append((acc["AccBrkDecel_B_Rq"], round(acc["AccPrpl_A_Rq"], 2)))
      self.assertEqual(seen[:3], [(1, -5.0), (0, 0.15), (0, 0.2)])
      self.assertEqual(seen[-1], (0, 0.8))

  def test_brake_floor(self):
    # BluePilot (bp-full): the ABS's own floor by speed, inside the fork panda's (ford.h ford_min_accel)
    for v_ego, floor in ((4.0, -4.99), (9.0, -4.494), (14.0, -3.994), (19.0, -3.495), (25.0, -3.495)):
      h = FordLongitudinalHarness()
      for _ in range(100):
        acc = h.step(-5.0, v_ego, a_meas=0.0, prpl_tq_min=True)
      self.assertAlmostEqual(acc["AccBrkTot_A_Rq"], floor, delta=0.005)
      self.assertGreaterEqual(acc["AccBrkTot_A_Rq"], -3.5 - 0.1 * min(max(20. - v_ego, 0.), 15.))

  def test_inactive(self):
    h = FordLongitudinalHarness()
    acc = h.step(-1.0, 20.0, long_active=False, a_meas=0.0, prpl_tq_min=True)
    self.assertEqual((acc["AccBrkDecel_B_Rq"], acc["AccPrpl_A_Rq"], acc["Cmbb_B_Enbl"]), (0, -5.0, 0))

  def test_brake_bit_dropped_before_the_abs_monitor_latches(self):
    # braking, then the request turns positive while the ABS's report that its ACC torque is at the minimum never comes
    # (AccBrkTotTqMn_B_Actl held at 0). Brakes cannot make the car faster: wherever the car's own acceleration ends up
    # 1.0 m/s^2 or more below the brake request, the bit must go well before the ABS's monitor latches its ACC braking
    # off for the key cycle. The gas waits for the report, so the car coasts
    def turn(t):
      return -1.0 if t < 2.0 else 1.5
    cases = {  # the planner, the car's acceleration with no brakes, the noise on the acceleration the port reads
      "flat": (turn, lambda t: -0.55, lambda t: 0.0),
      "climb_10": (turn, lambda t: -0.55 if t < 4.0 else -1.55, lambda t: 0.0),
      "descent_then_flat": (turn, lambda t: 0.4 if 2.5 <= t < 5.0 else -0.55, lambda t: 0.0),
      "braking_into_a_climb": (lambda t: -1.0, lambda t: -0.55 if t < 2.0 else -2.5, lambda t: 0.0),
      "noise_06": (turn, lambda t: -0.55, lambda t: 0.6 if int(t / 0.25) % 2 == 0 else -0.6),
    }
    for name, (request, a_free, noise) in cases.items():
      with self.subTest(name):
        def car(t, acc, a_free=a_free):
          if acc and acc["AccBrkDecel_B_Rq"]:  # the ABS holds the car 0.1 under the request, down to nothing
            return min(acc["AccBrkTot_A_Rq"] - 0.1, a_free(t)), t < 1.0
          return a_free(t), t < 1.0
        out = drive(FordLongitudinalHarness(), request, car, 9.0, noise=noise)
        self.assertTrue(any(acc["AccBrkDecel_B_Rq"] for acc in out if acc["t"] < 2.0))
        self.assertLessEqual(max(acc["monitor"] for acc in out), MONITOR_TIME - 0.5)
        for acc in out:
          self.assertNoGasWithBrake(acc)
          if acc["t"] >= 1.0:
            self.assertEqual(acc["AccPrpl_A_Rq"], -5.0)  # the gas waits for the report
        self.assertEqual(out[-1]["AccBrkDecel_B_Rq"], 0)

  def test_brake_release_follows_the_request_with_the_measured_acceleration_late(self):
    # the ABS lets the car go as the brake request rises (it holds the car 0.1 under the request, down to what the car
    # does unbraked) and reports its ACC torque at the minimum once none is left, while the port reads the car's
    # acceleration ACCEL_DELAY late. The request rises at the rise rate alone, whatever the measured acceleration, and
    # the bit drops with the report: hard, -3.5 for 3 s at 30 m/s, then +0.5; ordinary, -2.0 at 25 m/s eased to +0.5
    # over 1 s
    cases = {
      "hard": (30.0, lambda t: -3.5 if t < 3.0 else 0.5),
      "ordinary": (25.0, lambda t: -2.0 if t < 3.0 else min(0.5, -2.0 + 2.5 * (t - 3.0))),
    }
    a_free = -0.3
    for name, (v_ego, request) in cases.items():
      with self.subTest(name):
        def car(t, acc):
          if acc and acc["AccBrkDecel_B_Rq"]:
            return min(acc["AccBrkTot_A_Rq"] - 0.1, a_free), acc["AccBrkTot_A_Rq"] - 0.1 >= a_free
          return a_free, True
        out = drive(FordLongitudinalHarness(), request, car, 6.0, v_ego=v_ego)
        rise = float(np.interp(v_ego, BRAKE_RISE_BP, BRAKE_RISE_V)) * DT_ACC
        braking = [acc for acc in out if acc["t"] >= 3.0 and acc["AccBrkDecel_B_Rq"]]
        self.assertGreater(len(braking), 10)
        for prev, acc in zip(out, out[1:], strict=False):
          if acc["t"] >= 3.0 and acc["AccBrkDecel_B_Rq"]:
            self.assertAlmostEqual(acc["AccBrkTot_A_Rq"], min(request(acc["t"]), prev["AccBrkTot_A_Rq"] + rise), delta=0.006, msg=acc["t"])
        # and the bit goes with the report, one frame after the request is above the car's acceleration
        released = next(acc["t"] for acc in out if acc["t"] >= 3.0 and not acc["AccBrkDecel_B_Rq"])
        self.assertAlmostEqual(released, braking[-1]["t"] + DT_ACC, places=6)
        self.assertGreaterEqual(braking[-1]["AccBrkTot_A_Rq"] - 0.1, a_free - 0.01)

  def test_brake_bit_kept_when_the_gap_comes_and_goes(self):
    # the report missing, the request 0.9 above the car's acceleration for 0.6 s at a time with 0.1 s at 0.5 between:
    # the ABS's monitor starts again at each break and never latches, so the bit stays; the time counts on end, as the
    # monitor's does
    h = FordLongitudinalHarness()
    for _ in range(50):
      acc = h.step(-1.0, 20.0, a_meas=-0.5, prpl_tq_min=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    for k in range(int(4.2 / DT_ACC)):
      acc = h.step(0.0, 20.0, a_meas=-0.9 if k % 35 < 30 else -0.5, brk_tq_min=False, brk_active=True)
      self.assertEqual(acc["AccBrkDecel_B_Rq"], 1, k)

  def test_brake_request_never_lowered(self):
    # braking at -1.0 while a climb slows the truck 0.6 m/s^2 more: the request stays the planner's and the bit stays.
    # A request lowered towards the measured acceleration would brake harder the more the truck slows
    h = FordLongitudinalHarness()
    for _ in range(50):
      acc = h.step(-1.0, 20.0, a_meas=-0.5, prpl_tq_min=True)
    self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
    for _ in range(int(3.0 / DT_ACC)):
      acc = h.step(-1.0, 20.0, a_meas=-1.6, prpl_tq_min=True, brk_tq_min=False, brk_active=True)
      self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
      self.assertAlmostEqual(acc["AccBrkTot_A_Rq"], -1.0, delta=0.01)

  def test_brake_bit_kept_while_the_request_is_not_far_above(self):
    # the report missing, the request only 0.6 above the car's acceleration (inside 0.7): the bit stays, the ABS
    # brakes no harder than asked, and its monitor does not count
    h = FordLongitudinalHarness()
    for _ in range(50):
      acc = h.step(-1.0, 20.0, a_meas=-0.5, prpl_tq_min=True)
    for _ in range(int(3.0 / DT_ACC)):
      acc = h.step(0.05, 20.0, a_meas=-0.55, brk_tq_min=False, brk_active=True)
      self.assertEqual(acc["AccBrkDecel_B_Rq"], 1)
      self.assertNoGasWithBrake(acc)
    self.assertAlmostEqual(acc["AccBrkTot_A_Rq"], 0.05, delta=0.01)

  def test_brake_monitor_deny_is_a_fault(self):
    h = FordLongitudinalHarness()
    h.step(0.0, 20.0, deny=False)
    self.assertFalse(h.CI.CS.out.accFaulted)
    h.step(0.0, 20.0, deny=True)
    self.assertTrue(h.CI.CS.out.accFaulted)

  def test_no_gas_with_brake_other_fords(self):
    for car in (CAR.FORD_EXPLORER_MK6, CAR.FORD_MAVERICK_MK1):  # BluePilot (bp-full): through LongitudinalExt
      h = FordLongitudinalHarness(car)
      for accel, v_ego in ((0.1, 1.0), (-1.0, 20.0), (0.2, 20.0)):
        for _ in range(20):
          acc = h.step(accel, v_ego)
          self.assertNoGasWithBrake(acc)
          if not acc["AccBrkDecel_B_Rq"]:
            self.assertEqual(acc["AccPrpl_A_Pred"], acc["AccPrpl_A_Rq"])
          # pre-charge set and cleared with the brake request
          self.assertEqual(acc["AccBrkPrchg_B_Rq"], acc["AccBrkDecel_B_Rq"])

  def presses(self, h: FordLongitudinalHarness) -> list[str]:
    return [sig for addr, dat, bus in h.sends if addr == 0x83 and bus == h.CAN.main
            for sig in ("CcAslButtnSetIncPress", "CcAslButtnSetDecPress") if self.button_parser(h, dat)[sig]]

  def button_parser(self, h: FordLongitudinalHarness, dat: bytes) -> dict:
    cp = CANParser(DBC[CAR.FORD_F_150_MK14][Bus.pt], [("Steering_Data_FD1", float('nan'))], 0)
    cp.update([(0, [(0x83, dat, 0)])])
    return cp.vl["Steering_Data_FD1"]

  def test_set_speed_stepping(self):
    # BluePilot (bp-full): openpilot owns its cruise speed and presses Set+/Set- once every 0.23 s until the PCM's matches
    h = FordLongitudinalHarness()
    self.assertFalse(h.CP_SP.pcmCruiseSpeed)
    up = []
    for _ in range(50):  # 1 s
      h.step(0.5, 20.0, set_speed=50 * CV.MPH_TO_MS, pcm_set_mph=45)
      up += self.presses(h)
    self.assertEqual(up, ["CcAslButtnSetIncPress"] * len(up))
    self.assertTrue(len(up) in (4, 5))
    down = []
    for _ in range(50):
      h.step(0.5, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=45)
      down += self.presses(h)
    self.assertEqual(down, ["CcAslButtnSetDecPress"] * len(down))
    self.assertTrue(len(down) in (4, 5))
    for set_speed, pcm in ((45, 45), (10, 15), (0, 45)):
      for _ in range(50):
        h.step(0.5, 20.0, set_speed=set_speed * CV.MPH_TO_MS, pcm_set_mph=pcm)
        self.assertEqual(self.presses(h), [], (set_speed, pcm))
    # nothing while openpilot is not engaged
    for _ in range(50):
      h.step(0.5, 20.0, long_active=False, set_speed=50 * CV.MPH_TO_MS, pcm_set_mph=45)
      self.assertEqual(self.presses(h), [])

  def test_no_presses_against_the_driver(self):
    # BluePilot (bp-full): while the driver holds a cruise button the PCM counts each of our frames as a release and a
    # new press of the driver's button (5 mph a frame on a held Set+), so nothing is pressed while any cruise button the
    # PCM reads is down, nor for 0.4 s after it is released
    h = FordLongitudinalHarness()
    held, after = [], []
    for k in range(int(2.5 / DT_ACC)):  # the driver holds Set+ for 2.5 s; openpilot's cruise speed is below the PCM's
      h.step(0.0, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=45 + k // 25, wheel={"CcAslButtnSetIncPress": 1})
      held += self.presses(h)
    for _ in range(int(0.4 / DT_ACC)):
      h.step(0.0, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=50, wheel={})
      after += self.presses(h)
    self.assertEqual(held, [])
    self.assertEqual(after, [])
    later = []
    for _ in range(int(0.4 / DT_ACC)):
      h.step(0.0, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=50, wheel={})
      later += self.presses(h)
    self.assertEqual(later, ["CcAslButtnSetDecPress"] * 2)

  def test_presses_land_at_every_wheel_alignment(self):
    # BluePilot (bp-full): the PCM rebuilds its switch word from the latest Steering_Data_FD1 alone, so a press frame
    # of ours is lost when the steering wheel's own frame (every 100 ms) follows it within the PCM's receive period
    # (taken as one 10 ms control frame). Presses every 200 ms all sit at one alignment to the wheel's frames, so at the
    # wrong one every press is lost and the PCM's set speed never moves; the press period must visit every alignment
    h = FordLongitudinalHarness()
    for _ in range(int(5.0 / DT_ACC)):  # openpilot's cruise speed 10 mph above the PCM's, for 5 s
      h.step(0.0, 20.0, set_speed=55 * CV.MPH_TO_MS, pcm_set_mph=45)
    press_frames = [n for n, sends in enumerate(h.frame_sends)
                    if any(addr == 0x83 and bus == h.CAN.main for addr, _, bus in sends)]
    self.assertGreaterEqual(len(press_frames), 20)
    for wheel_phase in range(10):  # the wheel's frame in the same 10 ms as ours: our press is lost
      landed = sum(1 for n in press_frames if n % 10 != wheel_phase)
      self.assertGreaterEqual(landed, 10, wheel_phase)

  def test_pitch_logged_after_braking(self):
    # BluePilot (bp-full): one log line per hand-back from braking, pitch beside what the truck did for 3 s
    h = FordLongitudinalHarness()
    with self.assertLogs(carlog, level="INFO") as logs:
      for _ in range(50):
        h.step(-1.0, 20.0, a_meas=-0.5, prpl_tq_min=True)
      for _ in range(200):
        h.step(0.3, 20.0, a_meas=-0.5, brk_tq_min=True)
    lines = [r.msg for r in logs.records if isinstance(r.msg, dict) and r.msg.get("event") == "ford_lon_handback"]
    self.assertEqual(len(lines), 1)
    self.assertEqual(len(lines[0]["samples"]), int(3.0 / DT_ACC))
    self.assertEqual(len(lines[0]["samples"][0]), len(lines[0]["fields"]))

  def test_pid_limits(self):
    h = FordLongitudinalHarness()
    accel_min, accel_max = h.CI.get_pid_accel_limits(h.CI.CP, h.CP_SP, 4.0, 30.0)
    self.assertAlmostEqual(accel_min, -4.99, places=2)
    self.assertAlmostEqual(h.CI.get_pid_accel_limits(h.CI.CP, h.CP_SP, 27.0 * CV.KPH_TO_MS * 3.6, 0.0)[0], -3.495, places=2)

  def test_no_braking_from_the_limit(self):
    # the PCM's limit is on propulsion, while the PID's output is one command for the engine and the brakes: above the
    # PCM's set speed (the driver lowered it, resumed below the car's speed, or let go of the accelerator past it) the
    # limit must not push the command below what the planner asked, or the truck is braked harder than planned
    h = FordLongitudinalHarness()
    for v_kph, set_kph in ((108., 88.5), (101., 88.5), (100., 80.5), (120., 96.6), (160., 143.2)):
      accel_min, accel_max = h.CI.get_pid_accel_limits(h.CI.CP, h.CP_SP, v_kph * CV.KPH_TO_MS, set_kph * CV.KPH_TO_MS)
      self.assertEqual(accel_max, 0., (v_kph, set_kph))
      for a_target in (-1.2, -0.5, 0.):
        self.assertEqual(min(max(a_target, accel_min), accel_max), a_target, (v_kph, set_kph, a_target))
    # below the set speed the PCM's limit as before
    self.assertAlmostEqual(h.CI.get_pid_accel_limits(h.CI.CP, h.CP_SP, 78.5 * CV.KPH_TO_MS, 80.5 * CV.KPH_TO_MS)[1], 0.28, places=2)

  def test_limit_by_speed(self):
    # far below the set speed the PCM passes on no more than its limit by speed, and never more than ACCEL_MAX (its own
    # is 2.25 m/s^2 below 32 km/h)
    h = FordLongitudinalHarness()
    for v_kph, limit in ((0., 2.0), (20., 2.0), (48., 1.36), (97., 1.0), (145., 0.65)):
      accel_max = h.CI.get_pid_accel_limits(h.CI.CP, h.CP_SP, v_kph * CV.KPH_TO_MS, (v_kph + 60.) * CV.KPH_TO_MS)[1]
      self.assertAlmostEqual(accel_max, limit, places=2, msg=v_kph)

  def test_no_presses_while_any_driver_button_is_down(self):
    # BluePilot (bp-full): every press signal of Steering_Data_FD1 the PCM receives (the DBC's), each alone: nothing is
    # pressed while it is down nor for 0.4 s after, and the presses come back after that
    dbc = open(os.path.join(DBC_PATH, DBC[CAR.FORD_F_150_MK14][Bus.pt] + ".dbc")).read()
    frame = dbc[dbc.index("BO_ 131 Steering_Data_FD1"):].split("\n\n")[0]
    buttons = [line.split()[1] for line in frame.splitlines()[1:]
               if line.split()[1].endswith("Press") and "PCM" in line.split()[-1].split(",")]
    self.assertEqual(len(buttons), 15)
    for button in buttons:
      with self.subTest(button):
        h = FordLongitudinalHarness()
        held, after, later = [], [], []
        for _ in range(int(1.0 / DT_ACC)):
          h.step(0.0, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=45, wheel={button: 1})
          held += self.presses(h)
        for _ in range(int(0.4 / DT_ACC)):
          h.step(0.0, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=45, wheel={})
          after += self.presses(h)
        for _ in range(int(0.5 / DT_ACC)):
          h.step(0.0, 20.0, set_speed=40 * CV.MPH_TO_MS, pcm_set_mph=45, wheel={})
          later += self.presses(h)
        self.assertEqual((held, after), ([], []))
        self.assertGreater(len(later), 0)


if __name__ == "__main__":
  unittest.main()
