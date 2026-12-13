"""BluePilot (bp-full): Continental VLE / Veoneer longitudinal, F-150 auto-resume, and PCM F188 ceilings."""
import math
import unittest
from types import SimpleNamespace as NS

from unittest.mock import patch

from opendbc.can import CANPacker, CANParser
from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, Bus, gen_empty_fingerprint, structs
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.ford.carcontroller import CarController
from opendbc.car.ford.carstate import CarState
from opendbc.car.ford.fordcan import CanBus
from opendbc.car.ford.interface import CarInterface
from opendbc.car.ford.values import CAR, DBC, CarControllerParams, Ecu
from opendbc.car.interfaces import V_CRUISE_MAX
from opendbc.sunnypilot.car.ford.bluepilot.acc_continental import (
  EXPLORER_BRAKE_FALL_EMERGENCY_RATE, EXPLORER_BRAKE_FALL_RATE, EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP,
  EXPLORER_LAUNCH_FLAT_GAS_CAP, EXPLORER_PRECHARGE_ACCEL, EXPLORER_STOP_PREBUILD_ACCEL, AccCommandExplorer,
)
from opendbc.sunnypilot.car.ford.bluepilot.acc_veoneer import (
  AUTO_RESUME_ACTIVE, AUTO_RESUME_OFF, AUTO_RESUME_PENDING, AccCommandVeoneer, AccTargetSpeed, AutoResumeExt,
)
from opendbc.sunnypilot.car.ford.bluepilot.longitudinal_ext import FORD_CONTINENTAL_VLE_CARS, FORD_VEONEER_LONG_CARS
from opendbc.sunnypilot.car.ford.bluepilot.pcm_limits import (
  PCM_F188_ACCEL_LIMITS, get_ford_pid_accel_limits, get_pcm_accel_limit, get_pcm_f188,
)

LongCtrlState = structs.CarControl.Actuators.LongControlState


def _fb(accel=0.0, propulsion_at_min=False, brake_at_min=True, brake_active=False, stop_active=False,
        brake_torque=0.0, cruise_active=True, override=False, brake_pressed=False, stopped=False):
  return {
    "accel": accel, "propulsion_at_min": propulsion_at_min, "brake_at_min": brake_at_min,
    "brake_active": brake_active, "stop_active": stop_active, "brake_torque": brake_torque,
    "cruise_active": cruise_active, "override": override, "brake_pressed": brake_pressed, "stopped": stopped,
  }


def _rearm(cmd: AccCommandExplorer, n: int = 5):
  for _ in range(n):
    cmd.update(False, 0.0, 10.0, False, False, _fb())


class TestContinentalVleAcc(unittest.TestCase):
  def test_rule_e1_floor_gated_release_timeout_and_missing_torque(self):
    cmd = AccCommandExplorer()
    _rearm(cmd)
    # Latch braking on propulsion_at_min
    cmd.update(True, 0.0, 20.0, False, False, _fb(accel=0.0))
    for _ in range(40):
      cmd.update(True, 0.0, 20.0, False, False, _fb(accel=0.0))
    _, _, decel, _, _ = cmd.update(True, -1.0, 20.0, False, False, _fb(accel=-0.5, propulsion_at_min=True))
    self.assertTrue(decel)
    # Release blocked while BrkTot_Tq_Actl > 150 Nm even if AccBrkTotTqMn_B_Actl == 1
    _, _, decel, _, _ = cmd.update(True, 0.5, 20.0, False, False, _fb(accel=-0.2, brake_at_min=True, brake_torque=250.0))
    self.assertTrue(decel)
    # Once torque drops <= 150 Nm, decel releases cleanly
    _, _, decel, _, _ = cmd.update(True, 0.5, 20.0, False, False, _fb(accel=-0.2, brake_at_min=True, brake_torque=140.0))
    self.assertFalse(decel)

    # Bounded 0.8 s timeout releases even if torque sensor stays high (> 150 Nm)
    _rearm(cmd)
    for _ in range(40):
      cmd.update(True, 0.0, 20.0, False, False, _fb(accel=0.0))
    cmd.update(True, -1.0, 20.0, False, False, _fb(accel=-0.5, propulsion_at_min=True))
    for _ in range(39):
      _, _, decel, _, _ = cmd.update(True, 0.0, 20.0, False, False, _fb(accel=-0.3, brake_at_min=True, brake_torque=400.0))
    self.assertTrue(decel)
    _, _, decel, _, _ = cmd.update(True, 0.0, 20.0, False, False, _fb(accel=-0.3, brake_at_min=True, brake_torque=400.0))
    self.assertFalse(decel)

    # Missing/None torque falls back to brake_at_min alone
    _rearm(cmd)
    for _ in range(40):
      cmd.update(True, 0.0, 20.0, False, False, _fb(accel=0.0, brake_torque=None))
    cmd.update(True, -1.0, 20.0, False, False, _fb(accel=-0.5, propulsion_at_min=True, brake_torque=None))
    _, _, decel, _, _ = cmd.update(True, 0.5, 20.0, False, False, _fb(accel=-0.2, brake_at_min=True, brake_torque=None))
    self.assertFalse(decel)

  def test_rule_e1_state4_cancel_pulse_and_standstill_gate(self):
    cmd = AccCommandExplorer()
    _rearm(cmd)
    # Moving (> 0.5 m/s) with residual torque > 150 Nm wanting gas fires 6-frame cancel pulse (D=1, S=0, P=0)
    pulses = []
    for _ in range(8):
      gas, brk, d, s, p = cmd.update(True, 0.6, 5.0, False, False, _fb(accel=-0.3, brake_torque=300.0))
      pulses.append((gas, brk, d, s, p))
    for gas, brk, d, s, p in pulses[:6]:
      self.assertEqual((d, s, p), (True, False, False))
      self.assertEqual(gas, CarControllerParams.INACTIVE_GAS)
      self.assertGreaterEqual(brk, 0.3)
    # Spent after 6 frames -> returns propulsion without infinite pulse loop
    self.assertEqual(pulses[6][2], False)
    self.assertGreater(pulses[6][0], 0.0)

    # At standstill (<= 0.5 m/s), cancel pulse never fires
    cmd2 = AccCommandExplorer()
    _rearm(cmd2)
    gas, _, d, s, p = cmd2.update(True, 0.5, 0.2, False, False, _fb(accel=0.0, brake_torque=300.0))
    self.assertEqual((d, s, p), (False, False, False))
    self.assertAlmostEqual(gas, 0.5)

  def test_rule_e2_e7_shortfall_falling_slew_and_firm_precharge(self):
    cmd = AccCommandExplorer()
    _rearm(cmd)
    # Shortfall integrates (0.0 - (-0.8) - 0.05) * 0.02 = 0.015 m/s per frame -> crosses 0.3 m/s on frame 20
    latched_at = None
    for f in range(30):
      _, brk, d, _, p = cmd.update(True, -0.8, 25.0, False, False, _fb(accel=0.0))
      if d:
        latched_at = (f, brk, p)
        break
    assert latched_at is not None
    self.assertGreaterEqual(latched_at[0], 18)
    # First latched frame slews at 3.5 m/s^3 (0.07 m/s^2 per 20 ms), so pre-charge stays off until <= -0.8 m/s^2
    self.assertAlmostEqual(latched_at[1], -EXPLORER_BRAKE_FALL_RATE * 0.02, places=3)
    self.assertFalse(latched_at[2])

    # Emergency demand (< -2.2 m/s^2) slews at 5.0 m/s^3 and sets pre-charge once <= -0.8 m/s^2
    prev = latched_at[1]
    saw_precharge = False
    for _ in range(15):
      _, brk, d, _, p = cmd.update(True, -2.8, 25.0, False, False, _fb(accel=prev, brake_active=True))
      self.assertTrue(d)
      self.assertAlmostEqual(prev - brk, EXPLORER_BRAKE_FALL_EMERGENCY_RATE * 0.02, places=3)
      prev = brk
      if brk <= EXPLORER_PRECHARGE_ACCEL:
        self.assertTrue(p)
        saw_precharge = True
    self.assertTrue(saw_precharge)

  def test_rule_e3_rearm_and_unanswered_watchdog(self):
    cmd = AccCommandExplorer()
    # Starts needing 0.1 s (5 frames) low re-arm before active commands go out
    for _ in range(4):
      _, _, d, s, p = cmd.update(True, -1.0, 15.0, True, False, _fb())
      self.assertEqual((d, s, p), (False, False, False))
    # 5th frame finishes re-arm; next frame accepts braking
    cmd.update(True, -1.0, 15.0, True, False, _fb())
    _, _, d, _, _ = cmd.update(True, -1.0, 15.0, True, False, _fb())
    self.assertTrue(d)

    # Unanswered active braking (brake_active=False for 0.5 s = 25 frames) drops bits and forces re-arm
    cmd2 = AccCommandExplorer()
    _rearm(cmd2)
    for _ in range(40):
      cmd2.update(True, 0.0, 20.0, False, False, _fb(accel=0.0))
    dropped = False
    for _ in range(30):
      _, _, d, _, _ = cmd2.update(True, -1.5, 20.0, False, False, _fb(accel=0.0, propulsion_at_min=True, brake_active=False))
      if not d and cmd2.need_rearm:
        dropped = True
        break
    self.assertTrue(dropped)

  def test_rule_e4_stop_bit_prebuild_and_override_launch_guard(self):
    cmd = AccCommandExplorer()
    _rearm(cmd)
    # Above 1.1 m/s: stop bit stays False
    _, _, d, s, p = cmd.update(True, -1.0, 2.0, True, False, _fb(brake_torque=600.0))
    self.assertEqual((d, s, p), (True, False, True))

    # Near rest (< 0.4 m/s) with low torque (< 400 Nm): pre-builds on D=1, S=0, P=1 at <= -0.70 m/s^2 until >= 1300 Nm
    _, brk, d, s, p = cmd.update(True, -0.2, 0.2, True, False, _fb(accel=0.0, brake_torque=200.0))
    self.assertEqual((d, s, p), (True, False, True))
    self.assertLessEqual(brk, EXPLORER_STOP_PREBUILD_ACCEL + 1e-6)
    _, _, d, s, p = cmd.update(True, -0.2, 0.1, True, False, _fb(accel=0.0, brake_torque=1350.0))
    self.assertEqual((d, s, p), (True, True, True))

    # Moving (> 0.4 m/s) or accelerating forward (> 0.10 m/s^2) with low torque does NOT enter pre-build or set S=1
    cmd_roll = AccCommandExplorer()
    _rearm(cmd_roll)
    _, brk, d, s, p = cmd_roll.update(True, -0.3, 0.7, True, False, _fb(accel=0.0, brake_torque=100.0))
    self.assertEqual((d, s, p), (True, False, False))
    self.assertAlmostEqual(brk, -0.3)

    # Post-gas-tap launch guard suppresses mild stopping while PCM standstill clears
    cmd_ov = AccCommandExplorer()
    cmd_ov.update(True, 0.0, 0.0, False, True, _fb(override=True))
    _rearm(cmd_ov)
    cmd_ov.update(True, 0.0, 0.0, False, True, _fb(override=True))
    # Immediately after override, mild stopping (-0.15 m/s^2) coasts free (D=0, S=0, P=0)
    cmd_ov.need_rearm = False
    _, _, d, s, p = cmd_ov.update(True, -0.15, 0.3, True, True, _fb(brake_torque=50.0))
    self.assertEqual((d, s, p), (False, False, False))

  def test_rule_e5_launch_bleed_downhill_uphill_and_breakaway_cap(self):
    # Flat launch: capped at 0.20 m/s^2 while hold bleeds, then <= 0.40 m/s^2 until v_ego >= 0.25 m/s
    cmd = AccCommandExplorer()
    _rearm(cmd)
    cmd.update(True, -0.5, 0.0, True, False, _fb(stopped=True, stop_active=True, brake_torque=1100.0))
    gas_bleed, _, d, s, p = cmd.update(True, 1.5, 0.0, False, False, _fb(stop_active=True, brake_torque=950.0))
    self.assertEqual((d, s, p), (False, False, False))
    self.assertAlmostEqual(gas_bleed, EXPLORER_LAUNCH_FLAT_GAS_CAP)
    # Once hold clears below 0.25 m/s, gas stays capped at <= 0.40 m/s^2; above 0.25 m/s it ramps freely
    for _ in range(12):
      gas_low, _, _, _, _ = cmd.update(True, 1.5, 0.1, False, False, _fb(stop_active=False, brake_torque=50.0))
    self.assertLessEqual(gas_low, EXPLORER_LAUNCH_BREAKAWAY_GAS_CAP + 1e-6)
    for _ in range(60):
      gas_free, _, _, _, _ = cmd.update(True, 1.5, 0.5, False, False, _fb(stop_active=False, brake_torque=50.0))
    self.assertAlmostEqual(gas_free, 1.5)

    # Real downhill (< -0.35 m/s^2) holds 0.0 m/s^2 while bleeding; real climb (> 0.15 m/s^2) allows climb torque
    cmd_dh = AccCommandExplorer()
    _rearm(cmd_dh)
    cmd_dh.update(True, -0.5, 0.0, True, False, _fb(stopped=True, stop_active=True, brake_torque=1100.0))
    gas_dh, _, _, _, _ = cmd_dh.update(True, 1.0, 0.0, False, False, _fb(stop_active=True, brake_torque=950.0),
                                       accel_due_to_pitch=-0.5)
    self.assertAlmostEqual(gas_dh, 0.0)

    cmd_up = AccCommandExplorer()
    _rearm(cmd_up)
    cmd_up.update(True, -0.5, 0.0, True, False, _fb(stopped=True, stop_active=True, brake_torque=1100.0))
    gas_up, _, _, _, _ = cmd_up.update(True, 1.5, 0.0, False, False, _fb(stop_active=True, brake_torque=1100.0),
                                       accel_due_to_pitch=0.6)
    self.assertGreater(gas_up, 0.8)


class TestVeoneerAutoResumeAndTargetSpeed(unittest.TestCase):
  def test_veoneer_brake_latch_release_and_invalid_accel_guard(self):
    cmd = AccCommandVeoneer()
    # Sentinel accel (+17.905) must not trigger bogus release or corrupt shortfall
    for _ in range(40):
      cmd.update(True, 0.0, 20.0, False, False, _fb(accel=0.0))
    _, _, d, _ = cmd.update(True, -1.0, 20.0, False, False, _fb(accel=0.0, propulsion_at_min=True))
    self.assertTrue(d)
    _, _, d, _ = cmd.update(True, 0.5, 20.0, False, False, _fb(accel=17.905, brake_at_min=True))
    self.assertTrue(d)
    _, _, d, _ = cmd.update(True, 0.5, 20.0, False, False, _fb(accel=-0.2, brake_at_min=True))
    self.assertFalse(d)

  def test_f150_auto_resume_pending_active_and_fallback(self):
    cp_f150 = NS(openpilotLongitudinalControl=True, carFingerprint=CAR.FORD_F_150_MK14)
    ar = AutoResumeExt(cp_f150)
    cc_stop = NS(longActive=True, cruiseControl=NS(resume=False))
    cs_stop = NS(acc_feedback={"stopped": True}, out=NS(cruiseState=NS(standstill=True)))
    # Dwell 0.10 s (5 ACC frames) in Pending
    for _ in range(5):
      req, stopping = ar.update_acc(cc_stop, cs_stop, True)
      self.assertEqual((req, stopping), (AUTO_RESUME_PENDING, True))
    # Resume requested -> suppresses 0x083 RES for 0.30 s (30 frames at 100 Hz) while sending AccAutoResum_D_Rq=2, S=0
    cc_res = NS(longActive=True, cruiseControl=NS(resume=True))
    suppressed = [ar.suppress_resume_button(cc_res, cs_stop) for _ in range(35)]
    self.assertEqual(suppressed[:30], [True] * 30)
    self.assertEqual(suppressed[30:], [False] * 5)
    req, stopping = ar.update_acc(cc_res, cs_stop, True)
    self.assertEqual((req, stopping), (AUTO_RESUME_ACTIVE, False))

    # Disabled on non-F150
    ar_other = AutoResumeExt(NS(openpilotLongitudinalControl=True, carFingerprint=CAR.FORD_EXPLORER_MK6))
    self.assertFalse(ar_other.suppress_resume_button(cc_res, cs_stop))
    self.assertEqual(ar_other.update_acc(cc_stop, cs_stop, True), (AUTO_RESUME_OFF, True))

  def test_target_speed_lead_no_lead_and_slew_limit(self):
    ts = AccTargetSpeed()
    self.assertAlmostEqual(ts.update(30.0, 20.0, lead=False), 30.0 * CV.MS_TO_KPH, places=2)
    # With a lead, slews down at most 0.5 km/h per frame toward min(set, plan)
    first = ts.last
    assert first is not None
    nxt = ts.update(30.0, 20.0, lead=True)
    self.assertAlmostEqual(first - nxt, 0.5, places=4)


class TestPcmLimitsAndFleetParams(unittest.TestCase):
  def test_pcm_f188_ceilings_and_non_negative_invariant(self):
    fw_pb = [NS(ecu=Ecu.engine, fwVersion=b"ML3A-14C204-VHM\x00\x00")]
    fw_bronco = [NS(ecu=Ecu.engine, fwVersion=b"NB3A-14C204-LH\x00")]
    self.assertEqual(get_pcm_f188(fw_pb), "ML3A-14C204-VHM")
    # Bronco 6G capped at 1.36 m/s^2 at launch; PowerBoost reaches CarControllerParams.ACCEL_MAX (2.0 on bp-full)
    self.assertAlmostEqual(get_pcm_accel_limit(5.0, 30.0, car=CAR.FORD_BRONCO_SPORT_MK1, car_fw=fw_bronco), 1.36, places=2)
    self.assertAlmostEqual(get_pcm_accel_limit(5.0, 30.0, car=CAR.FORD_F_150_MK14, car_fw=fw_pb), CarControllerParams.ACCEL_MAX, places=2)
    # Above set speed always clamps >= 0.0 (never requests braking) across every F188 profile
    for strategy in PCM_F188_ACCEL_LIMITS:
      fw = [NS(ecu=Ecu.engine, fwVersion=strategy.encode())]
      lim = get_pcm_accel_limit(35.0, 25.0, car_fw=fw)
      self.assertEqual(lim, 0.0)
    # Explorer 2020-23 fallback table
    self.assertGreater(get_pcm_accel_limit(10.0, 30.0, car=CAR.FORD_EXPLORER_MK6), 1.0)
    self.assertEqual(get_pcm_accel_limit(35.0, 25.0, car=CAR.FORD_EXPLORER_MK6), 0.0)

    # get_ford_pid_accel_limits hooks F-150 / Explorer / F188 platforms and returns None for generic cars
    cp_exp = NS(carFingerprint=CAR.FORD_EXPLORER_MK6, carFw=[])
    limits = get_ford_pid_accel_limits(cp_exp, 15.0, 30.0)
    assert limits is not None
    lo, hi = limits
    self.assertEqual(lo, CarControllerParams.ACCEL_MIN)
    self.assertLessEqual(hi, CarControllerParams.ACCEL_MAX)
    self.assertIsNone(get_ford_pid_accel_limits(NS(carFingerprint=CAR.FORD_FOCUS_MK4, carFw=[]), 15.0, 30.0))

  def test_fleet_ki_delay_and_end_to_end_accdata_within_limits(self):
    fp = gen_empty_fingerprint()
    fp[0][0x5A] = 8
    for car in (*FORD_VEONEER_LONG_CARS, *FORD_CONTINENTAL_VLE_CARS):
      with self.subTest(car=str(car)):
        CP = CarInterface.get_params(car, fp, [], True, False, False)
        for got, exp in zip(CP.longitudinalTuning.kiBP, [0.0, 0.3, 1.0], strict=True):
          self.assertAlmostEqual(got, exp, places=5)
        for got, exp in zip(CP.longitudinalTuning.kiV, [0.0, 0.0, 0.5], strict=True):
          self.assertAlmostEqual(got, exp, places=5)
        expected_delay = 0.20 if car == CAR.FORD_F_150_LIGHTNING_MK1 else 0.30
        self.assertAlmostEqual(CP.longitudinalActuatorDelay, expected_delay)

        CI = CarInterface(CP, structs.CarParamsSP())
        assert isinstance(CI.CS, CarState)
        self.assertTrue("stopped" in CI.CS.acc_feedback)
        packer = CANPacker(DBC[car][Bus.pt])
        can = CanBus(CP)
        CC = structs.CarControl(
          enabled=True, longActive=True, orientationNED=[0.0, math.radians(-2.0) / ACCELERATION_DUE_TO_GRAVITY, 0.0],
          actuators=structs.CarControl.Actuators(accel=-2.5, longControlState=LongCtrlState.pid),
        ).as_reader()
        cc_sp_on = structs.CarControlSP(params=[structs.CarControlSP.Param(key="ford_firmware_long", value=b"1")])
        for frame in range(12):
          t = (frame + 1) * 10_000_000
          msgs = [
            packer.make_can_msg("EngBrakeData", can.main, {"CcStat_D_Actl": 4, "PrplTqMnSat_B_Actl": 1}),
            packer.make_can_msg("DesiredTorqBrk", can.main, {"VehLongOvrGnd_A_Est": 0.0, "AccBrkTotTqMn_B_Actl": 1}),
            packer.make_can_msg("BrakeSnData_4", can.main, {"BrkTot_Tq_Actl": 0.0}),
            packer.make_can_msg("ACCDATA", can.camera, {"CmbbEngTqMn_B_Rq": 1 if frame >= 8 else 0}),
          ]
          CI.update([(t, msgs)])
          _, sends = CI.apply(CC, cc_sp_on, t)
          for addr, dat, bus in sends:
            if addr == 0x186 and bus == can.main:
              parser = CANParser(DBC[car][Bus.pt], [("ACCDATA", float('nan'))], can.main)
              parser.update([(t, [(addr, dat, bus)])])
              acc = parser.vl["ACCDATA"]
              self.assertGreaterEqual(acc["AccBrkTot_A_Rq"], CarControllerParams.ACCEL_MIN - 0.01)
              self.assertLessEqual(acc["AccBrkTot_A_Rq"], CarControllerParams.ACCEL_MAX + 0.01)
              if frame >= 10:
                self.assertEqual(acc["CmbbEngTqMn_B_Rq"], 1)

  def test_opt_in_off_uses_existing_longitudinal_ext_unchanged(self):
    fp = gen_empty_fingerprint()
    fp[0][0x5A] = 8
    for car in (CAR.FORD_EXPLORER_MK6, CAR.FORD_F_150_MK14):
      with self.subTest(car=str(car)):
        CP = CarInterface.get_params(car, fp, [], True, False, False)
        CI = CarInterface(CP, structs.CarParamsSP())
        assert isinstance(CI.CS, CarState)
        assert isinstance(CI.CC, CarController)
        # acc_feedback is initialized in CarState.__init__() before any CarState.update() call
        self.assertTrue("stopped" in CI.CS.acc_feedback)
        CI.update([(10_000_000, [])])
        can = CanBus(CP)
        CC = structs.CarControl(
          enabled=True, longActive=True,
          actuators=structs.CarControl.Actuators(accel=0.8, speed=15.0, longControlState=LongCtrlState.pid),
          hudControl=structs.CarControl.HUDControl(setSpeed=20.0, leadVisible=True),
        ).as_reader()
        # With opt-in off (default or disable_BP_long_UI=1), CarController uses existing LongitudinalExt unchanged
        for cc_sp in (
          structs.CarControlSP(),
          structs.CarControlSP(params=[
            structs.CarControlSP.Param(key="ford_firmware_long", value=b"1"),
            structs.CarControlSP.Param(key="disable_BP_long_UI", value=b"1"),
          ]),
        ):
          with patch("opendbc.car.ford.carcontroller.step_firmware_acc") as mock_fw, \
               patch.object(CI.CC.bp_long, "update", wraps=CI.CC.bp_long.update) as spy_bp:
            new_act, sends = CI.apply(CC, cc_sp, 10_000_000)
            mock_fw.assert_not_called()
            if CI.CC.frame % CarControllerParams.ACC_CONTROL_STEP == 1:
              spy_bp.assert_called_once()
              acc_msgs = [(addr, dat, bus) for addr, dat, bus in sends if addr == 0x186 and bus == can.main]
              self.assertEqual(len(acc_msgs), 1)
              parser = CANParser(DBC[car][Bus.pt], [("ACCDATA", float('nan'))], can.main)
              parser.update([(10_000_000, acc_msgs)])
              acc = parser.vl["ACCDATA"]
              self.assertAlmostEqual(acc["AccPrpl_A_Pred"], -5.0, places=2)
              self.assertEqual(acc["AccAutoResum_D_Rq"], 0)
              self.assertAlmostEqual(acc["AccVeh_V_Trg"], V_CRUISE_MAX, places=0)
              self.assertAlmostEqual(new_act.accel, CI.CC.accel, places=5)
            # Advance frame to next 50 Hz step for the second cc_sp check
            CI.CC.frame = 0


if __name__ == '__main__':
  unittest.main()
