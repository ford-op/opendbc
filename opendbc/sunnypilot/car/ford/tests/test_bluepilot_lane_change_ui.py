"""BluePilot (bp-full): cluster lane-change display (0x4D6), sunnypilot/car/ford/bluepilot/lane_change_ui.py."""
import unittest
from types import SimpleNamespace as NS

from opendbc.can import CANPacker, CANParser
from opendbc.car import structs
from opendbc.car.ford.values import CarControllerParams, FordFlags
from opendbc.sunnypilot.car.ford.bluepilot import fordcan_ext
from opendbc.sunnypilot.car.ford.bluepilot.hud_ext import HudExt
from opendbc.sunnypilot.car.ford.bluepilot.lane_change_ui import (CLEAR_FRAMES, LEFT, MIN_SPEED, MPH_TO_MS, RIGHT,
                                                                  LaneChangeDisplay, display_state, lane_change_min_speed)

DBC = "ford_lincoln_base_pt"
ADDR = 0x4D6
CAN = NS(main=0, camera=2)
OFF, PRE, STARTING, FINISHING = 0, 1, 2, 3
NONE = 0

# every distinct 0x4D6 frame seen on a stock BlueCruise F-150, and on a Mach-E while BluePilot steers
F150_FRAMES = ['0000a60400401008', '0003a60400401008', '0000a60800401010', '0000a6070040100e',
               '0000a6060040100c', '0000a60000401000', '0000a6050040100a']
MACHE_FRAMES = ['0000a60000400000']
HIGHWAY = 30.0


def parse(hexes):
  cp = CANParser(DBC, [("LaneChange_Disp", float('nan'))], 2)
  out = []
  for i, h in enumerate(hexes):
    cp.update([(int((i + 1) * 1e9), [(ADDR, bytes.fromhex(h), 2)])])
    out.append(dict(cp.vl["LaneChange_Disp"]))
  return out


class TestLayout(unittest.TestCase):
  def test_round_trip_every_stock_frame(self):
    packer = CANPacker(DBC)
    frames = F150_FRAMES + MACHE_FRAMES
    for h, vals in zip(frames, parse(frames), strict=True):
      msg = fordcan_ext.create_lane_change_ui_msg(packer, CAN, fordcan_ext.lane_change_disp_values(vals))
      self.assertEqual(msg[1].hex(), h)

  def test_state_lands_in_byte3_and_byte7(self):
    packer = CANPacker(DBC)
    stock = parse(MACHE_FRAMES)[0]
    for state, b3, b7 in ((4, 0x04, 0x08), (5, 0x05, 0x0A), (6, 0x06, 0x0C), (7, 0x07, 0x0E), (8, 0x08, 0x10)):
      dat = fordcan_ext.create_lane_change_ui_msg(packer, CAN, fordcan_ext.lane_change_disp_values(stock, state))[1]
      self.assertEqual((dat[3], dat[7]), (b3, b7))
      self.assertEqual(dat[:3] + dat[4:7], bytes.fromhex('0000a6004000'))


class TestStateMapping(unittest.TestCase):
  def test_display_state(self):
    self.assertEqual(display_state(OFF, NONE, True), 4)
    self.assertEqual(display_state(OFF, NONE, False), 0)
    self.assertEqual(display_state(PRE, NONE, True), 4)
    self.assertEqual(display_state(PRE, LEFT, True), 5)
    self.assertEqual(display_state(PRE, RIGHT, True), 6)
    self.assertEqual(display_state(STARTING, LEFT, True), 7)
    self.assertEqual(display_state(FINISHING, LEFT, True), 7)
    self.assertEqual(display_state(STARTING, RIGHT, True), 8)
    self.assertEqual(display_state(FINISHING, RIGHT, False), 8)

  def test_sequence_with_clear_frames(self):
    d = LaneChangeDisplay()
    seq = [(OFF, NONE)] * 3 + [(PRE, RIGHT)] * 3 + [(STARTING, RIGHT)] * 3 + [(FINISHING, RIGHT)] * 3 + \
          [(OFF, NONE)] * (CLEAR_FRAMES + 2)
    out = [d.update(s, dr, HIGHWAY) for s, dr in seq]
    self.assertEqual(out, [4] * 3 + [6] * 3 + [8] * 6 + [0] * CLEAR_FRAMES + [4] * 2)

  def test_speed_hysteresis(self):
    d = LaneChangeDisplay()
    self.assertEqual(d.update(OFF, NONE, MIN_SPEED - 0.1), 0)
    self.assertEqual(d.update(OFF, NONE, MIN_SPEED), 4)
    self.assertEqual(d.update(OFF, NONE, MIN_SPEED - 0.3), 4)
    self.assertEqual(d.update(OFF, NONE, MIN_SPEED - 0.5), 0)

  def test_pause_lane_change_under_speed(self):
    self.assertEqual(lane_change_min_speed(False, 43, False), MIN_SPEED)
    self.assertAlmostEqual(lane_change_min_speed(True, 43, False), 43 * MPH_TO_MS)
    self.assertAlmostEqual(lane_change_min_speed(True, 70, True), 70 / 3.6)
    self.assertEqual(lane_change_min_speed(True, 10, False), MIN_SPEED)


def _param(key, value):
  return NS(key=key, value=value.encode())


class TestHudSending(unittest.TestCase):
  def setUp(self):
    self.packer = CANPacker(DBC)
    self.stock = parse(MACHE_FRAMES)[0]

  def make(self, canfd=True):
    CP = structs.CarParams()
    CP.flags = int(FordFlags.CANFD) if canfd else 0
    return HudExt(CP)

  def send(self, hud, frame, enabled=True, lat=True, state=OFF, direction=NONE, v_ego=HIGHWAY, seen=True, extra=(), hands_free=True):
    params = [_param("send_hands_free_cluster_msg", "1" if hands_free else "0"), _param("BPLaneChangeCluster", "1" if enabled else "0"), *extra]
    CC_SP = NS(params=params, lateralInputs=NS(laneChangeState=state, laneChangeDirection=direction))
    CS = NS(out=NS(vEgo=v_ego), bp=NS(lane_change_disp_seen=seen, lane_change_disp_stock_values=self.stock))
    return hud.update_lane_change_ui(NS(latActive=lat), CC_SP, CS, self.packer, CAN, frame)

  def test_nothing_before_first_camera_frame(self):
    self.assertEqual(self.send(self.make(), 0, seen=False), [])

  def test_can_fords_send_nothing(self):
    self.assertEqual(self.send(self.make(canfd=False), 0), [])

  def test_setting_off_relays_camera_frame(self):
    self.assertEqual(self.send(self.make(), 0, enabled=False, state=PRE, direction=LEFT)[0][1].hex(), MACHE_FRAMES[0])

  def test_setting_missing_relays_camera_frame(self):
    hud = self.make()
    CC_SP = NS(params=[], lateralInputs=NS(laneChangeState=PRE, laneChangeDirection=LEFT))
    CS = NS(out=NS(vEgo=HIGHWAY), bp=NS(lane_change_disp_seen=True, lane_change_disp_stock_values=self.stock))
    self.assertEqual(hud.update_lane_change_ui(NS(latActive=True), CC_SP, CS, self.packer, CAN, 0)[0][1].hex(), MACHE_FRAMES[0])

  def test_hands_free_off_relays_camera_frame(self):
    self.assertEqual(self.send(self.make(), 0, hands_free=False, state=PRE, direction=LEFT)[0][1].hex(), MACHE_FRAMES[0])

  def test_on_by_default_with_hands_free(self):
    hud = self.make()
    CC_SP = NS(params=[_param("send_hands_free_cluster_msg", "1")], lateralInputs=NS(laneChangeState=PRE, laneChangeDirection=LEFT))
    CS = NS(out=NS(vEgo=HIGHWAY), bp=NS(lane_change_disp_seen=True, lane_change_disp_stock_values=self.stock))
    self.assertEqual(hud.update_lane_change_ui(NS(latActive=True), CC_SP, CS, self.packer, CAN, 0)[0][1][3], 5)

  def test_lat_inactive_relays_camera_frame(self):
    self.assertEqual(self.send(self.make(), 0, lat=False, state=PRE, direction=LEFT)[0][1].hex(), MACHE_FRAMES[0])

  def test_lane_change_shown_and_rate(self):
    hud = self.make()
    self.assertEqual(self.send(hud, 0)[0][1][3], 4)
    self.assertEqual(self.send(hud, 1), [])
    self.assertEqual(self.send(hud, 2, state=PRE, direction=LEFT)[0][1][3], 5)
    self.assertEqual(self.send(hud, CarControllerParams.LKAS_UI_STEP, state=PRE, direction=LEFT)[0][1][3], 5)

  def test_published_min_speed(self):
    extra = (_param("BlinkerPauseLaneChange", "1"), _param("BlinkerMinLateralControlSpeed", "43"))
    self.assertEqual(self.send(self.make(), 0, v_ego=40 * MPH_TO_MS, extra=extra)[0][1][3], 0)
    self.assertEqual(self.send(self.make(), 0, v_ego=44 * MPH_TO_MS, extra=extra)[0][1][3], 4)


if __name__ == "__main__":
  unittest.main()
