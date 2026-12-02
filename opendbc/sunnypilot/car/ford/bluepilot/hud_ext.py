"""BluePilot (bp-full): Ford cluster display, from BluePilot 7.

Replaces upstream's UI block in opendbc/car/ford/carcontroller.py on every Ford: IPMA_Data at 1 Hz or on a
change, ACCDATA_3 at 5 Hz or on a change, with BP7's builders (bluepilot/fordcan_ext.py) and BP7's
distance-bar window. CAN FD: relays the camera's lane-change display (0x4D6), with openpilot's lane change when
send_hands_free_cluster_msg and BPLaneChangeCluster are on. Settings come from CarControlSP.params.
"""
from opendbc.car.ford.values import CarControllerParams, FordFlags
from opendbc.sunnypilot.car.ford.bluepilot import fordcan_ext
from opendbc.sunnypilot.car.ford.bluepilot.lane_change_ui import LaneChangeDisplay, lane_change_min_speed
from opendbc.sunnypilot.car.ford.bluepilot.published import published_bool, published_float

# setting: BP7's default when the host doesn't publish it
HUD_PARAMS = {
  "send_hands_free_cluster_msg": False,
  "BPLaneChangeCluster": True,  # used only with send_hands_free_cluster_msg
  # when lane changes are possible (sunnypilot settings)
  "BlinkerPauseLaneChange": False,
  "BlinkerMinLateralControlSpeed": 20,
  "IsMetric": False,
}
BARS_WINDOW = 400  # frames the distance bars stay shown after a change (BP7: <= 400, so 401 frames)


class HudExt:
  def __init__(self, CP):
    self.CP = CP
    self.main_on_last = False
    self.lkas_enabled_last = False
    self.steer_alert_last = False
    self.lead_distance_bars_last = None
    self.send_bars_last = False
    self.send_bars_ts_last = 0
    self.lane_change_disp = LaneChangeDisplay()
    self.lane_change_disp_last = None

  def update(self, CC, CC_SP, CS, main_on: bool, steer_alert: bool, fcw_alert: bool, packer, CAN, frame: int) -> list:
    hud_control = CC.hudControl
    can_sends = []

    send_ui = (self.main_on_last != main_on) or (self.lkas_enabled_last != CC.latActive) or (self.steer_alert_last != steer_alert)
    if (frame % CarControllerParams.LKAS_UI_STEP) == 0 or send_ui:
      can_sends.append(fordcan_ext.create_lkas_ui_msg(packer, CAN, steer_alert, hud_control, CS.lkas_status_stock_values))

    send_bars = False
    if hud_control.leadDistanceBars != self.lead_distance_bars_last:
      send_ui = send_bars = True
    # BP7's window, quirks included (#16 follow-ups): ACCDATA_3 every frame while it lasts, a change inside it or on
    # the frame right after it doesn't start a new one, and none for a change at frame 0
    if not self.send_bars_last and send_bars:
      self.send_bars_ts_last = frame
    if self.send_bars_ts_last > 0 and (frame - self.send_bars_ts_last) <= BARS_WINDOW:
      send_ui = send_bars = True

    if (frame % CarControllerParams.ACC_UI_STEP) == 0 or send_ui:
      # the BlueCruise display is CAN FD only
      hands_free = bool(self.CP.flags & FordFlags.CANFD) and published_bool(CC_SP, "send_hands_free_cluster_msg", HUD_PARAMS)
      can_sends.append(fordcan_ext.create_acc_ui_msg(packer, CAN, self.CP, main_on, CC.latActive, fcw_alert,
                                                     CS.out.cruiseState.standstill, hud_control,
                                                     CS.acc_tja_status_stock_values, hands_free, send_bars))

    self.main_on_last = main_on
    self.lkas_enabled_last = CC.latActive
    self.steer_alert_last = steer_alert
    self.lead_distance_bars_last = hud_control.leadDistanceBars
    self.send_bars_last = send_bars

    can_sends.extend(self.update_lane_change_ui(CC, CC_SP, CS, packer, CAN, frame))
    return can_sends

  def update_lane_change_ui(self, CC, CC_SP, CS, packer, CAN, frame: int) -> list:
    # The panda blocks the camera's 0x4D6 on CAN FD, so relay it: unchanged, or with our lane change while we steer
    if not (self.CP.flags & FordFlags.CANFD) or not CS.bp.lane_change_disp_seen:
      return []

    state = None
    if CC.latActive and published_bool(CC_SP, "send_hands_free_cluster_msg", HUD_PARAMS) and \
        published_bool(CC_SP, "BPLaneChangeCluster", HUD_PARAMS):
      min_speed = lane_change_min_speed(published_bool(CC_SP, "BlinkerPauseLaneChange", HUD_PARAMS),
                                        published_float(CC_SP, "BlinkerMinLateralControlSpeed", HUD_PARAMS),
                                        published_bool(CC_SP, "IsMetric", HUD_PARAMS))
      li = CC_SP.lateralInputs
      state = self.lane_change_disp.update(li.laneChangeState, li.laneChangeDirection, CS.out.vEgo, min_speed)
    else:
      self.lane_change_disp.reset()

    values = fordcan_ext.lane_change_disp_values(CS.bp.lane_change_disp_stock_values, state)
    # 1 Hz and on change, as the camera sends it
    if (frame % CarControllerParams.LKAS_UI_STEP) == 0 or values != self.lane_change_disp_last:
      self.lane_change_disp_last = values
      return [fordcan_ext.create_lane_change_ui_msg(packer, CAN, values)]
    return []
