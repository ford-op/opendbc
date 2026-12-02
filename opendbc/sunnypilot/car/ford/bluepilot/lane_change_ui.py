"""BluePilot (bp-full): openpilot's lane change on the cluster's BlueCruise lane-change display (CAN FD, 0x4D6).

Decoded from a stock BlueCruise F-150: LaneChgStat_D_Dsply is 4 ready, 5/6 left/right pending, 7/8 left/right
changing, then 0 for ~50 ms before ready. While openpilot steers the camera sends 0 (nothing shown).
"""
MPH_TO_MS = 0.44704
MIN_SPEED = 20 * MPH_TO_MS      # openpilot's LANE_CHANGE_SPEED_MIN
MIN_SPEED_HYST = 1 * MPH_TO_MS

# cereal log.LaneChangeState / log.LaneChangeDirection
PRE_LANE_CHANGE = 1
CHANGING_STATES = (2, 3)        # laneChangeStarting, laneChangeFinishing
LEFT, RIGHT = 1, 2

OFF = 0
READY = 4
PENDING = {LEFT: 5, RIGHT: 6}
CHANGING = {LEFT: 7, RIGHT: 8}
CLEAR_FRAMES = 5                # 100 Hz frames of 0 after a change, as stock


def display_state(lc_state: int, lc_dir: int, available: bool) -> int:
  if lc_state == PRE_LANE_CHANGE and lc_dir in PENDING:
    return PENDING[lc_dir]
  if lc_state in CHANGING_STATES and lc_dir in CHANGING:
    return CHANGING[lc_dir]
  return READY if available else OFF


def lane_change_min_speed(pause_enabled: bool, pause_min_speed: float, is_metric: bool) -> float:
  """m/s below which openpilot won't change lanes; BlinkerPauseLaneChange raises it (mph, km/h if metric)."""
  if not pause_enabled:
    return MIN_SPEED
  return max(MIN_SPEED, pause_min_speed * (1000 / 3600 if is_metric else MPH_TO_MS))


class LaneChangeDisplay:
  """Call update() only while openpilot steers, reset() otherwise."""

  def __init__(self):
    self.reset()

  def reset(self):
    self.available = False
    self.last_state = OFF
    self.clear_frames = 0

  def update(self, lc_state: int, lc_dir: int, v_ego: float, min_speed: float = MIN_SPEED) -> int:
    min_speed = max(min_speed, MIN_SPEED)
    self.available = v_ego >= (min_speed - MIN_SPEED_HYST if self.available else min_speed)
    state = display_state(lc_state, lc_dir, self.available)

    if self.last_state in CHANGING.values() and state not in CHANGING.values() and state not in PENDING.values():
      self.clear_frames = CLEAR_FRAMES
    self.last_state = state
    if self.clear_frames > 0:
      self.clear_frames -= 1
      state = OFF
    return state
