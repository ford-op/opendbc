"""BluePilot (bp-full): Ford ICBM (Intelligent Cruise Button Management), from BluePilot 7.

While openpilot asks for a set-speed change (CC_SP.intelligentCruiseButtonManagement.sendButton),
press Set+ or Set- on Steering_Data_FD1 on the camera and main buses, the way cancel/resume are sent.
Upstream turns ICBM off with openpilot longitudinal. The panda passes these presses only while controls are
allowed (ford.h), so openpilot's own button frames must not carry one: see drop_held_set_buttons.

Called from CarController.update() in opendbc/car/ford/carcontroller.py.
"""
from opendbc.car import structs
from opendbc.car.can_definitions import CanData
from opendbc.car.ford import fordcan
from opendbc.sunnypilot.car.ford.bluepilot.carstate_ext import BUTTONS

SendButtonState = structs.IntelligentCruiseButtonManagement.SendButtonState

# the Steering_Data_FD1 signal each request presses
BUTTON_SIGNALS = {
  SendButtonState.increase: "CcAslButtnSetIncPress",
  SendButtonState.decrease: "CcAslButtnSetDecPress",
}
# the driver's own cruise buttons on the same message
DRIVER_BUTTON_SIGNALS = {button.can_msg for button in BUTTONS}
ICBM_STEP = 6  # frames between presses (about 17 Hz): BP7's (frame - last press) * DT_CTRL > 0.05
STEERING_DATA_FD1 = 0x083
SET_BUTTONS_BYTE, SET_BUTTONS_MASK = 3, 0x18  # CcAslButtnSetIncPress (bit 27) and CcAslButtnSetDecPress (bit 28)


def drop_held_set_buttons(can_sends: list[CanData]) -> list[CanData]:
  """Clear Set+/Set- in openpilot's own cancel/resume/TJA frames.

  Those frames copy whatever the driver is pressing. The driver's own frame is already on the bus, and the
  panda rejects a frame carrying Set+/Set- while controls aren't allowed, which would block a cancel sent
  while the driver holds one of them.
  """
  out = []
  for msg in can_sends:
    address, dat, bus = msg
    if address == STEERING_DATA_FD1 and len(dat) > SET_BUTTONS_BYTE and dat[SET_BUTTONS_BYTE] & SET_BUTTONS_MASK:
      dat = bytearray(dat)
      dat[SET_BUTTONS_BYTE] &= ~SET_BUTTONS_MASK & 0xFF
      msg = CanData(address, bytes(dat), bus)
    out.append(msg)
  return out


class IcbmExt:
  def __init__(self):
    self.last_button_frame = 0

  def update(self, CC_SP, CS, packer, CAN, frame: int, allowed: bool = True) -> list[CanData]:
    # The request comes from the host a frame or more behind, so it can be stale. It is sent only while the
    # host's own rule for it still holds now: allowed (cruise engaged on both sides, no cancel, resume or
    # override going out) and no cruise button under the driver's finger.
    button = CC_SP.intelligentCruiseButtonManagement.sendButton
    driver_pressing = any(CS.buttons_stock_values.get(signal) for signal in DRIVER_BUTTON_SIGNALS)
    if not allowed or driver_pressing or button == SendButtonState.none or frame - self.last_button_frame < ICBM_STEP:
      return []

    # upstream's builder passes the stock values through: hand it the stock values with the button pressed
    stock = {**CS.buttons_stock_values, BUTTON_SIGNALS[button]: 1}
    self.last_button_frame = frame
    return [fordcan.create_button_msg(packer, CAN.camera, stock),
            fordcan.create_button_msg(packer, CAN.main, stock)]
