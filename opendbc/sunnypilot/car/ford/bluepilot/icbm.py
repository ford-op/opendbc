"""BluePilot (bp-full): Ford ICBM (Intelligent Cruise Button Management), from BluePilot 7.

While openpilot asks for a set-speed change (CC_SP.intelligentCruiseButtonManagement.sendButton),
press Set+ or Set- on Steering_Data_FD1 on the camera and main buses, the way cancel/resume are sent.
Stock ACC only: upstream turns ICBM off with openpilot longitudinal. The panda allows these presses
on both buses (ford.h checks only cancel and resume).

Called from CarController.update() in opendbc/car/ford/carcontroller.py.
"""
from opendbc.car import structs
from opendbc.car.can_definitions import CanData
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.ford import fordcan
from opendbc.car.ford.values import CAR

SendButtonState = structs.IntelligentCruiseButtonManagement.SendButtonState

# the Steering_Data_FD1 signal each request presses
BUTTON_SIGNALS = {
  SendButtonState.increase: "CcAslButtnSetIncPress",
  SendButtonState.decrease: "CcAslButtnSetDecPress",
}
ICBM_STEP = 6  # frames between presses (about 17 Hz): BP7's (frame - last press) * DT_CTRL > 0.05


class IcbmExt:
  def __init__(self):
    self.last_button_frame = 0

  def update(self, CC_SP, CS, packer, CAN, frame: int) -> list[CanData]:
    button = CC_SP.intelligentCruiseButtonManagement.sendButton
    if button == SendButtonState.none or frame - self.last_button_frame < ICBM_STEP:
      return []

    # upstream's builder passes the stock values through: hand it the stock values with the button pressed
    stock = {**CS.buttons_stock_values, BUTTON_SIGNALS[button]: 1}
    self.last_button_frame = frame
    return [fordcan.create_button_msg(packer, CAN.camera, stock),
            fordcan.create_button_msg(packer, CAN.main, stock)]


class SetSpeedStepExt:
  """With openpilot longitudinal on the F-150 2021-23: while the PCM's own set speed (Veh_V_DsplyCcSet, whole mph or km/h)
  is not openpilot's cruise speed, press Set+ or Set- once every 0.23 s. The PCM holds its acceleration down within
  about 12 km/h of its own set speed and coasts the truck back to it from above (ML3A-14C204-NSP, executed), so it has to
  be where openpilot's is. One frame per press: the PCM counts a press for any 10 ms or more of the switch (1 mph a
  press), and a press lasts until the steering wheel's own next frame. openpilot owns its cruise speed here
  (interfaces_ext.py: pcmCruiseSpeed off), and the driver's own presses move both."""
  # frames between presses: 0.23 s. The PCM rebuilds its switch word from the latest Steering_Data_FD1 alone, so a
  # press is lost when the steering wheel's own frame (every 100 ms) follows ours within the PCM's receive period
  # (FUN_8012c392, read, not run). A period that is a multiple of 100 ms keeps every press at one alignment to the
  # wheel's frames, and at the wrong one loses them all; 23 frames moves 30 ms a press and visits all ten
  STEP = 23
  MIN_SET_SPEED = {False: 15, True: 25}  # the PCM's lowest set speed: 15 mph (executed); km/h: 15 mph rounded up (not run)
  # The driver's own cruise buttons (every press signal of Steering_Data_FD1 the PCM receives): while one is down the
  # PCM rebuilds its switch word from each frame alone, so a frame of ours between the wheel's frames is a release and
  # a new press of the driver's button (a held Set+ then climbs 5 mph a frame). Nothing is pressed while one is down,
  # nor for DRIVER_HOLD_OFF frames after the last frame that had one down (sunnypilot ICBM's 0.4 s)
  DRIVER_BUTTONS = ("AslButtnOnOffCnclPress", "AslButtnOnOffPress", "CcAslButtnCnclPress", "CcAslButtnCnclResPress",
                    "CcAslButtnIndxDecPress", "CcAslButtnIndxIncPress", "CcAslButtnOnPress", "CcAslButtnResIncPress",
                    "CcAslButtnSetDecPress", "CcAslButtnSetIncPress", "CcAsllButtnResPress", "CcButtnOffPress",
                    "CcButtnOnOffCnclPress", "CcButtnOnOffPress", "CcButtnOnPress")
  DRIVER_HOLD_OFF = 40  # frames: 0.4 s

  def __init__(self, CP):
    self.enabled = bool(CP.openpilotLongitudinalControl) and CP.carFingerprint == CAR.FORD_F_150_MK14
    self.driver_frame = -self.DRIVER_HOLD_OFF - 1  # the last frame a driver's cruise button was down

  def update(self, CC, CS, packer, CAN, frame: int) -> list[CanData]:
    if not self.enabled:
      return []
    if any(CS.buttons_stock_values[sig] for sig in self.DRIVER_BUTTONS):
      self.driver_frame = frame
    if frame - self.driver_frame <= self.DRIVER_HOLD_OFF or frame % self.STEP != 0:
      return []
    if not (CC.enabled and CS.out.cruiseState.enabled) or CC.cruiseControl.cancel or CC.cruiseControl.resume:
      return []
    unit = CV.KPH_TO_MS if CS.cruise_speed_metric else CV.MPH_TO_MS
    if not 0 < CC.hudControl.setSpeed < 250 * CV.KPH_TO_MS:
      return []  # openpilot's cruise speed not set
    target = max(round(CC.hudControl.setSpeed / unit), self.MIN_SET_SPEED[CS.cruise_speed_metric])
    current = round(CS.out.cruiseState.speed / unit)
    if current == 0 or target == current:
      return []
    stock = {**CS.buttons_stock_values, ("CcAslButtnSetIncPress" if target > current else "CcAslButtnSetDecPress"): 1}
    return [fordcan.create_button_msg(packer, CAN.camera, stock),
            fordcan.create_button_msg(packer, CAN.main, stock)]
