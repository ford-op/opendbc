"""BluePilot (bp-full): Per-PCM Ecu.engine F188 and Ford platform propulsion ceilings.

Provides accurate upper PID acceleration limits matching each Ford PCM's speed and near-set-speed
propulsion ceilings so openpilot's longitudinal PID does not wind up against PCM authority limits.
Above set speed the returned ceiling is always clamped >= 0.0 m/s^2 so above-set coasting never
turns into braking.
"""
# ---- plain-English guide ----
# This module runs inside CarInterface.get_pid_accel_limits() (opendbc/car/ford/interface.py) at 100 Hz to tell
# openpilot's longitudinal PID controller the highest positive acceleration (m/s^2) the Ford PCM will actually deliver
# at the current vehicle speed and distance below set speed. Matching the PCM's real ceiling prevents PID integrator
# windup (especially near set speed or at highway speed) without ever clamping the upper limit below 0.0 m/s^2.
# Lookup order: exact Ecu.engine (0x7E0) F188 strategy table -> platform table -> Explorer/F-150 2D fallback table ->
# generic taper for remaining opt-in platforms -> None (upstream default).
# ---------------------------------
import numpy as np

from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.ford.values import CAR, CarControllerParams, Ecu
from opendbc.sunnypilot.car.ford.bluepilot.interfaces_ext import FORD_FIRMWARE_LONG_CARS

# F-150 2021-23 PCM propulsion ceiling (m/s^2) indexed by set speed (km/h) and km/h below set speed
F150_PCM_ACCEL_LIMIT_SET_SPEEDS = [48.3, 80.5, 112.7, 143.2]
F150_PCM_ACCEL_LIMIT_BELOW_SET = [-20., -15., -10., -5., -2., -1., 0., 0.5, 1., 2., 3., 5., 8., 12., 19., 30., 40.]
F150_PCM_ACCEL_LIMIT = [
  [-3.00, -2.94, -1.93, -0.91, -0.31, -0.11, 0.03, 0.10, 0.16, 0.28, 0.38, 0.60, 0.98, 1.38, 2.25, 2.25, 2.25],
  [-3.00, -2.91, -1.89, -0.88, -0.27, -0.07, 0.06, 0.13, 0.19, 0.28, 0.35, 0.54, 0.97, 1.07, 1.27, 1.35, 1.80],
  [-3.00, -2.87, -1.85, -0.84, -0.23, -0.04, 0.09, 0.15, 0.21, 0.31, 0.40, 0.60, 0.91, 0.95, 1.04, 1.13, 1.20],
  [-3.00, -3.00, -2.14, -1.13, -0.52, -0.32, -0.12, -0.03, 0.02, 0.16, 0.26, 0.34, 0.58, 0.70, 0.78, 0.89, 0.96],
]
F150_PCM_ACCEL_LIMIT_SPEEDS = [32., 40., 48., 64., 80., 97., 113., 129., 145., 162.]  # km/h speed breakpoints
F150_PCM_ACCEL_LIMIT_BY_SPEED = [2.25, 1.80, 1.36, 1.25, 1.15, 1.00, 0.90, 0.75, 0.65, 0.45]  # m/s^2 ceiling by speed

# Explorer 2020-23 PCM propulsion ceiling (m/s^2) indexed by set speed (km/h) and km/h below set speed
EXPLORER_PCM_ACCEL_LIMIT_SET_SPEEDS = [48.3, 80.5, 112.7, 144.8]
EXPLORER_PCM_ACCEL_LIMIT_BELOW_SET = [-20., -10., -5., -2., -1., 0., 0.5, 1., 2., 3., 5., 8., 12., 19., 40.]
EXPLORER_PCM_ACCEL_LIMIT = [
  [-1.23, -1.20, -1.00, -0.37, -0.17, 0.00, 0.07, 0.13, 0.25, 0.36, 0.60, 0.96, 1.44, 2.25, 2.25],
  [-1.37, -1.32, -1.01, -0.38, -0.18, 0.00, 0.06, 0.13, 0.25, 0.36, 0.60, 0.96, 1.29, 1.35, 1.82],
  [-1.71, -1.57, -1.01, -0.38, -0.18, 0.00, 0.06, 0.13, 0.25, 0.36, 0.59, 0.95, 1.02, 1.08, 1.26],
  [-1.90, -1.90, -0.99, -0.36, -0.16, 0.00, 0.08, 0.14, 0.26, 0.36, 0.60, 0.77, 0.79, 0.84, 0.99],
]
EXPLORER_PCM_ACCEL_LIMIT_SPEEDS = [32., 40., 48., 64., 80., 97., 113., 129., 145.]  # km/h speed breakpoints
EXPLORER_PCM_ACCEL_LIMIT_BY_SPEED = [2.25, 1.85, 1.44, 1.33, 1.20, 1.05, 0.92, 0.82, 0.71]  # m/s^2 ceiling by speed

# Shared per-PCM F188 speed-alone ceilings (km/h -> m/s^2) and common near-set taper (km/h below set -> m/s^2)
PCM_F188_SPEEDS = [32., 48., 64., 80., 97., 113., 129., 145., 162.]
PCM_NEAR_SET_BELOW = [0., 0.5, 1., 2., 3., 5., 8.]
PCM_NEAR_SET_ACCEL = [0.03, 0.10, 0.16, 0.28, 0.38, 0.60, 0.98]

# Per-engine / per-strategy propulsion ceiling curves (km/h -> m/s^2)
_PCM_CEIL_F150_POWERBOOST = (PCM_F188_SPEEDS, [2.25, 1.60, 1.50, 1.30, 1.22, 1.14, 1.06, 0.98, 0.90])
_PCM_CEIL_EV = (PCM_F188_SPEEDS, [2.25, 1.80, 1.50, 1.30, 1.22, 1.14, 1.06, 0.98, 0.90])
_PCM_CEIL_F150_ENBM = (PCM_F188_SPEEDS, [2.25, 1.80, 1.50, 1.30, 1.13, 1.01, 0.95, 0.78, 0.69])
_PCM_CEIL_F150_ENAV = (PCM_F188_SPEEDS, [2.25, 1.35, 1.10, 0.98, 0.86, 0.74, 0.62, 0.52, 0.44])
_PCM_CEIL_EXPLORER_24 = (EXPLORER_PCM_ACCEL_LIMIT_SPEEDS, [2.25, 1.93, 1.60, 1.39, 1.18, 1.01, 0.90, 0.81, 0.71])
_PCM_CEIL_ESCAPE_2022 = (EXPLORER_PCM_ACCEL_LIMIT_SPEEDS, [2.25, 1.93, 1.60, 1.48, 1.30, 1.10, 0.90, 0.80, 0.70])
_PCM_CEIL_ESCAPE_2023 = (PCM_F188_SPEEDS, [2.25, 1.60, 1.50, 1.30, 1.09, 1.12, 1.06, 0.98, 0.90])
_PCM_CEIL_ESCAPE_2023_LOW = (PCM_F188_SPEEDS, [2.25, 1.50, 1.02, 0.94, 0.80, 0.66, 0.55, 0.45, 0.45])
_PCM_CEIL_BRONCO_136 = (PCM_F188_SPEEDS, [1.36, 1.16, 1.05, 0.95, 0.93, 0.80, 0.79, 0.69, 0.60])
_PCM_CEIL_BRONCO_160_ABE = (PCM_F188_SPEEDS, [1.60, 1.36, 1.25, 1.15, 1.00, 0.90, 0.75, 0.65, 0.45])
_PCM_CEIL_BRONCO_160_TB3A = (PCM_F188_SPEEDS, [1.60, 1.60, 1.15, 1.01, 1.08, 1.02, 0.89, 0.64, 0.45])
_PCM_CEIL_TRANSIT_160 = (PCM_F188_SPEEDS, [1.60, 1.60, 1.50, 1.30, 1.22, 1.14, 1.06, 0.98, 0.90])

PCM_F188_ACCEL_LIMITS: dict[str, tuple[list[float], list[float]]] = {
  # F-150 PowerBoost (2021-26)
  "ML3A-14C204-VGM": _PCM_CEIL_F150_POWERBOOST,
  "ML3A-14C204-VHM": _PCM_CEIL_F150_POWERBOOST,
  "NL3A-14C204-CZN": _PCM_CEIL_F150_POWERBOOST,
  "RL3A-14C204-CCM": _PCM_CEIL_F150_POWERBOOST,
  "SL3A-14C204-AGH": _PCM_CEIL_F150_POWERBOOST,
  "SL3A-14C204-AGK": _PCM_CEIL_F150_POWERBOOST,
  "TL3A-14C204-AAG": _PCM_CEIL_F150_POWERBOOST,
  "TL3A-14C204-ACG": _PCM_CEIL_F150_POWERBOOST,
  # F-150 3.5L EcoBoost
  "RL3A-14C204-ANP": _PCM_CEIL_F150_ENBM,
  "RL3A-14C204-BHP": _PCM_CEIL_F150_ENBM,
  "SL3A-14C204-NG": _PCM_CEIL_F150_ENBM,
  "TL3A-14C204-ND": _PCM_CEIL_F150_ENBM,
  "TL3A-14C204-XF": _PCM_CEIL_F150_ENBM,
  # F-150 5.0L
  "PL3A-14C204-BRF": _PCM_CEIL_F150_ENAV,
  "RL3A-14C204-AUP": _PCM_CEIL_F150_ENAV,
  "SL3A-14C204-ZF": _PCM_CEIL_F150_ENAV,
  "TL3A-14C204-AGB": _PCM_CEIL_F150_ENAV,
  # 2024 Explorer
  "RB5A-14C204-AJA": _PCM_CEIL_EXPLORER_24,
  "RB5A-14C204-ALA": _PCM_CEIL_EXPLORER_24,
  # 2022 Escape
  "NX6A-14C204-CEA": _PCM_CEIL_ESCAPE_2022,
  # 2023+ Escape / Corsair
  "PZ1A-14C204-SR": _PCM_CEIL_ESCAPE_2023,
  "RZ1A-14C204-TE": _PCM_CEIL_ESCAPE_2023,
  "SZ1A-14C204-JA": _PCM_CEIL_ESCAPE_2023,
  "TZ1A-14C204-CB": _PCM_CEIL_ESCAPE_2023,
  "SZ1A-14C204-FD": _PCM_CEIL_ESCAPE_2023_LOW,
  # Bronco 6G
  "NB3A-14C204-LH": _PCM_CEIL_BRONCO_136,
  "RB3A-14C204-AFD": _PCM_CEIL_BRONCO_136,
  "RB3A-14C204-ABE": _PCM_CEIL_BRONCO_160_ABE,
  "TB3A-14C204-ASF": _PCM_CEIL_BRONCO_160_TB3A,
  "TB3A-14C204-PC": _PCM_CEIL_BRONCO_160_TB3A,
  # Transit
  "RK4A-14C204-HC": _PCM_CEIL_TRANSIT_160,
}

# Platform fallback ceilings when an exact Ecu.engine F188 strategy is not listed above
PCM_PLATFORM_ACCEL_LIMITS: dict[str, tuple[list[float], list[float]]] = {
  "FORD_F_150_LIGHTNING_MK1": _PCM_CEIL_EV,
  "FORD_MUSTANG_MACH_E_MK1": _PCM_CEIL_EV,
  "FORD_ESCAPE_MK4": _PCM_CEIL_ESCAPE_2022,
  "FORD_ESCAPE_MK4_5": _PCM_CEIL_ESCAPE_2023,
}


def get_pcm_f188(car_fw) -> str | None:
  # ---- plain-English guide ----
  # Extracts the trimmed ASCII software strategy string from Ecu.engine (UDS DID 0xF188 on 0x7E0), or None if absent.
  # ---------------------------------
  """Return the cleaned Ecu.engine (0x7E0) F188 software strategy string from car_fw, or None."""
  if not car_fw:  # no ECU fingerprint list available
    return None
  for fw in car_fw:
    if fw.ecu == Ecu.engine:  # PCM entry: strip trailing NUL padding and whitespace
      raw = fw.fwVersion
      text = raw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip() if isinstance(raw, bytes) else str(raw).strip()
      if text:
        return text
  return None


def get_pcm_accel_limit(v_ego: float, set_speed: float, car: str = CAR.FORD_F_150_MK14,
                        car_fw=None, accel_max: float = CarControllerParams.ACCEL_MAX) -> float:
  # ---- plain-English guide ----
  # Computes the upper positive acceleration limit (m/s^2) the PCM will grant at (v_ego, set_speed) in m/s.
  # Combines the speed-dependent ceiling with the near-set-speed taper, then clamps to [0.0, accel_max] so being
  # above set speed asks for coast (0.0 m/s^2) rather than braking and commands never exceed safety ACCEL_MAX.
  # ---------------------------------
  """Upper propulsion limit (m/s^2) the PCM passes on at (v_ego, set_speed), clamped to [0.0, accel_max]."""
  v_kph, set_kph = v_ego * CV.MS_TO_KPH, set_speed * CV.MS_TO_KPH  # convert speeds to km/h for table lookup
  below_kph = set_kph - v_kph  # km/h below cruise set speed (negative when rolling above set speed)
  f188 = get_pcm_f188(car_fw)
  profile = PCM_F188_ACCEL_LIMITS.get(f188) if f188 is not None else None
  if profile is None:  # fall back to platform table if the exact F188 strategy is not listed
    profile = PCM_PLATFORM_ACCEL_LIMITS.get(str(car))

  if profile is not None:  # 1D speed curve + common near-set taper
    speeds, by_speed = profile
    limit = float(np.interp(v_kph, speeds, by_speed))
    if below_kph < 0.0:  # above set speed: cap propulsion at 0.0 m/s^2 (coast, no braking)
      limit = 0.0
    elif below_kph <= PCM_NEAR_SET_BELOW[-1]:  # within 8 km/h of set speed: taper smoothly toward zero
      limit = min(limit, float(np.interp(below_kph, PCM_NEAR_SET_BELOW, PCM_NEAR_SET_ACCEL)))
  elif car == CAR.FORD_EXPLORER_MK6:  # Explorer 2020-23 2D table (set speed x km/h below set)
    limit = float(np.interp(v_kph, EXPLORER_PCM_ACCEL_LIMIT_SPEEDS, EXPLORER_PCM_ACCEL_LIMIT_BY_SPEED))
    if below_kph <= EXPLORER_PCM_ACCEL_LIMIT_BELOW_SET[-1]:
      limits = [np.interp(below_kph, EXPLORER_PCM_ACCEL_LIMIT_BELOW_SET, row) for row in EXPLORER_PCM_ACCEL_LIMIT]
      limit = min(limit, float(np.interp(set_kph, EXPLORER_PCM_ACCEL_LIMIT_SET_SPEEDS, limits)))
  else:  # F-150 2021-23 2D table (set speed x km/h below set)
    limit = float(np.interp(v_kph, F150_PCM_ACCEL_LIMIT_SPEEDS, F150_PCM_ACCEL_LIMIT_BY_SPEED))
    if below_kph <= F150_PCM_ACCEL_LIMIT_BELOW_SET[-1]:
      limits = [np.interp(below_kph, F150_PCM_ACCEL_LIMIT_BELOW_SET, row) for row in F150_PCM_ACCEL_LIMIT]
      limit = min(limit, float(np.interp(set_kph, F150_PCM_ACCEL_LIMIT_SET_SPEEDS, limits)))
  return float(np.clip(limit, 0.0, accel_max))  # clamp to [0.0, ACCEL_MAX] m/s^2


def get_ford_pid_accel_limits(CP, current_speed: float, cruise_speed: float) -> tuple[float, float] | None:
  # ---- plain-English guide ----
  # Hook called by CarInterface.get_pid_accel_limits(). Returns (ACCEL_MIN, upper_limit) in m/s^2 for platforms with
  # a known PCM table or opt-in longitudinal profile, or None so upstream's default taper runs for all other Fords.
  # ---------------------------------
  """PID accel limits for Ford PCM F188 / platform ceilings; None when upstream's fallback should run."""
  f188 = get_pcm_f188(CP.carFw)
  has_pcm_table = (f188 in PCM_F188_ACCEL_LIMITS or
                   CP.carFingerprint in (CAR.FORD_F_150_MK14, CAR.FORD_EXPLORER_MK6) or
                   str(CP.carFingerprint) in PCM_PLATFORM_ACCEL_LIMITS)
  if has_pcm_table:  # use the matched PCM propulsion ceiling table
    return CarControllerParams.ACCEL_MIN, get_pcm_accel_limit(current_speed, cruise_speed,
                                                              car=CP.carFingerprint, car_fw=CP.carFw)
  if CP.carFingerprint in FORD_FIRMWARE_LONG_CARS:  # fallback near-set taper for remaining supported platforms
    accel_max_vals = [CarControllerParams.ACCEL_MAX, 0.2]
    accel_max_bp = [cruise_speed - 2., cruise_speed - .4]
    return CarControllerParams.ACCEL_MIN, float(np.interp(current_speed, accel_max_bp, accel_max_vals))
  return None  # all other Fords: let upstream CarInterface.get_pid_accel_limits() handle it
