"""
BluePilot: Ford fingerprinting extensions (from BluePilot 7; written to be offered upstream).

- FW_VERSIONS_EXT: firmware seen on BluePilot users' cars that upstream doesn't list yet. Merged
  into the platform tables at the end of opendbc/car/ford/fingerprints.py via merge_fw_versions().
- match_vin_to_car(): a VIN fallback for when the firmware matches nothing, called at the end of
  match_fw_to_car_fuzzy() in opendbc/car/ford/values.py.
"""

import json
import os
import re
from pathlib import Path

from opendbc.car.ford.values import CAR
from opendbc.car.structs import CarParams
from opendbc.car.vin import Vin, is_valid_vin

Ecu = CarParams.Ecu

FW_VERSIONS_EXT = {
  CAR.FORD_BRONCO_SPORT_MK1: {
    (Ecu.abs, 0x760, None): [
      b'LX6C-2D053-KF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'LX6C-2D053-KG\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_EDGE_MK2: {
    (Ecu.eps, 0x730, None): [
      b'M2GC-14D003-AA\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.abs, 0x760, None): [
      b'M2GC-2D053-CB\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'M2GC-2D053-EA\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdRadar, 0x764, None): [
      b'JX7T-14D049-AD\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdCamera, 0x706, None): [
      b'KT4T-14F397-AF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_ESCAPE_MK4_5: {
    (Ecu.eps, 0x730, None): [
      b'PZ11-14D003-AB\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PZ11-14D003-FA\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdCamera, 0x706, None): [
      b'PJ6T-14H102-ABE\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PJ6T-14H102-MDC\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PJ6T-14H102-MDF\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PJ6T-14H102-SCD\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PJ6T-14H102-SCG\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_EXPLORER_MK6: {
    (Ecu.eps, 0x730, None): [
      b'R1MC-14D003-AE\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'R1MC-14D003-AF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'R1MC-14D003-AG\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'R1MC-14D003-AH\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_EXPEDITION_MK4: {
    (Ecu.abs, 0x760, None): [
      b'PL14-2D053-AB\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_F_150_MK14: {
    (Ecu.eps, 0x730, None): [
      b'MB3C-14D003-AA\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_F_150_LIGHTNING_MK1: {
    (Ecu.abs, 0x760, None): [
      b'NL38-2D053-AF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'RL38-2D053-BC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'TL38-2D053-AD\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdRadar, 0x764, None): [
      b'ML3T-14D049-AH\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'RB5T-14D049-AB\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.eps, 0x730, None): [
      b'NL38-14D003-AA\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'NL38-14D003-AC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_FOCUS_MK4: {
    (Ecu.eps, 0x730, None): [
      b'JX6C-14D003-AL\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'JX6C-14D003-BB\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.abs, 0x760, None): [
      b'NX61-2D053-MD\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  # From BluePilot 7, which kept only the part numbers of the first Mondeo capture (the capture also held NAK/error
  # responses). Its engine (0x7e0) and debug (0x7d0) entries are left out: upstream's Ford fingerprints hold only
  # ABS, EPS, radar and camera entries.
  CAR.FORD_MONDEO_MK5: {
    (Ecu.fwdCamera, 0x706, None): [
      b'KT4T-14F397-AE\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.abs, 0x760, None): [
      b'KG9C-2D053-DF\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.eps, 0x730, None): [
      b'K2GC-14D003-AJ\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdRadar, 0x764, None): [
      b'JX7T-14D049-AD\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_MUSTANG_MACH_E_MK1: {
    (Ecu.fwdRadar, 0x764, None): [
      b'ML3T-14D049-AH\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'ML3T-14D049-AK\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
  CAR.FORD_RANGER_MK2: {
    (Ecu.eps, 0x730, None): [
      b'JR3C-14D003-AA\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'NL14-14D003-AC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.abs, 0x760, None): [
      b'MB3C-2D053-AE\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'MB3C-2D053-ZJ\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PB3C-2D053-ZB\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PB3C-2D053-ZC\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
      b'PB9C-2D053-ZG\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
    (Ecu.fwdRadar, 0x764, None): [
      b'JX7T-14D049-AD\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00',
    ],
  },
}

# VIN rules live in vin_rules_v1.json (revision = an integer that rises with every edit). The copy next to this file is
# the baseline; the copy used at runtime is VIN_RULES_DIR / vin_rules_v1.json, next to the downloaded models. A newer
# copy there (the daily download) is used as is. A missing, invalid or older one is replaced by the baseline, so a
# newer build always brings its rules along. If that directory can't be written (a PC), the baseline is read in place.
#
# Tables sourced from https://github.com/commaai/openpilot/issues/31052 and NHTSA vPIC. Per platform: wmis = VIN
# positions 1-3, vds = codes matched anywhere in positions 4-7 since Ford's offset varies by model, model_years =
# position 10 (I, O, Q, U, Z are skipped by the standard), and optional pos8_in / pos8_not_in on the powertrain letter
# (F-150 and Lightning share WMI and body codes; L/V = electric). A platform not listed stays out of VIN matching.
VIN_RULES_NAME = 'vin_rules_v1.json'
VIN_RULES_BUNDLED = Path(__file__).with_name(VIN_RULES_NAME)
VIN_RULES_DIR = Path(os.getenv('BP_VIN_RULES_DIR', '/data/media/0/vin_rules'))

_CODE_FORMATS = {'wmis': r'[A-Z0-9]{3}', 'vds': r'[A-Z0-9]{3}', 'model_years': r'[A-Z0-9]', 'pos8_in': r'[A-Z0-9]', 'pos8_not_in': r'[A-Z0-9]'}

Rules = dict[str, dict[str, frozenset[str]]]


def _codes(entries: list[str], groups: dict[str, list[str]], fmt: str) -> frozenset[str]:
  codes = {code for entry in entries for code in (groups[entry[1:]] if entry.startswith('@') else [entry])}
  if not all(re.fullmatch(fmt, code) for code in codes):
    raise ValueError(f'malformed code in {sorted(codes)}')
  return frozenset(codes)


def parse_vin_rules(data: dict) -> tuple[int, Rules]:
  """Validate a rules file; raises on any malformed content. Platforms this build doesn't know are skipped, so a newer file stays usable."""
  if data['schema'] != 1 or not isinstance(data['revision'], int):
    raise ValueError(f"unsupported schema {data['schema']} or revision")
  groups = {**data.get('vds_groups', {}), **data.get('pos8_groups', {})}
  known = {str(car) for car in CAR}
  rules = {platform: {key: _codes(entries, groups, _CODE_FORMATS[key]) for key, entries in rule.items()}
           for platform, rule in data['platforms'].items() if platform in known}
  if not all({'wmis', 'vds', 'model_years'} <= rule.keys() for rule in rules.values()):
    raise ValueError('a platform is missing wmis, vds or model_years')
  return data['revision'], rules


def _read(path: Path) -> tuple[int, Rules] | None:
  try:
    return parse_vin_rules(json.loads(path.read_text()))
  except (OSError, ValueError, KeyError, TypeError, AttributeError):
    return None


def load_vin_rules(directory: Path = VIN_RULES_DIR) -> Rules:
  baseline = _read(VIN_RULES_BUNDLED)
  runtime = directory / VIN_RULES_NAME
  current = _read(runtime)
  if baseline is not None and (current is None or current[0] < baseline[0]):
    try:
      directory.mkdir(exist_ok=True)  # never the parents: /data/media/0 exists on a device only
      tmp = runtime.with_name(f'{VIN_RULES_NAME}.{os.getpid()}.tmp')
      tmp.write_bytes(VIN_RULES_BUNDLED.read_bytes())
      os.replace(tmp, runtime)
      current = baseline
    except OSError:
      current = baseline
  return (current or baseline or (0, {}))[1]


VIN_PLATFORMS = load_vin_rules()


def _matches(rule: dict, wmi: str, vds: str, pos8: str, model_year: str) -> bool:
  if wmi not in rule['wmis'] or model_year not in rule['model_years'] or not any(code in vds for code in rule['vds']):
    return False
  return pos8 in rule.get('pos8_in', {pos8}) and pos8 not in rule.get('pos8_not_in', ())


def match_vin_to_car(vin: str) -> set[str]:
  """Decode a North American Ford VIN to a platform; empty for non-NA or unknown VINs."""
  if not is_valid_vin(vin):
    return set()

  wmi = Vin(vin).wmi
  vds, pos8, model_year = vin[3:7], vin[7], vin[9]  # positions 4-7: line, series, body; 8: powertrain; 10: year
  return {platform for platform, rule in VIN_PLATFORMS.items() if _matches(rule, wmi, vds, pos8, model_year)}