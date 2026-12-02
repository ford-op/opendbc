"""BluePilot (bp-full): settings the host publishes in CarControlSP.params."""


def _published(CC_SP, key: str) -> str | None:
  for p in CC_SP.params:
    if p.key == key:
      v = p.value.decode() if isinstance(p.value, (bytes, bytearray)) else str(p.value)
      return v.strip()
  return None


def published_bool(CC_SP, key: str, defaults: dict) -> bool:
  """The published value of a bool setting, or its default (BP7's) from defaults when the host doesn't publish it."""
  v = _published(CC_SP, key)
  return bool(defaults[key]) if v is None else v.lower() in ("1", "true")


def published_float(CC_SP, key: str, defaults: dict) -> float:
  """The published value of a numeric setting, or its default."""
  try:
    return float(_published(CC_SP, key) or defaults[key])
  except ValueError:
    return float(defaults[key])
