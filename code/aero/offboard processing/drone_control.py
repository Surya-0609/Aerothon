"""
drone_control.py  --  load and check drone_config.json (shared by every script that flies)

    python drone_control.py                     # check drone_config.json, print every value
    python drone_control.py --config other.json

From another script:
    from drone_control import DroneConfig, load_section
    cfg = DroneConfig.load()                                        # "drone" section
    p = load_section("takeoff_hover_land", {"alt": 2.0, "hover": 10.0})   # a script's own section
"""
import os
import sys
import json
import argparse
from dataclasses import dataclass, fields, asdict

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DRONE_CONFIG = os.path.join(HERE, "drone_config.json")


def read_config(path=DEFAULT_DRONE_CONFIG):
    """The whole JSON file as a dict. Missing file -> ValueError (callers catch ValueError)."""
    if not os.path.exists(path):
        raise ValueError(f"config file not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("top level must be a JSON object")
    return data


def _merge(name, defaults, given):
    """defaults updated with given; unknown keys and wrong types are errors, so typos never pass silently."""
    if not isinstance(given, dict):
        raise ValueError(f'"{name}" must be a JSON object')
    out = dict(defaults)
    for k, v in given.items():
        if k.startswith("_"):                    # "_comment" style keys are allowed
            continue
        if k not in defaults:
            raise ValueError(f'unknown key "{name}.{k}" (allowed: {", ".join(defaults)})')
        want = type(defaults[k])
        if want is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
        if not isinstance(v, want) or (want is int and isinstance(v, bool)):
            raise ValueError(f'"{name}.{k}" must be {want.__name__}, got {v!r}')
        out[k] = v
    return out


def load_section(name, defaults, path=DEFAULT_DRONE_CONFIG):
    """A script's own section merged over its defaults (a missing section -> the defaults)."""
    return _merge(name, defaults, read_config(path).get(name, {}))


@dataclass
class DroneConfig:
    """The "drone" section. Defaults are used for keys the file leaves out."""
    conn: str = "udpout:192.168.144.12:19856"
    heartbeat_wait_s: float = 20.0
    gcs_heartbeat_hz: float = 1.0

    global_position_hz: float = 5.0
    gps_raw_hz: float = 2.0
    local_position_hz: float = 10.0

    hb_timeout: float = 2.5
    pos_timeout: float = 1.0

    gps_min_fix: int = 3
    gps_min_sats: int = 10
    gps_timeout_s: float = 60.0

    mode_change_timeout_s: float = 5.0
    arm_timeout_s: float = 10.0
    takeoff_timeout_s: float = 30.0
    takeoff_reached_frac: float = 0.95
    land_timeout_s: float = 90.0

    dry_run_print_period: float = 1.0

    @classmethod
    def load(cls, path=DEFAULT_DRONE_CONFIG):
        defaults = {f.name: f.default for f in fields(cls)}
        cfg = cls(**_merge("drone", defaults, read_config(path).get("drone", {})))
        errs = cfg.check()
        if errs:
            raise ValueError("; ".join(errs))
        return cfg

    def check(self):
        errs = []
        for f in fields(self):
            v = getattr(self, f.name)
            if f.type in (float, int) and v <= 0:
                errs.append(f"drone.{f.name} must be > 0 (got {v})")
        if not 0 < self.takeoff_reached_frac <= 1:
            errs.append(f"drone.takeoff_reached_frac {self.takeoff_reached_frac} outside 0..1")
        if not 2 <= self.gps_min_fix <= 6:
            errs.append(f"drone.gps_min_fix {self.gps_min_fix} outside 2..6 (3 = 3D fix)")
        return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_DRONE_CONFIG, help="JSON config (default drone_config.json)")
    args = ap.parse_args()
    try:
        cfg = DroneConfig.load(args.config)
        data = read_config(args.config)
    except (ValueError, json.JSONDecodeError) as e:
        sys.exit(f"{args.config}: {e}")
    print(f"{args.config}: OK")
    print("drone:")
    for k, v in asdict(cfg).items():
        print(f"  {k:24s} {v}")
    for name, section in data.items():
        if name not in ("drone",) and not name.startswith("_") and isinstance(section, dict):
            print(f"{name}:")
            for k, v in section.items():
                print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
