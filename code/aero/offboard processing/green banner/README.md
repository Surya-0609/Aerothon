# Green Banner Mission — SAE AeroTHON 2026, Team VaanYukthi

Finds the green banner lying flat on the ground, aligns over it, and lands 1 m past it.
Vision is classical OpenCV only (HSV colour + shape checks, no ML). The drone is flown over MAVLink
in ArduCopter **GUIDED** mode through the SIYI HM30 link. The camera is the SIYI A8 mini.

> **Dry-run is the default.** No MAVLink command is sent unless you pass `--fly`.

---

## Quick start

All commands are run from this folder:

```powershell
cd "offboard processing/green banner"
```

| What | Command |
|---|---|
| Dry-run on the live SIYI camera (nothing is sent to the drone) | `python ground_banner_pass.py` |
| Dry-run on a recorded video | `python ground_banner_pass.py --camera test.mp4 --loop-video` |
| Dry-run and save the overlay video | `python ground_banner_pass.py --camera test.mp4 --record out.mp4` |
| Dry-run without a window | `python ground_banner_pass.py --no-display` |
| **Real flight** | `python ground_banner_pass.py --fly` |
| Use another config file | `python ground_banner_pass.py --config other.json` |

Press **q** in the video window or **Ctrl+C** to stop. During a real flight this stops the drone and lands it
(only while it is still in GUIDED and armed).

### Requirements

```powershell
pip install opencv-python numpy pymavlink av
```

---

## Mission sequence (`ground_banner_pass.py`)

```
PREFLIGHT -> TAKEOFF -> OFFSET -> SEARCH -> APPROACH -> ALIGN -> DESCEND -> APPROACH -> ALIGN -> PASS -> DONE (LAND)
```

| # | State | What the drone does | Main settings |
|---|---|---|---|
| 1 | PREFLIGHT | Checks the link, GPS, heading and camera. Points the gimbal to -45° and checks it. Refuses to start if the drone is already armed. | `drone` section |
| 2 | TAKEOFF | GUIDED, arm, take off to **5 m**. | `alt` |
| 3 | OFFSET | Once only. Slides **1.5 m diagonally forward-left (45°)** while the nose keeps pointing the same way: about 1.06 m forward and 1.06 m left. | `offset_dist_m`, `offset_left_deg`, `offset_speed` |
| 4 | SEARCH | Creeps forward looking for the banner and stops while a possible banner is being confirmed. If the banner is cut off at the bottom of the picture (too close), it backs up. **If nothing is found within `search_max_dist` of takeoff, it lands.** | `search_speed`, `search_max_dist` |
| 5 | APPROACH (5 m) | Moves until the banner is **5 m ahead**. If the banner is closer than **2.5 m**, it flies backwards until it is 5 m ahead again. | `align_dist_m`, `too_close_m`, `approach_speed`, `backup_speed` |
| 6 | ALIGN (5 m) | Hovers and slides sideways until the banner is straight ahead (±0.10 m for 10 frames). | `align_tol_m`, `align_frames`, `max_vy` |
| 7 | DESCEND | Goes down from 5 m to **2 m**, keeping the banner straight ahead. | `pass_alt`, `descend_speed` |
| 8 | APPROACH (2 m) | Moves until the banner is **2 m ahead** (backs up if it is closer than 1.0 m). At 2 m the camera sees closer, so this pair of distances is used. | `low_align_dist_m`, `low_too_close_m` |
| 9 | ALIGN (2 m) | Centres again, because the descent can drift the drone sideways. | same as ALIGN |
| 10 | PASS | Flies at 2 m over the banner to **1 m past its centre**. | `pass_speed`, `pass_beyond_m`, `arrive_tol_m` |
| 11 | DONE | Stops, holds for 1 s, then **LAND**s. | `done_hold_s`, `end_action` |

**How the banner position is found:** the camera looks forward-down at -45°. The centre pixel of the banner is
undistorted with the A8 mini calibration, turned into a ray, and intersected with flat ground at the current
altitude. That gives metres forward and right of the drone, which is stored as a fixed point in the local NED frame.
Detections that touch the bottom edge of the image are not used, because only part of the banner is visible.

### What happens if...

| Situation | Result |
|---|---|
| The banner is never seen | SEARCH runs until `search_max_dist` from takeoff, then the drone lands |
| The banner is lost in APPROACH or ALIGN | The drone stops and returns to SEARCH (at its current altitude), or lands if the search distance is used up |
| The banner is too close | The drone backs up to the align distance (`too_close_m` at 5 m, `low_too_close_m` at 2 m) |
| A stage takes too long | The drone lands (`offset_`, `approach_`, `align_`, `descend_`, `pass_timeout_s`, `mission_timeout_s`) |
| The gimbal is not at -45° | The drone holds in place; after `gimbal_lost_abort_s` it lands |
| A camera frame or telemetry is stale | Speed is set to zero; if this lasts too long, the drone lands |
| The pilot switches mode on the RC (LOITER, POSHOLD, ...) or there is a radio failsafe | The script stops and sends **nothing** more; the pilot is in control |
| Ctrl+C, `q`, or any error | Speed is set to zero, then LAND (only while still GUIDED and armed) |

**Hard limits** (in code, not changeable from config): altitude 1–5 m, horizontal speed ≤ 1 m/s,
vertical speed ≤ 0.5 m/s, never flies further than `max_total_dist` from takeoff. The heading is always held.

---

## Configuration — `drone_config.json`

Every mission setting is in the **`"ground_banner"`** section. Edit the value and save; the next run uses it.
If a value is out of range, the script refuses to start and says which value is wrong.
The link, GPS and timeout settings are in the **`"drone"`** section.

Most-used settings:

| Key | Default | Meaning |
|---|---|---|
| `alt` | 5.0 | Takeoff and search altitude (m, max 5) |
| `offset_dist_m` | 1.5 | Diagonal move after takeoff (m); `0` = skip it |
| `offset_left_deg` | 45 | Direction of that move, in degrees left of the nose (`-45` = forward-right) |
| `search_speed` | 0.8 | Forward speed while searching (m/s) |
| `search_max_dist` | 5.0 | Gives up and lands at this distance from takeoff (m). Includes the offset move |
| `align_dist_m` / `too_close_m` | 5.0 / 2.5 | At 5 m height: align with the banner this far ahead / back up if it is closer than this |
| `low_align_dist_m` / `low_too_close_m` | 2.0 / 1.0 | The same two values, used at `pass_alt` |
| `pass_alt` | 2.0 | Altitude it descends to after the first align (m) |
| `descend_speed` | 0.3 | Descent speed (m/s, max 0.5) |
| `pass_beyond_m` | 1.0 | Lands this far past the banner centre (m) |
| `max_total_dist` | 10.0 | Never flies further than this from takeoff (m) |
| `align_timeout_s` | 18 | Time limit for **each** ALIGN (s) |
| `mission_timeout_s` | 120 | Time limit for everything after takeoff (s) |
| `end_action` | `"land"` | `"land"`, or anything else to hover at the end |
| `gimbal_pitch_deg` | -45 | Camera tilt; all ground distances depend on it |
| `camera` | RTSP URL | Video source (RTSP URL, camera index or video file) |

The remaining keys are controller gains (`kp_*`), acceleration limits (`*_accel`), tolerances and smoothing
(`pos_ema_alpha`). Only change them if the drone moves too sharply or too slowly.

Check that the `drone` section loads without errors (no flight):

```powershell
python drone_control.py
```

---

## Detector tuning — `ground_banner_detector.json`

HSV colour limits (`h_lo`..`v_hi`) and shape checks (area, aspect, rectangularity, solidity, corners).
The banner lies on **grass**, so tune these on real footage at the flight altitude
(gimbal -45°, **5 m**; values tuned at 3 m may miss the smaller banner).

Test the detector alone on a video, an image or a folder of images:

```powershell
python banner_detector.py --source flight.mp4 --config ground_banner_detector.json
python banner_detector.py --source frames/ --config ground_banner_detector.json
python banner_detector.py --source flight.mp4 --no-display --save-video out.mp4 --csv det.csv
```

Keys: `space` = pause, `n` = next frame, `q` = quit.

---

## Files in this folder

| File | Purpose |
|---|---|
| `ground_banner_pass.py` | **Main mission** for the ground banner (this README) |
| `green_banner_align.py` | Older mission for an upright banner ahead (centre, fly forward, stop). Also the base class whose main loop and safety logic `ground_banner_pass.py` reuses |
| `banner_detector.py` | Green banner detector and tracker (OpenCV), with an offline test tool |
| `camera_stream.py` | Low-latency reader for RTSP, a camera or a video file (always returns the newest frame) |
| `drone_control.py` | MAVLink control: modes, arm, takeoff, body-frame velocity, land; `DryRunDrone` simulator |
| `gimbal_control.py` | Interactive SIYI A8 mini gimbal control with live video (W/A/S/D, C, X, Q) |
| `set_mode.py` | Change or print the flight mode: `python set_mode.py LOITER` |
| `takeoff_hover_land.py` | Simple test flight: `python takeoff_hover_land.py --alt 2 --hover 10` |
| `drone_config.json` | All parameters (`drone`, `ground_banner`, test-script sections) |
| `ground_banner_detector.json` | Detector colour and shape thresholds |
| `logs/` | One `banner_YYYYMMDD_HHMMSS.csv` and `.log` per run |

---

## Logs

Each run writes to `logs/`:

- **`.log`**: every state change with its reason (e.g. `STATE APPROACH -> ALIGN: banner 5.02 m ahead`).
- **`.csv`**: one row per loop. The most useful columns are:
  - `state`, `detected`, `confirmed`
  - `meas_fwd_m`, `meas_right_m`: banner position measured from the drone
  - `err_fwd_m`, `err_right_m`: distance to the current target
  - `vx`, `vy`, `vz`: commanded velocity
  - `alt`, `dist_home`, `note`

---

## Before a real flight

1. **Check the camera and gimbal.** Run `python gimbal_control.py` and confirm the video and the -45° pitch.
2. **Do a dry-run on the live camera.** Run `python ground_banner_pass.py` and put the banner in view. Check that it is detected and that the reported distances look right.
3. **Check the RC.** Mission Planner stays connected. The pilot keeps a mode switch to LOITER/POSHOLD ready to take over.
4. **Fly.** Run `python ground_banner_pass.py --fly`.
