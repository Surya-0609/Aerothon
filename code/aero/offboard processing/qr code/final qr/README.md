# Final QR mission: register, find the same QR, drop the payload

Team VaanYukthi, SAE AeroTHON 2026.

The drone takes off and flies straight ahead. On the way, it takes 8 pictures of a QR on the ground and saves them as the reference. Further on, it looks for the **same** QR, centres over it, drops the payload on the spool, retracts the rope and lands.

```
PREFLIGHT -> TAKEOFF (5 m) -> START_HOVER (3 s)
  -> MOVE 1 m -> REGISTER    hover, 8 sharp views of the QR below = reference    (none in 20 s: LAND)
  -> MOVE 2 m -> CHECK 1/2   hover 3 s, compare every QR with the reference
                   same QR  -> ALIGN (5 m) -> DESCEND straight down to 2 m (no centring)
                            -> HOVER (hold 1 s, no alignment) -> PAYLOAD_DELIVERY at 2 m -> LAND in place
                   no match -> MOVE 1 m -> CHECK 2/2 -> same QR: ALIGN ...  /  no match: LAND
```

Along the ground: **takeoff point → 1 m register → 3 m check 1 → 4 m check 2.** Search, registration and checks fly at **5 m** (`alt`); the drop is at **2 m** (`drop_alt_m`). The descent (`descend_speed` 0.3 m/s, slower over the last metre, never faster than 0.5 m/s) only starts after the same QR is aligned at 5 m. It goes **straight down without centring**, and the camera is not used from then on: a lost QR, a frozen video or the gimbal moving does not stop it. At 2 m it holds still for `drop_hold_s` (1 s), with no second alignment, then drops the payload. Drift on the way down (wind, GPS) is not corrected. A climb is never commanded.

**This folder is self-contained.** Every file it needs is a copy inside it, so it doesn't depend on `../` or `../../green banner/`. A fix made in the original files must be copied here too, and the other way round.

```
final qr/
  final_qr_mission.py        THE MISSION (run this)
  test_match_drop.py         bench test, drone does not move: register a QR, same QR -> centre it by hand -> payload release
  spool_servo.py             payload spool servo + bench-test CLI
  qr_pnp_align.py            vision thread, solvePnP, controller, safety, logging (shared base)
  qr_hybrid_matcher_fast.py  QR registration + matching (module grid, SIFT second opinion)
  drone_control.py           MAVLink: modes, arm, takeoff, velocity, LAND / RTL, dry-run drone
  drone_config.json          ALL SETTINGS: "drone" (link, GPS, timeouts), "spool" (PWM, times), "final_qr_mission"
  set_mode.py                MAVLink connection
  camera_stream.py           SIYI RTSP stream reader
  gimbal_control.py          points the gimbal straight down at start
  green_banner_align.py      shared helpers (Abort, slew, set_gimbal_pitch)
  banner_detector.py         overlay colours / text helper
  best.pt                    YOLO QR model
  a8mini_calib.json          A8 mini camera calibration (1920x1080)
  logs/                      .log, per-frame .csv, reference_*.npz/.png/.jpg of each registration
```

Requirements: the `gpu` conda env (`ultralytics`, `opencv-python`, `numpy`, `pymavlink`, `av`).

## How to run

```powershell
conda activate gpu
cd "offboard processing\qr code\final qr"
```

**Without `--fly` it is a dry run.** Nothing is sent to the drone; the commands are printed and the vehicle is simulated.

| Step | Command | What to check |
|---|---|---|
| 1. Spool | `python spool_servo.py --test` | `FC SERVO9 output` follows the commanded PWM; 1300 lowers, 1700 retracts. |
| 2. Spool sequence | `python spool_servo.py --deliver` | Lower 10 s → settle 3 s → retract 10 s; the hook comes back fully. |
| 2b. Match → align → release | `python test_match_drop.py --gimbal-pitch-deg 0` | The drone does not move; you move the QR by hand in front of the camera. Show the reference QR (8 sharp views), take it out of view, then show a QR: a **different** QR does nothing (grid about 0.5, red). The **same** QR goes to ALIGN: move it onto the black cross (the arrow shows the way); within 15 cm for 10 frames → hold it there 3 s → the payload is released. `--dry-run` only prints the spool commands. |
| 3. Dry run | `python final_qr_mission.py` | Gimbal down, camera about 5 m above the floor (or `--alt` = your height). Put the reference QR under the camera when the log says REGISTER. When it says CHECK, swap in the same QR (→ ALIGN) or a different one (→ next check / LAND). |
| 4. Real flight | `python final_qr_mission.py --fly` | Outdoors, GPS fix, pilot on the RC, the QRs laid out as below. |

Check the log before takeoff:
- `gimbal set to yaw 0, pitch -90.0 deg`
- `camera OK: ~24 fps, frame 1920x1080`
- `spool servo 9 OK: neutral accepted`

### Ground layout (defaults)

| Position along the flight line | What should be there |
|---|---|
| 1 m | the QR to register (reference) |
| 3 m | check point 1: the same QR, or a different one |
| 4 m | check point 2 |

At 5 m altitude the camera sees about ±2.4 m forward and back and ±4.4 m sideways, so the reference QR (2 m behind check 1) is usually still in view. It is dropped from every frame **before** matching, by its ground position (`exclude_radius_m`); without that, two identical QRs in one frame are never confirmed.

## Things to get right

- **QR size: 40 cm, black finder squares edge to edge** (`--qr-size-m 0.40`). The match compares every black/white module. A 40 cm QR is about 87 px wide from 5 m (about 3.5 px per module for a 25×25 QR: enough on rendered test frames, with less margin than at 3 m) and about 217 px at the 2 m drop altitude. An A4 QR cannot be matched from 5 m. If you change the QR or the altitude, change `--qr-size-m` / `--alt` too, or the metres will be wrong.
- **The matcher is strict on purpose.** It needs a module-grid match ≥ 0.90, SIFT must not disagree, and 4 of the last 6 frames must agree. In tests the same QR scored 1.00 and a different QR 0.49.
- **Keep the reference QR out of view at the check points.** A match within 0.8 m (`--exclude-radius-m`) of where the reference QR was registered is ignored. But if two identical QRs are in view at the same time, neither is confirmed: the best match must beat the second-best QR by 0.10.
- **The gimbal is pointed straight down automatically.** If the log says `gimbal NOT set`, stop. During the flight the pitch is re-sent and read back every second (`--gimbal-check-s`). If the camera reports another pitch (e.g. it reset to forward), the log says `gimbal at pitch ... re-commanding it` and the drone holds until it looks down again; after 5 s (`--gimbal-lost-abort-s`) it lands in place.
- **Press Ctrl-C once.** It stops the spool at neutral, zeroes velocity and lands. A second Ctrl-C interrupts the shutdown.
- **Don't run `spool_servo.py` while the mission runs.** It opens its own MAVLink link.

## Flags you may change

**All settings live in `drone_config.json`** (section `"final_qr_mission"`); edit them there. Every setting is also a flag that overrides the file for one run, e.g. `--alt 2.5`. `python final_qr_mission.py --help` shows the values currently in the file. A misspelt key or an out-of-range value stops the script with a message.

| Flag | Default | Meaning |
|---|---|---|
| `--alt` | 5.0 | search / register / check altitude (m) |
| `--drop-alt-m` | 2.0 | descend to this over the matched QR, then drop |
| `--descend-speed` | 0.3 | m/s down (max 0.5) |
| `--start-hover-s` | 3.0 | hover after takeoff |
| `--register-dist-m` | 1.0 | takeoff point → register point |
| `--register-timeout-s` | 20 | no reference after this long → LAND |
| `--check-dist-m` | 2.0 | register point → check 1 |
| `--retry-dist-m` | 1.0 | check → next check |
| `--checks` | 2 | number of check points |
| `--check-s` | 3.0 | hover / matching time at each check |
| `--forward-speed` | 0.3 | m/s along the line |
| `--hover-s` | 3.0 | aligned hover before the drop |
| `--lower-time-s` / `--settle-s` / `--raise-time-s` | 10 / 3 / 10 | spool timings |
| `--servo-num` | 9 | FC servo output of the spool |
| `--exclude-radius-m` | 0.8 | ignore the reference QR if seen again |
| `--bench-forward-camera` | off | **bench only, refused with `--fly`**: gimbal at 0° (forward), maths still as if looking down. Hold the QR `--alt` m in front of the camera: up in the image = ahead of the drone, right = right. |

## Spool and flight controller

The spool settings are in `drone_config.json`, section `"spool"`: `servo_num`, the PWMs (`pwm_neutral` 1500 / `pwm_down` 1100 / `pwm_up` 1900; further from 1500 = faster), the times (`lower_time_s`, `settle_s`, `raise_time_s`) and the limits. `python spool_servo.py --show-config` prints what is in use. The mission and `test_match_drop.py` take the spool times from there too.

| Parameter | Value | Why |
|---|---|---|
| `SERVO9_FUNCTION` | 0 (Disabled) | ArduPilot refuses DO_SET_SERVO on an output that has a function |
| `SERVO9_MIN` / `MAX` / `TRIM` | 1000 / 2000 / 1500 | |
| `BRD_SAFETY_MASK` | add channel 9 (bench) | outputs are off while the safety switch is engaged |

Spool safety:
- Lowering stops (neutral) if the pilot changes mode, on radio failsafe, on disarm, or when telemetry goes stale. Only the rope actually paid out is then retracted, so the hook is never wound into the spool.
- If the link drops while the servo spins, the FC keeps the last PWM until the link comes back.
- After an abort, bring the rope back on the ground with `python spool_servo.py --pwm 1700 --time <s>`.

## What happens when

| Situation | Result |
|---|---|
| No QR registered at the 1 m point in 20 s | LAND in place |
| No matching QR at check 1 | fly 1 m, check 2 |
| No matching QR at check 2 | LAND in place, no drop |
| QR lost while aligning / hovering | hover 10 s waiting for it, then LAND |
| Align takes longer than 30 s | LAND |
| Pilot switches mode on the RC | script stops at once; spool to neutral; pilot in charge |
| Ctrl-C / `q` in the window | spool neutral, zero velocity, LAND |

## Tested

**Without a drone (not yet in flight):**
- **Route:** a simulated drone flew all 5 branches correctly. These were: match at check 1; match at check 2; no match → LAND at 4 m; nothing to register → LAND at 1 m; the reference QR seen again → ignored.
- **Vision:** on rendered QR frames, registration and matching used the real matcher code. The same QR was confirmed with solvePnP; a different QR was rejected.
