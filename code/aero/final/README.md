# Final mission: green banner, SkyScan zigzag, QR drop, blue banner

Team VaanYukthi, SAE AeroTHON 2026.

One script flies the whole mission: `run_mission.py`. It combines the logic of `offboard processing/green banner`
(ground banner pass), `offboard processing/qr code/final qr` (register / match / payload drop) and `skyscan_mission`
(zigzag with red-zone avoidance). It uses one MAVLink link and one camera stream.

```
 1  TAKEOFF       GUIDED, arm, take off to 5 m                                   gimbal -90 (down)
 2  REGISTER      straight ahead up to 2 m; QR seen -> hover, 8 sharp views = reference QR
 3  GREEN         slide 1.5 m at 45 deg forward-left (nose fixed)                gimbal -45
 4                search -> stop 5 m before the banner -> centre -> down to 2 m -> centre -> pass 1 m beyond
 5  CORRIDOR      straight 10 m at 2 m; green banner detection OFF                gimbal turns to -90
 6  SKYSCAN       climb to 10 m, zigzag from fence point 1, live red-zone stop / bypass / re-plan
 7  QR CHECK      QR seen on the way: stop, fly over it, compare it with the reference
 8                  wrong QR -> back to the point where it was seen, zigzag continues (that QR is ignored from now on)
 9  QR DROP       right QR -> centre over it at 10 m, straight down to 2 m, lower / settle / retract, climb to 10 m
10  CORNER 4      fly to fence corner 4 (around red zones) at 10 m, down to 5 m    gimbal -45
11  BLUE          same as the green banner, no 45 deg offset: search, centre, down to 2 m, centre, pass
12  RTL
```

## Folder

```
final/
  run_mission.py               THE ONLY FILE YOU RUN: loads everything once, checks, waits for GO
  config/
    mission_config.json        ALL settings except the field: drone link, spool, one section per step
    green_banner_detector.json green ground board 11.5 x 1 ft, #00B140, white border check (set from the spec)
    blue_banner_detector.json  blue ground board 11.5 x 1 ft, #0000FF (set from the spec, see below)
    a8mini_calib.json          A8 mini calibration (1920x1080)
  mission/
    core.py                    per-run preflight, take-off, 10 Hz loop + safety gates, commands, log, display, abort
    resources.py               the slow part (plan check, gimbal, YOLO, camera, red-zone detector, drone link, spool)
    runner.py                  order of the steps (checks, wait for GO, steps 1-12) + endings of a run
    settings.py                loads and checks mission_config.json
    phases.py                  START_HOVER, REGISTER, CORRIDOR, CORNER4
    banner_phase.py            green / blue banner (ground_banner_pass.py state machine)
    skyscan_phase.py           zigzag + red zone (SkyScan controller) + QR check / return
    qr_drop_phase.py           align, descend, payload, climb back (final_qr_mission.py)
  skyscan/                     SkyScan files: config.py (FIELD, zigzag, red zone), planner, avoidance, red-zone detector
  qr/                          qr_vision.py, qr_hybrid_matcher_fast.py, best.pt (YOLO)
  common/                      drone_control, set_mode, camera_stream, gimbal_control, gimbal_keeper, spool_servo,
                               banner_detector, util
  logs/                        final_mission_*.log, per-tick .csv, reference_*.npz/.png/.jpg
```

The folder is self-contained. Fixes made in the original folders are **not** picked up here (and the other way round).

## Start early, type GO when ready

Loading torch / CUDA / ultralytics, opening the camera and connecting to the drone takes a while, so start the script
early. It loads everything once, runs the pre-flight checks, then waits (like SkyScan):

```powershell
conda activate gpu
cd final
python run_mission.py --fly
...
>>> READY. Type GO to ARM AND FLY (--fly), Q to quit:
GO
```

- **GO**: the quick checks run again (armed? telemetry, GPS, camera, gimbal), then it arms and takes off at once.
- **Q** (or Ctrl-C while waiting): quit.
- While it waits, the drone link and the camera stay alive, and the gimbal stays pointed down.
- After the mission it asks for GO again without loading again. Every run starts fresh (new reference QR, empty
  red-zone map). If the checks fail (e.g. no GPS fix yet), it says why: press Enter to check again.
- `mission_config.json` is re-read before every run. Restart the script after changing `skyscan/config.py`, the
  `drone` or `spool` section, `mission.camera` or `qr.model` (those are loaded once at start).
- Without `--fly` it is a dry-run (no drone link, simulated drone, same GO prompt).

## How to run

```powershell
conda activate gpu
cd final
```

| Step | Command | What to check |
|---|---|---|
| 1. Field and zigzag | `python run_mission.py --plan-only` | Plan check PASSED, 3 lanes, `skyscan/output/plan.png` looks right. |
| 2. Spool | `python common/spool_servo.py --test` | The servo follows the PWM (uses `config/mission_config.json`, section `spool`). |
| 3. Dry run | `python run_mission.py` | Nothing is sent to the drone. The camera and every detector run for real, and the drone is simulated. |
| 4. Real flight | `python run_mission.py --fly` | Outdoors, GPS fix, pilot on the RC with POSHOLD ready (mode switch NOT on POSHOLD before GO, so one flip takes over). |

Options: `--camera test.mp4 --loop-video` (recorded video), `--no-display`, `--record out.mp4`.
In flight, press **q** in the window or **Ctrl-C** once to stop: spool neutral, zero velocity, LAND.

## Recording a test flight (battery check, banner footage)

`common/gimbal_control.py` shows the live camera, moves the gimbal and records video:

```powershell
cd final
python common/gimbal_control.py              # V = start / stop recording, Q = quit, X = look straight down
python common/gimbal_control.py --no-drone   # without the MAVLink link (no battery, no drone-link warning)
```

- Recordings go to `final/recordings/gimbal_YYYYMMDD_HHMMSS.mp4`, full camera size.
- A dim strip along the top of every recorded frame shows the **clock**, the **REC time** (flight time on the battery)
  and, from the drone, the **battery voltage / current, flight mode and armed state**.
- **Connection loss is shown in red** in the strip (and in the live window) and printed in the terminal with its time:
  `VIDEO LOST` (no camera frame for 1 s) and `DRONE LINK LOST` (nothing from the autopilot for 2.5 s), then
  `... back after x s`. While the camera picture is missing the last frame is repeated, so the recording keeps real
  time. The camera stream reconnects by itself.
- If the battery value stops updating, it is shown as "last known, x s old".
- It uses the drone link of `config/mission_config.json` (GCS id 254): **do not run it together with
  `run_mission.py`**.

## Settings

- **`skyscan/config.py`**: `FIELD` (HOME and the 4 fence corners: 1 = start edge left, 2, 3, 4 = start edge right),
  `SEARCH_ALT_M` = 10 m, zigzag speeds, red-zone colour and size, safety margin, battery (`BATTERY_CELLS` = 4).
  `CONNECTION_STRING` and `END_ACTION` there are **not used**.
- **`config/mission_config.json`**: everything else. Paths are relative to `final/`. The main values:

| Section | Key | Value | Meaning |
|---|---|---|---|
| `mission` | `takeoff_alt_m` | 5 | step 1 |
| `qr` | `qr_size_m` | 1.0 | QR finder squares edge to edge (about 112 px wide from 10 m, 225 px from 5 m) |
| `register` | `max_dist_m` / `on_fail` | 2 / `land` | step 2; `continue` = fly on without a reference (no QR check, no drop) |
| `green_banner` | `offset_dist_m` / `offset_left_deg` | 1.5 / 45 | step 3 |
| `green_banner` | `pass_alt` / `pass_beyond_m` / `on_fail` | 2 / 1 / `land` | step 4 |
| `corridor` | `dist_m` / `speed` | 10 / 0.5 | step 5, flown at the pass altitude (2 m) |
| `qr_check` | `approach_radius_m` / `check_s` / `reject_radius_m` | 0.5 / 4 / 2 | steps 7-8 |
| `qr_drop` | `drop_alt_m` / `on_fail` | 2 / `land` | step 9 |
| `corner4` | `corner` / `banner_alt_m` / `search_heading_deg` | 4 / 5 / -1 | step 10; heading < 0 = keep the lane heading |
| `blue_banner` | `offset_dist_m` / `on_fail` | 0 / `continue` | step 11; `continue` = RTL even if the banner was not found |

## What happens when

| Situation | Result |
|---|---|
| No QR seen / registered at the 2 m point within 20 s | `register.on_fail`: LAND (default) |
| Green banner not found within 5 m, lost, or a timeout | `green_banner.on_fail`: LAND (default) |
| Red zone ahead on the zigzag | SkyScan: stop, bypass on the free side, re-plan the rest |
| QR on the zigzag outside the field, or in / behind a keep-out | ignored, the zigzag continues |
| QR checked, not the same | back to the point where it was seen, the zigzag continues; that QR is never checked again |
| Zigzag finished, right QR never found | no drop, fly on to corner 4 |
| Right QR lost while aligning (10 s) / align timeout | `qr_drop.on_fail`: LAND (default) |
| Blue banner not found | `blue_banner.on_fail`: RTL (default) |
| Within `REDZONE_ABORT_DISTANCE_M` of a red zone, SkyScan leg timeout, beyond 80 m from HOME | `HOLD_MODE` = POSHOLD (SkyScan rule; never overrides a mode the pilot / FC chose) |
| Low battery | NOT checked by the script: the FC battery failsafe (`BATT_FS_LOW_ACT`, required by pre-flight) changes the mode, the script stops commanding |
| Battery below 3.5 V/cell | RTL |
| GPS 3D fix lost | stop commanding; ArduPilot's failsafe acts |
| Gimbal not at the pitch the step needs | hold; after 5 s (10 s after a -90 / -45 change) LAND |
| Pilot switches mode on the RC, radio failsafe | the script stops at once and sends nothing more |
| Ctrl-C, `q`, any error, camera / telemetry lost | spool neutral, zero velocity, LAND |

Hard limits in the code: horizontal speed 1.5 m/s (banner, QR and corridor speeds are checked to be at most 1.0),
descent 0.5 m/s, climb 1.0 m/s, no climb above 12 m, no descent below 1 m.

## Check before the first flight

- **Banners (Mission 2 field spec).** The drone aligns on the GROUND boards, not the arch boards:

  | Board | Where | Size | Colour (OpenCV HSV) | Detector |
  |---|---|---|---|---|
  | green ground | entrance of the ENTRY corridor arch | 11.5 x 1 ft | #00B140 = H 71, S 255, V 177 | `green_banner_detector.json`: H 60-82 |
  | blue ground | entrance of the EXIT corridor arch | 11.5 x 1 ft | #0000FF = H 120, S 255, V 255 | `blue_banner_detector.json`: H 100-135 |

  Both: S >= 120, V >= 40 (sun / shadow margin). Every board has a 1-inch white border, so the coloured part is
  136 x 10 in (aspect 13.6). Shape limits set from that, the same for both:
  - aspect 13.5-45: lying flat it looks thinner than it is (about 15 at 1 m ahead from 2 m, 19 at the 5 m align
    distance, about 30 at 10 m ahead). The upright ARCH boards (11.5 x 1.5 ft, coloured part 136 x 16 in) look about
    10-12 from the drone and are rejected.
  - proc_width 960 and open_k 3: the board is only about 8 px thick 10 m ahead; a larger opening would erase it.
  - **white border check** (`border_check`): a candidate needs white (S <= 70, V >= 140) in at least 30 % of a thin
    ring just outside its coloured area. Same-colour grass, shirts or tarps have no white border and are rejected
    ("border 0.00" in the overlay). It is only checked once the 1-inch border is at least 1.5 processed pixels wide
    (about 10 m ahead or closer); further away, shape and colour decide alone. In shade the border may read below
    V 140: lower `white_v_min` if real boards are rejected with "border ...".
  Tested only on synthetic frames (board with border detected, without border rejected). Check both on real footage
  at 5 m with the gimbal at -45 deg:
  `python common/banner_detector.py --source green.mp4 --config config/green_banner_detector.json` (and blue).
- **Corridor and arch:** walls 8 ft (2.44 m) high, 11.5 ft (3.5 m) apart, 22 ft (6.7 m) long. The pass and the
  corridor leg (10 m, ends about 2 m past the walls) are flown at `green_banner.pass_alt` = 2 m. **Measure the clear
  height under the arch boards**: if it is below about 2.5 m, lower `pass_alt` (and `low_align_dist_m` /
  `low_too_close_m` with it: at -45 deg the image centre is `pass_alt` metres ahead). After the blue pass the drone
  goes straight to RTL (RTL climbs to RTL_ALT from inside the exit corridor).
- **Field:** `FIELD` in `skyscan/config.py` must be the field you fly on. Pre-flight refuses if the drone is more than
  10 m from that field's HOME.
- **Corner 4 = start edge, right corner** (the corner order of `skyscan/config.py`). The drone flies to that corner
  moved 3 m inside the fence, at 10 m, then descends to 5 m. It searches for the blue banner along its current heading
  (the zigzag lane heading) unless `corner4.search_heading_deg` is set.
- **QR at 10 m:** the 1 m QR is about 112 px wide from 10 m. The final QR mission was only tested with 40 cm QRs from 5 m.
  Check registration (5 m) and matching (10 m) on real frames before the flight.
- **Drift during the drop:** the descent from 10 m to 2 m is straight down without centring, as in the final QR mission.
  Wind drift over 8 m is not corrected.
- **ArduPilot parameters:** as in the SkyScan README (FS_THR_ENABLE, FS_GCS_ENABLE, battery failsafe, RTL_ALT,
  backstop fence that includes HOME, GUID_TIMEOUT, SERVO9_FUNCTION = 0).

## Tested

**Not flown, and not run as a full dry run.** Checked so far:
- every file compiles; the settings and `skyscan/config.py` load
- the simulated drone moves and turns
- `--plan-only` prints the plan for field `old` (3 lanes, 100 % coverage, PASSED)
- `run_mission.py` compiles and imports; the GO prompt / repeat-run loop has **not** been run yet
