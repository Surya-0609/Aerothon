# QR lane mission: register a QR, search the fence on 2 lanes, drop on the same QR, RTL

Team VaanYukthi, SAE AeroTHON 2026. Script: `qr_lane_mission.py`. Settings: `qr_lane_config.json`.

```
GO (throttle DOWN) -> TAKEOFF 5 m at point 1 -> START_HOVER
  -> point 2 -> REGISTER   hold over point 2, CENTRE over the QR below (within 0.2 m),
                           then 8 sharp views of it = the reference QR
                           (nothing else happens before it is taken; not taken in 30 s -> LAND)
  -> transit to point 3 = the start of lane 1
  -> CLEAR: QR matching starts only once the reference QR is out of view for 1 s
  -> lane 1 (point 3 -> 4) -> lane change (4 -> 5) -> lane 2 (5 -> 6)   (every frame matched against the reference)
        QR seen   -> STOPPING -> APPROACH (fly over it) -> QR_CHECK (hover 4 s, compare)
                       same QR  -> ALIGN at 5 m -> DROP_HOLD 3 s -> PAYLOAD_DELIVERY at 5 m -> RTL
                       wrong QR -> RETURN to where it stopped, the lane continues (that QR is ignored from now on)
        same QR confirmed while flying -> ALIGN at once
        QR lost while ALIGN / DROP_HOLD -> SEARCH: hover, it must be confirmed as the SAME QR again (10 s)
  -> lanes finished, same QR not found -> RTL
Anything abnormal -> POSHOLD: the pilot flies it with the sticks.
```

Registration, matching and alignment follow `offboard processing/qr code/final qr/test_match_drop.py`:
REGISTER (centred over the QR, then 8 sharp views of the QR nearest the image centre) -> CLEAR (the reference out of view) -> MATCH (module
grid >= 0.90, SIFT second opinion, 4 of the last 6 frames) -> ALIGN (within 13 cm for 10 frames) -> hold -> drop.
A lost QR goes back to MATCH, as in the bench test. The bench test itself is a good check before a flight:
`python test_match_drop.py --gimbal-pitch-deg 0` in that folder.

## The reference QR

At point 2 the reference is taken in three steps:

1. **Settle:** the drone **holds its position over point 2** for `register_settle_s` (4 s). It flies back if GPS
   drift moves it away; it does not just stop sending commands.
2. **Centre:** it locates the QR below by solvePnP (no matching yet) and flies slowly (0.2 m/s) until it is
   **directly over it**: within `register_centre_radius_m` (0.2 m) for `register_centre_results` (5) vision
   results in a row.
   - A QR straight under the camera is the biggest and least skewed it gets, so the views are the best possible.
   - It follows the QR nearest to it, and then always that same one: a second QR in view does not pull it away.
   - While no QR is located, it holds over point 2.
3. **Views:** holding over the centred QR, it collects 8 sharp views of the QR nearest the image centre (the
   matcher's `Registrar`: sharpness >= 40, finder patterns >= 0.90, majority vote). That is the reference.

- Progress is logged every 2 s, e.g. `REGISTER 4 / 30 s: centring over the QR: 0.31 m (0/5)` or
  `REGISTER 12 / 30 s: register 3/8: blur 23 < 40`. The reason is also on the video overlay.
- **No waypoint after point 2 is ever flown without a reference.** If centring + views are not done within
  `register_timeout_s` (30 s, counted after the settle), the drone lands in place.
- The reference QR's position (used to ignore it later) comes from the last view. If that view had no pose, the
  centred position is used instead.
- Once taken, the log says `REFERENCE QR TAKEN`, and the reference is saved in `logs/` (`reference_<time>.npz`,
  `.png` module grid, `.jpg` photo). Its module grid is drawn top right of the live picture and of the overlay
  video, marked `REF`.
- **CLEAR:** matching starts only once the reference QR has left the camera view for `clear_s` (1 s). Two
  conditions must both hold:
  - by its registered position, it is outside the camera footprint;
  - no QR is detected within `exclude_radius_m` of that position.

  The log says `CLEAR: ... QR matching starts`. After that, the reference is still ignored by its position. If
  CLEAR has not happened when lane 1 starts, the drone flies on and matching starts as soon as it does. QRs passed
  meanwhile are still in view behind it.
- The plan check refuses a take-off position from which the reference would still be in view over the first half of
  lane 1.

## The points

| Point | What | How it is set |
|---|---|---|
| **1** | take-off point = home | automatic: where the drone stands when you type **GO** |
| **2** | reference QR (registered here) | `point2_fr_m` = [forward, right] m from point 1 (default [1, 0]) |
| **3** | lane 1 start | `point3_fr_m` (default [4, 0]) |
| **4** | lane 1 end | `point4_fr_m` (default [12, 0]) |
| **5** | lane 2 start | computed: point 4 moved `lane_spacing_m` (2.5 m) towards the fence centre |
| **6** | lane 2 end | computed: point 3 moved the same way. Then RTL |
| fence | 4 corners | `fence_latlon` = GPS [lat, lon] (the safety limit) |

With `waypoint_spacing_m: 0` (the default) these **6 points are the only waypoints**: the drone flies straight lines
1 -> 2 -> 3 -> 4 -> 5 -> 6 and stops briefly at each, then RTL. QR matching still runs on every frame on the way from
3 to 6, so a QR anywhere along the lanes is found. With `waypoint_spacing_m` 0.5-3 m, extra waypoints are added
between the points, at most that far apart. Each waypoint may take `wp_timeout_s` (20 s) plus 1.5 x the time its
leg needs (8 m at 0.5 m/s: 20 + 24 = 44 s) before the drone switches to POSHOLD.

```
                 fence
   +-----------------------------+
   |  P4 ------------------> P5  |      lane 2 = lane 1 moved lane_spacing_m (2.5 m)
   |   ^                     |   |      towards the fence centre, flown back
   |   | lane 1       lane 2 |   |
   |   |                     v   |
   |  P3                     P6 -+--> RTL
   +---^-------------------------+
       |  transit
      P2  reference QR: hold, register, then CLEAR
       ^
      P1  take-off (drone here at GO, nose pointing at P2 / along the lanes)
```

- **forward** is the direction the drone's nose points at GO, and **right** is to its right; negative values mean
  behind or left. Example: `"point3_fr_m": [4.0, 0.0]` = 4 m straight ahead of the nose.
- `"point2_fr_m": [0.0, 0.0]` puts the reference QR under the take-off point. It is then registered right after
  take-off, from 5 m above it.
- **Placing the drone at point 1:** put the reference QR at point 2 (by default 1 m in front of the nose), and point
  the nose so that points 3 and 4 fall inside the fence. The heading is held for the whole flight: the drone slides
  sideways and backwards and never turns.
- **Point 1 / home:** at GO the script reads the GPS position and the local position and places the fence (GPS)
  relative to them. ArduPilot sets its own HOME at arming, at the same place, and RTL returns there.
- **GO is refused** if the plan does not fit: any lane waypoint outside the fence (the drone stands in the wrong
  place or faces the wrong way), the take-off point more than `max_start_dist_m` (30 m) from the fence, lane 1
  shorter than 1 m, or the reference QR still in view over the first half of lane 1.
- The plan is rebuilt at every GO with the real position and written to `plan/`. `qr_lane_plan.png` marks P1-P6.
- The plan printout gives how much of the fence the lanes show, e.g. `the camera shows 100 % of the fence`. Below
  95 % it adds a WARNING. Then move points 3 / 4, or change `lanes` / `lane_spacing_m`. At 5 m a whole 40 cm QR is
  seen up to 2.28 m ahead / behind and 4.23 m to the sides.
- In `--plan-only` and dry runs there is no drone, so a simulated point 1 is used. It is placed so that point 3 is
  1 m inside the fence's start edge and a quarter of its width in from corner 1, with the nose along the long side.
  Change it with `dry_run_start_latlon` and `dry_run_heading_deg`.

## Fence

`fence_latlon` holds the 4 corners `[lat, lon]`, **in order around the field** (clockwise or anticlockwise).

- The fence does not decide where the lanes are: points 3 and 4 do. It is the safety limit. GO is refused if a lane
  leaves it, and the drone switches to POSHOLD if it gets more than `fence_margin_m` (2 m) outside it on the lanes.
- QRs seen more than `qr_in_fence_margin_m` (0.5 m) outside the fence are ignored.
- Lane 2 goes to the side of lane 1 where the fence centre is.
- **The corners in the config file are placeholders. Replace them with the real fence.** The plan check fails if
  the corners are not in order or are not a rectangle (corner 3 more than 1 m off).

## Files

| File | What |
|---|---|
| `qr_lane_mission.py` | The mission (run this). Reuses `final_qr_mission.py`, `qr_pnp_align.py`, `qr_hybrid_matcher_fast.py`, `drone_control.py`, `spool_servo.py`, `gimbal_control.py` |
| `qr_lane_config.json` | Mission settings: altitude, fence, lanes, speeds, QR check, safety, throttle |
| `drone_config.json` | Shared: MAVLink link (`drone`) and payload spool (`spool`) |
| `camera_stream.py` | Video: SIYI RTSP `rtsp://192.168.144.25:8554/main.264`, PyAV with FFmpeg defaults, reader thread |
| `../best(1).pt` | YOLO QR model (`model` in the config; same model as the other `best.pt` copies) |
| `a8mini_calib.json` | A8 mini camera calibration (1920x1080) |
| `plan/` | Written by the script: `qr_lane_mission.waypoints`, `qr_lane_fence.waypoints`, `qr_lane_waypoints.csv`, `qr_lane_plan.png` |
| `logs/` | one set per run, see **Logs and video** below |

The `.waypoints` files are only for viewing in Mission Planner: in PLAN, use Load WP File, then Fence > Load. The
script flies the mission itself in GUIDED. Do not upload them as an AUTO mission.

## How to run

Requirements: the `gpu` conda environment (`ultralytics`, `opencv-python`, `numpy`, `pymavlink`, `av`).

```powershell
conda activate gpu
cd "D:\F Drive\Aerothon-\finalone"
```

| Step | Command | What to check |
|---|---|---|
| 1. Plan | `python qr_lane_mission.py --plan-only` | `PLAN CHECK PASSED`. Open `plan/qr_lane_plan.png`: lanes inside the red fence, F1-F4 in the right places |
| 2. Spool | `python spool_servo.py --test` | The servo follows the PWM (SERVO9) |
| 3. Camera | `python qr_lane_mission.py --camera-test` | Gimbal goes down. QR boxes are shown (green = position measured), with `height` close to the real camera height. `q` quits. No drone link |
| 4. Dry run | `python qr_lane_mission.py` | Loads everything with the real camera, but the drone is simulated and commands are only printed. Type GO |
| 5. Real flight | `python qr_lane_mission.py --fly` | Outdoors, GPS fix, pilot on the RC with POSHOLD on a switch |

Options: `--camera test.mp4 --loop-video` (recorded video), `--no-display`, and any setting as a flag, e.g.
`--alt 4.5`, `--lane-speed 0.4` (`python qr_lane_mission.py --help` shows them all).

### Real flight, step by step

1. Start the script early. It loads YOLO, the camera, the gimbal, the drone link, GPS and the spool, builds the
   plan, and then shows:
   `>>> READY. Type GO to ARM AND FLY (--fly), Q to quit:`
2. **Throttle stick DOWN** on the transmitter. The mode switch must not be on POSHOLD, so that one flip of the
   switch takes over later.
3. Type `GO`. It re-checks everything: RC throttle down, not armed, telemetry, GPS, camera, vision, gimbal, plan.
   Then it arms and takes off at once. If a check fails it prints `NOT READY: ...` and asks again.
4. **Once airborne, move the throttle stick to CENTRE.** If the script switches to POSHOLD, the drone then holds
   its altitude. The script repeats a warning every 5 s until the throttle is centred.
5. To take over at any time, flip the mode switch (POSHOLD). The script stops sending at once.
6. Ctrl-C, or `q` in the window: spool neutral, zero velocity, POSHOLD.

## Logs and video

Every run writes these files to `logs/` (`<time>` = start time, e.g. `20261029_101530`):

| File | Content | From |
|---|---|---|
| `qr_lane_mission_<time>.log` | the text log: every state change, check, warning, abort | script start |
| `qr_lane_mission_<time>.csv` | one row per tick (10 Hz): state, QR match / position, commanded velocity, mode, altitude, heading, frame age, camera fps, battery V / A, note | camera open (while waiting for GO too) |
| `qr_lane_mission_<time>_raw.mp4` | the camera picture as received, every frame (camera fps) | camera open |
| `qr_lane_mission_<time>_overlay.mp4` | the picture with QR boxes, state, mode, altitude, velocity, battery and the last log lines (10 fps) | camera open |
| `reference_<time>.npz / .png / .jpg` | the registered reference QR (module grid + photo) | REGISTER |

- Recording starts as soon as the camera is open. The pre-flight checks, the wait for GO, the flight and the RTL
  start are all recorded. It stops when the script ends (also after Q, an abort or a pilot takeover).
- While the script connects to the drone and waits for GPS, only the raw video is written. The overlay video and
  the CSV start once the GO prompt is shown.
- The video comes from `camera_stream.py`, the same SIYI stream the mission uses (no second connection).
- A long wait for GO makes big files (full-size raw video, `mp4v`). Delete old runs from `logs/`.
- The log lines are also sent to Mission Planner (Messages tab), prefixed `QR:`.

## What happens when

| Situation | Result |
|---|---|
| Reference QR not centred and taken at point 2 within 30 s | LAND in place |
| Reference QR still in view 20 s after lane 1 started (`clear_timeout_s`) | POSHOLD |
| QR seen on a lane (2 sightings in a row at the same spot, inside the fence) | stop, fly over it, check for 4 s |
| Checked QR is not the reference | back to where it stopped, continue the lane; that QR is ignored within 1 m |
| Same QR confirmed | align within 0.13 m for 10 frames, hold 3 s, drop at 5 m, RTL |
| Same QR lost while aligning or holding | hover; it must be re-confirmed as the same QR, then ALIGN again |
| Not re-confirmed within 10 s (`search_timeout_s`) | POSHOLD |
| Lanes finished, same QR not found | RTL |
| More than 2 m outside the fence on a lane, or more than 40 m from home | POSHOLD |
| Waypoint not reached in 20 s, or approach / return / align timeout | POSHOLD (an approach timeout counts as a wrong QR) |
| Camera, vision or telemetry lost for 5 s; gimbal not looking down for 5 s | POSHOLD |
| Spool error, program error, Ctrl-C | spool neutral, POSHOLD |
| POSHOLD refused (e.g. no GPS) | `poshold_fail_action`: LAND |
| Pilot switches mode, or radio failsafe | the script stops at once and sends nothing more |
| Low battery | the FC battery failsafe (`BATT_FS_LOW_ACT`) changes the mode; the script stops |

Hard limits in the code (`qr_pnp_align.py`): altitude at most 5 m, horizontal speed at most 1.0 m/s, descent at
most 0.5 m/s.

## Main settings (`qr_lane_config.json`, section `qr_lane_mission`)

| Key | Default | Meaning |
|---|---|---|
| `alt` | 5.0 | take-off, search and drop altitude (m), max 5 |
| `fence_latlon` | placeholders | 4 corners `[lat, lon]` in order |
| `point2_fr_m` / `point3_fr_m` / `point4_fr_m` | [1,0] / [4,0] / [12,0] | reference QR / lane 1 start / lane 1 end, [forward, right] m from the take-off point |
| `lanes` / `lane_spacing_m` / `waypoint_spacing_m` | 2 / 2.5 / 0 | lane pattern; spacing 0 = only points 1-6 |
| `register_settle_s` / `register_timeout_s` | 4 / 30 | hover before registering / no reference after this -> LAND |
| `register_centre_radius_m` / `register_centre_results` | 0.2 / 5 | centred over the reference QR before the views |
| `clear_s` / `clear_timeout_s` / `exclude_radius_m` | 1 / 20 / 0.8 | CLEAR before matching; the reference ignored within this radius |
| `search_timeout_s` | 10 | lost QR must be re-confirmed within this |
| `qr_size_m` | 0.40 | QR finder squares edge to edge |
| `transit_speed` / `lane_speed` | 0.5 / 0.5 | m/s |
| `check_s` / `reject_radius_m` / `max_checks` | 4 / 1.0 / 10 | QR check |
| `drop_hold_s` | 3.0 | centred hold before the drop |
| `fence_margin_m` / `max_dist_from_home_m` | 2 / 40 | POSHOLD limits |
| `throttle_channel` / `throttle_low_max_pwm` | 3 / 1150 | GO needs the RC throttle at or below this |
| `throttle_centre_min_pwm` / `throttle_centre_max_pwm` | 1400 / 1600 | in the air: warn outside this band |
| `poshold_fail_action` | `land` | `land` or `none` |

Spool PWM and times (`lower_time_s`, `settle_s`, `raise_time_s`) are in `drone_config.json`, section `spool`. At
5 m the rope must reach the ground within `lower_time_s`.

## ArduPilot parameters

| Parameter | Value | Why |
|---|---|---|
| `RTL_ALT` | e.g. 500 (5 m), above any obstacle | RTL climbs to this first (the default is 15 m) |
| `FS_THR_ENABLE` | 1 | RC failsafe |
| `FS_GCS_ENABLE` | 1 | laptop link lost |
| `BATT_FS_LOW_ACT` | 2 (RTL) | low battery |
| `GUID_TIMEOUT` | 3 | the drone stops if velocity commands stop |
| `RCMAP_THROTTLE` | 3 | must match `throttle_channel` |
| `SERVO9_FUNCTION` | 0 | spool servo commanded by the script |
| RC flight modes | include POSHOLD and RTL | one switch to take over |

## Tested

**Not run with the real camera or YOLO yet.** The first real flight went on without taking the reference; no log of
that flight was available. The reference step was then made a hard gate (see **The reference QR**). Checked so far:
- `--plan-only` with the placeholder fence: 6 waypoints (points 1-6), 22.5 m, 100 % of the fence, PLAN CHECK PASSED.
- The state machine against a simulated drone (`DryRunDrone`) and simulated QR detections. In every run the reference
  was taken at point 2 first (`REFERENCE QR TAKEN`), then `CLEAR`, and only then matching:
  - wrong QR + same QR: aligned on the same QR, payload dropped, RTL
  - wrong QR only: checked, rejected, back to the lane, lanes finished, RTL
  - no QR: lanes finished, RTL
  - no reference QR at point 2: LAND after the timeout, no waypoint after point 2 flown
  - reference QR 1 m off point 2 (0.8 m beyond, 0.6 m right): centred over it in 5 s, views taken there, the
    reference position is the QR's (N 1.80 E 0.60), then lanes, same QR found, payload dropped, RTL
- Plan check: a lane end outside the fence and a lane change outside the fence are refused; lane 2 goes towards
  the fence centre whichever side lane 1 is on; low fence coverage gives a WARNING.
  - same QR lost for 1.5 s while aligning: re-confirmed as the same QR, aligned again, payload dropped, RTL
  - same QR lost for good while aligning: POSHOLD after 10 s
  - drone pushed off the lane: POSHOLD
- Still to do: camera test on real QRs at 5 m, dry run with the real camera, flight.
