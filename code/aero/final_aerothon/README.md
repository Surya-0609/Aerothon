# Final AeroTHON mission (Mission 2): reference QR, green corridor, SkyScan search with QR drop and red-zone dash, blue corridor, RTL

Team VaanYukthi, SAE AeroTHON 2026. **One script flies everything: `run_mission.py`.**
The folder is self-contained: every file it needs is a copy in here. Changes in `finalone/` or `skyscan_mission/` do
not reach it, and the other way round.

## The mission

**Current flight (corridors OFF, green OFF, blue board ON)** - `mission` section `"corridors": false`,
`"green_skip": true`, `"blue_skip": false`:
1. take-off to 5 m -> 1 m along the nose -> reference AprilTag;
2. straight up to 10 m -> the 3 lanes in AUTO (tag check, drop);
3. after the drop (or the last lane): at 10 m to the blue search point **13.170650, 77.533062** (`blue_banner`
   `start_latlon`) -> down to **6.5 m**, nose to **134.7 deg** (`heading_deg`: the corridor direction; the pass follows the nose) -> blue board
   search (1 m diagonal + 3.5 m forward, camera ahead 45 deg down) -> slide sideways until the board is straight ahead;
4. straight down to **1.6 m** -> **2 waypoints straight along the nose: WP1 3.5 m, WP2 7 m ahead** of the aligned
   position (`forward_dist_m` 7, `pass_end_latlon` []), uploaded and flown in **AUTO** at 0.7 m/s: the flight
   controller's lidar avoidance works here;
5. RTL. Board not found / not aligned -> RTL at once. Upload or AUTO refused -> the same line in GUIDED (no
   avoidance). AUTO pass not done in 90 s -> stop, hover in GUIDED, take over on the RC.

```
 1  TAKEOFF        GUIDED, arm, 5 m. HOME = where the drone is powered / armed (ArduPilot HOME, used by RTL)
 2  REFERENCE      at 5 m 1 m along the nose (reference.ref_latlon [] = no GPS point; [lat, lon] = fly there)
                   -> hold there -> the AprilTag nearest the picture centre, read 5 times, 4 with the same ID
                   = the reference ID (no centring: about 1-2 s). (ref_dist_m 1.0)
                   ("target": "qr": 8 sharp views of the QR instead)
 3  GREEN          ENTRY corridor by GPS waypoints (green_corridor), no board alignment:
    CORRIDOR         at 5 m straight to green WP1 (the corridor start)
                     -> straight down to 1.6 m (1.5 .. 1.7 m) at WP1 (no board alignment)
                     -> WP1 .. WP3 in AUTO at 0.7 m/s (walls: the flight controller's lidar avoidance)
                     -> 1 m straight on past WP3
 4  CLIMB          straight up to 10 m there, camera straight down
 5  ZIGZAG         SkyScan lanes over the field (fields.json, generated automatically), flown by the Pixhawk in
                   AUTO at 1.5 m/s (see "Mission on the Pixhawk"). The script watches every frame:
                     tag, other ID -> marked wrong at once (read 2 times at one spot), NO stop, lane continues
                     tag with the reference ID (or a YOLO box without a readable ID)
                               -> GUIDED: stop, fly over it (not reached in 20 s: checked from where it is), compare
                                  with the reference: the reference ID in 4 of the last 6 frames
                                   SAME  -> fly over its ground point until within 0.25 m at 10 m -> straight down to
                                            5 m -> centre again -> hold 2 s -> drop the payload -> climb back to
                                            10 m -> BLUE CORRIDOR at once (the remaining lanes are skipped)
                                   WRONG -> back to where it stopped, AUTO again: the lane continues (that board
                                            is ignored from now on)
                     RED ZONE on the path -> GUIDED: stop 0.75 m before it -> DASH straight across at 4.5 m/s
                                             -> 1 m past it, AUTO again (no bypass, no re-plan)
                     picture lost         -> GUIDED hover -> AUTO again when the picture is back
                   last lane waypoint reached (right QR never found: no drop) -> BLUE CORRIDOR
 6  BLUE           EXIT corridor by GPS waypoints (blue_corridor):
    CORRIDOR         at 10 m straight to blue WP1 (the corridor start; red-zone dash on the way)
                     -> straight down to 1.6 m (1.5 .. 1.7 m) at WP1 (no board alignment)
                     -> WP1 .. WP3 in AUTO at 0.7 m/s (lidar avoidance)
                     -> 1 m straight on past WP3
 7  RTL            (RTL climbs to RTL_ALT first, then flies home and lands)
```

**Not found:** that step is skipped and the mission goes on.
- No reference tag: no checks and no drop (the green corridor and the lanes are still flown).
- The board with the reference ID not found: no drop; after the last lane the blue corridor and RTL.

**No failsafes in the script** (Mission Planner / ArduPilot have them: battery, RC, GCS, fence). It still:
- stops sending at once when the pilot switches mode on the RC, or on a radio failsafe (this also covers an FC
  failsafe changing the mode);
- **hovers while the camera picture is lost or old (`max_frame_age` 0.3 s), and carries on when it comes back** (the
  same for telemetry). Exceptions: the red-zone dash never stops over the red zone, and inside the corridors (after the
  board measurement) the camera is not needed (GPS waypoints + lidar);
- a slow vision **result** (the picture is fine, the processing is late) only holds the drone while it centres over
  the QR (`max_result_age` 1.0 s). Everywhere else it flies to ground points and keeps going (see "Vision speed");
- a corridor not finished in `timeout_s` (120 s, e.g. held up by the walls) -> stops and hovers in GUIDED;
- on Ctrl-C, `q` in the window or a program error: stops and **hovers in GUIDED** (from AUTO it switches to GUIDED
  first). ArduPilot holds position once the commands stop (`GUID_TIMEOUT`). Take over on the RC.

## The corridors (`green_corridor` / `blue_corridor` in `config/mission_config.json`)

The corridor is flown through the GPS waypoints typed in the settings, exactly as typed: **no board detection and no
alignment** (`"align": false`). An optional minimal alignment exists (`"align": true`, see step 2 below): the ground
board detected on the way corrects the corridor sideways. Inside the corridor the flight controller's lidar avoidance (proximity sensor + `OA_*` /
`AVOID_*`, set in Mission Planner) keeps the drone off the walls. `"align": false` = waypoints as typed, no look.
`"enabled": false` = the old ground-board detection and alignment (`green_banner` / `blue_banner`, see
"Ground-board alignment" below).

**Green (entry) corridor** - the green board is on the LEFT side:

| Point | Lat | Lon |
|---|---|---|
| WP1 (start: fly here at 5 m, descend here) | 13.1705832 | 77.5331213 |
| WP2 (middle) | 13.1705891 | 77.5330831 |
| WP3 (end) | 13.1706022 | 77.5330335 |
| exit (1 m past WP3, computed) | 13.1706041 | 77.5330245 |

About 9.8 m from WP1 to WP3, heading about 283 deg (West). WP1 is 2.9 m from the reference QR point.

**Blue (exit) corridor** - the blue board is on the RIGHT side:

| Point | Lat | Lon |
|---|---|---|
| WP1 (start: fly here at 10 m, descend here) | 13.1706616 | 77.5330496 |
| WP2 (middle) | 13.1706492 | 77.5331059 |
| WP3 (end) | 13.1706342 | 77.5331448 |
| exit (1 m past WP3, computed) | 13.1706317 | 77.5331536 |

About 10.8 m from WP1 to WP3, heading about 107 deg (East).
The start of both corridors is WP1.

**How a corridor is flown:**
1. Fly at the current altitude (green 5 m, blue 10 m) straight to the start, WP1 (`start_latlon` `[]` = WP1,
   `entry_before_m` 0 = descend AT the start; a value > 0 descends that far before it, on the corridor axis
   start -> WP3). The red-zone dash still works on this leg.
2. **Minimal alignment - OFF** (`"align": false`, the default now; this step is skipped). With `"align": true`:
   - over the last `look_start_m` (8 m) of the flight to WP1 the board is looked for with the camera straight down
     (green at 5 m: about 9 x 5 m of ground in view, blue at 10 m: about 18 x 10 m);
   - measured by the arrival at WP1 -> no stop: the corridor is shifted and the drone goes straight on. Not measured
     yet -> a short hover at WP1 (`look_alt_m`, 0 = the arrival height) until it is, at most `look_timeout_s`;
   - the board is measured with the board detector (colour from `green_banner` / `blue_banner`, size 3.45 x 0.25 m
     on the ground, white border, the whole board in view), at least 5 times;
   - the board lies across the corridor entrance, so its centre is on the corridor centre line (`board_offset_m` if
     it is not). Its **sideways** offset from the line through the typed waypoints moves **every** waypoint by that
     amount. The offset along the corridor is logged, not corrected;
   - offset larger than `max_shift_m` (2 m: probably a wrong detection), or the board not measured in
     `look_timeout_s` (10 s): the waypoints are used as typed, with a warning;
   - the shifted waypoints are uploaded to the Pixhawk again (the drone hovers meanwhile; upload failed -> the
     corridor is flown in GUIDED through the shifted waypoints);
   - straight on to the corrected WP1 (at the arrival height).
   The log shows e.g. `GREEN board measured: +0.80 m right of the corridor line (+0.30 m along it, not corrected) -
   corridor shifted +0.80 m sideways`.
3. Straight down at the (corrected) WP1 to `alt_m` (1.6 m, inside the asked 1.5-1.7 m) at `descend_speed` (0.3 m/s).
4. AUTO from WP1 to WP3 at `speed` (0.7 m/s), sent again after the switch to AUTO.
5. At WP3 the Pixhawk holds (`NAV_LOITER_UNLIM`); the script switches to GUIDED and flies `exit_extra_m` (1 m)
   straight on along the last leg, at 1.6 m.
6. Green: straight up to 10 m and the lanes. Blue: RTL.

- **AUTO refused** by the Pixhawk -> the corridor is flown in GUIDED through the same waypoints (next waypoint at
  `wp_radius_m`, the last one exactly).
- **Waypoint radius:** ArduCopter uses the parameter `WPNAV_RADIUS` (cm). `wp_radius_m` (2.25 m) is also written into
  each corridor item, but Copter does not reliably use that field, and Mission Planner's own "WP radius" box only
  applies to missions uploaded by Mission Planner. **Set `WPNAV_RADIUS` 200..250 in Mission Planner.** It also
  applies to the lane turns (they start about 2 m early).
- **Pre-flight** refuses to fly if a corridor waypoint is more than 300 m from the take-off point (wrong coordinates
  or wrong field), logs the corridor (waypoints, length, the descend point), and reads and logs `WPNAV_RADIUS`,
  `PRX1_TYPE`, `AVOID_ENABLE`, `AVOID_MARGIN`, `OA_TYPE`, `OA_MARGIN_MAX` (warnings only, nothing is changed).
- Check that the point 1 m past WP3 is outside the corridor and not under an arch: the drone climbs (green) or RTLs
  (blue) there. If not, raise `exit_extra_m`.

| Key | Default | Meaning |
|---|---|---|
| `enabled` | true | false = ground-board detection + alignment instead |
| `waypoints` | (above) | `[[lat, lon], ...]` in flying order, WP1 first |
| `start_latlon` | `[]` | corridor start; `[]` = WP1 |
| `entry_before_m` | 0.0 | 0 = descend AT the start (WP1); > 0 = this far before it |
| `alt_m` | 1.6 | corridor altitude above HOME (1.5 .. 1.7 m wanted; 1.2..3 m allowed) |
| `speed` | 0.7 | m/s in the corridor |
| `wp_radius_m` | 2.25 | written into the items (Copter: `WPNAV_RADIUS`) |
| `descend_speed` | 0.3 | m/s down to `alt_m` |
| `exit_extra_m` | 1.0 | straight on after WP3 |
| `timeout_s` | 120 | not finished -> stop and hover in GUIDED |
| `align` | **false** | false = waypoints as typed, no board detection. true = minimal alignment with the ground board |
| `look_start_m` | 8.0 | the board is looked for over this last part of the flight to the start |
| `look_alt_m` | 0.0 | not measured by the arrival: hover and look at this height (0 = arrival height) |
| `look_timeout_s` | 10 | board not measured in this long -> waypoints as typed |
| `max_shift_m` | 2.0 | a larger sideways offset is not trusted -> waypoints as typed |
| `board_offset_m` | 0.0 | board centre this far RIGHT of the corridor centre line (0 = on it) |

### Mission Planner settings for the lidar (the script does not set them)

| Parameter | Value | Why |
|---|---|---|
| `PRX1_TYPE` | your lidar's type | the lidar as a proximity sensor; check it in Mission Planner (Ctrl+F -> Proximity) |
| `PRX1_ORIENT`, `PRX1_YAW_CORR`, `PRX1_IGN_ANG*` / `PRX1_IGN_WID*` | as mounted | correct direction; ignore the drone's own legs |
| `OA_TYPE` | 1 (BendyRuler) | the object avoidance that works in AUTO, GUIDED and RTL |
| `OA_MARGIN_MAX` | about 0.8 .. 1.0 m | corridor 11.5 ft = 3.5 m wide: about 1.3 m from the drone to each wall. More margin blocks the corridor |
| `OA_BR_LOOKAHEAD` | about 3 m | short corridor |
| `OA_DB_OUTPUT` | >= 1 | the lidar data goes into the avoidance |
| `AVOID_ENABLE` | includes proximity (bit 1, value 2) | simple avoidance |
| `AVOID_MARGIN` | <= 1.0 m | same reason as `OA_MARGIN_MAX` |
| `WPNAV_RADIUS` | 200 .. 250 (cm) | the 2-2.5 m waypoint radius |

GPS alone can drift 1-2 m in a 3.5 m wide corridor: the lidar avoidance is what keeps the drone off the walls.
Test the corridor once on its own before the competition run.

## Target: AprilTag boards (changed 2026-10-30)

The boards on the field are **AprilTags (family 36h11), a different ID on every board** (photos: 200, 300, 400,
500), not QR codes. `config/mission_config.json`, section `qr`, `"target": "apriltag"` selects `tag_matcher.py`
instead of the QR matcher; `"target": "qr"` brings the QR code back unchanged. Everything after "confirmed" (centring,
5 m, drop) is the same.

- **Finding tags:** the AprilTag decoder runs on the whole frame (one threshold window, plus a quarter-size pass
  for big close-up tags, ~30-50 ms), and on every YOLO box (`weights.pt`) it missed. A YOLO box with no readable
  tag (drain holes were boxed in the photos) never matches; it only gets a closer look if its pose height is
  plausible.
- **Reference:** at the reference point, the readable tag nearest the picture centre, read 5 times; 4 must give the
  same ID.
- **Same board:** the reference ID in 4 of the last 6 frames.
- **Wrong board:** another ID read `tag_reject_frames` (2) times at one ground point is marked wrong **at once, no
  stop and no 4 s check**. A stop already running for it ends (back to the lane).
- **`qr_size_m`** = edge of the **black square** (measured: 1.0 m). It sets the height and
  position from solvePnP: a wrong value gives a wrong height and the pose check rejects the tag.
- Check on pictures: `python tag_matcher.py photo.jpg ...` (prints every tag ID and its size in pixels).

Tested (not flown): the 7 board photos (all IDs read, also scaled down to 120 / 60 / 45 px); synthetic overhead
frames through the real vision + mission decisions with `weights.pt`: reference taken at 5 m (ID 300 among two
tags), wrong tags 200 / 400 rejected without a stop at 10 m, target 300 confirmed beside a rejected tag (height
10.00 m, position within 0.01 m), a running check ended by a wrong ID.

## Field (from the organiser's spec, Mission 2)

| Board | Where | Size | Colour |
|---|---|---|---|
| green ground board | entrance of the ENTRY corridor arch (left side) | 11.5 x 1 ft | #00B140 |
| blue ground board | entrance of the EXIT corridor arch (right side) | 11.5 x 1 ft | #0000FF |
| arch boards (green / blue) | on the arches | 11.5 x 1.5 ft | - (rejected by the size check) |

All boards have a 1-inch white border. The corridor walls are 8 ft high and 22 ft long, placed 11.5 ft apart.

## Folder

```
final_aerothon/
  run_mission.py              THE MISSION (run this)
  README.md
  config/
    mission_config.json       ALL mission settings, one section per part (see below)
    fields.json               field profiles old / small / test (SkyScan corners)
  drone_config.json           MAVLink link ("drone") and payload spool ("spool")
  weights.pt, best.pt         YOLO models: AprilTag board (weights.pt, used), QR (best.pt)
  tag_matcher.py              AprilTag target: decoder, reference ID, same-ID votes (target "apriltag")
  a8mini_calib.json           camera calibration (1920x1080)
  qr_pnp_align.py             mission base (loop, GO, recording, display) - copy, hard limits 12 m / 1.5 m/s
  final_qr_mission.py         QR registration / matching vision, payload helpers
  qr_lane_mission.py          QR on the lanes (locate / register / match, reject, return)
  qr_hybrid_matcher_fast.py   QR module-grid + SIFT matcher
  green_banner_side.py        ground-board detector (size in metres + white border), gimbal yaw / pitch keeper
  drone_control.py, set_mode.py, spool_servo.py, gimbal_control.py, camera_stream.py, banner_detector.py,
  green_banner_align.py       link (mission upload, AUTO), spool, gimbal, video (camera_stream.py: PyAV, FFmpeg
                              defaults), helpers
  skyscan/                    config.py (defaults), path_planner.py (field + lanes), redzone.py (red-zone
                              detector + zone map), geo_utils.py, camera.py, calibration/
  logs/                       per run: .log, per-tick .csv, raw + overlay .mp4, reference QR
  plan/                       written by --plan-only: mission.waypoints, fence*.waypoints, waypoints.csv
```

## How to run

```powershell
conda activate gpu
cd "D:\F Drive\Aerothon-\final_aerothon"
```

| Step | Command | What to check |
|---|---|---|
| 1. Field + waypoints | `python run_mission.py --plan-only` | `PLAN CHECK: PASSED`, number of lanes, files in `plan/` (load `plan/mission.waypoints` in Mission Planner to see it) |
| 2. Target camera | `python run_mission.py --camera-test qr` | Camera straight down, every tag outlined green with its **ID**, `height` = your height (AprilTag mode; amber = YOLO box without a readable ID) |
| 3. Banner camera (only with a corridor `"enabled": false`) | `python run_mission.py --camera-test green` (and `blue`) | Picture looks **straight ahead, 45 deg down**; the board is outlined with ~3.45 x 0.25 m |
| 4. Spool | `python spool_servo.py --test` | The servo follows the PWM |
| 5. Lidar | Mission Planner, Ctrl+F -> Proximity | walls / objects shown at the right distance and direction |
| 6. Dry run | `python run_mission.py` | Loads everything with the real camera; the drone is simulated. Log shows `target: AprilTag 36h11 ...`, `reference point ...: ... m from the take-off point`, `green corridor: 3 waypoints, 9.8 m ...`, `blue corridor: 3 waypoints, 10.8 m ...` and the corridor item numbers. Type GO |
| 7. Real flight | `python run_mission.py --fly` | RC throttle **DOWN** at GO, **CENTRE** after take-off |

Start it early: it loads YOLO, the camera, the gimbal, the link, GPS, the spool, the field and the corridors once,
uploads the mission (lanes + corridors) to the Pixhawk, then waits:
`>>> READY. Type GO to ARM AND FLY (--fly), Q to quit:`.
- GO re-checks: RC throttle down, not armed, telemetry, GPS, camera, vision, gimbal, the take-off point within
  `max_start_dist_m` (100 m) of the selected field, and the mission on the Pixhawk (uploaded again if Mission Planner
  wrote another one meanwhile).
- **The selected field, the reference point and the corridors must be at the same place** (`competition`, 13.17 N,
  77.53 E). Otherwise pre-flight stops ("... is ... m from the take-off point", limit 300 m).
- Recording starts as soon as the camera is open.

## Settings (`config/mission_config.json`)

| Section | Main keys (default) |
|---|---|
| `mission` | **`corridors` false** (true = green / blue corridors), `alt` 5 (take-off), `start_hover_s` 3, `normal_speed` 1.0, `climb_speed` 0.7, `max_frame_age` 0.3, `max_result_age` 1.0, `camera`, `display` |
| `start` | `require_throttle_low` true, `throttle_channel` 3, `throttle_low_max_pwm` 1150, `max_start_dist_m` 100 |
| `gimbal` | `siyi_yaw_positive_left` false, `gimbal_switch_timeout_s` 10 (then carries on) |
| `reference` | **`ref_latlon` []** (no GPS point: the reference is taken `ref_dist_m` along the nose; [lat, lon] = fly to that point instead), `ref_dist_m` 1.0, `ref_settle_s` 1, `register_timeout_s` 20, `exclude_radius_m` 1.5 |
| `green_corridor` / `blue_corridor` | **`enabled` true**, `waypoints`, `start_latlon` [], `entry_before_m` 0 (descend at WP1), `alt_m` 1.6, `speed` 0.7, `wp_radius_m` 2.25, `descend_speed` 0.3, `exit_extra_m` 1.0, `timeout_s` 120, `align` **false**, `look_start_m` 8, `look_alt_m` 0, `look_timeout_s` 10, `max_shift_m` 2, `board_offset_m` 0 (see "The corridors") |
| `green_banner` / `blue_banner` | **blue now: `search_alt_m` 6.5, `pass_alt` 1.6, `forward_speed` 0.7, `start_latlon` [13.170650, 77.533062], `heading_deg` 134.7, `pass_auto` true, `pass_wps` 2, `pass_end_latlon` [], `forward_dist_m` 7, `pass_max_m` 25, `pass_timeout_s` 90.** Used with a corridor `"enabled": false`: colour (green H 60-82, blue H 100-135), `look_left_deg` 0, `gimbal_pitch_deg` -45, `shift_dist_m` 1.0 + `shift_left_deg` 45, `search_alt_m` 5, `search_dist_m` 3.5, `align_tol_m` 0.10, `pass_alt` 2, `forward_dist_m` 7, `forward_speed` 1.0 |
| `zigzag` | **`field` "competition"** (competition / old / small / test, see `fields.json`), **`lane_start_edge` "3"** + `lane_start_corner` "LEFT" (lanes east-west, see "Fields"; "point1" = along the long side), **`lane_count` 3** (0 = as few as the camera allows), `search_alt_m` 10, `lane_speed` 1.5, `fence_buffer_m` 3, `lane_overlap` 0.25, `corner4_inset_m` 3 (corner 4: only without the blue corridor) |
| `red_zone` | `red_enabled` true, `red_zone_profile` "competition" (10 ft) or "test5ft", `red_stop_before_m` 0.75, `red_dash_speed` 4.5 (max 5), `red_clear_after_m` 1.0, `red_decel` 2.0, `red_every` 2 |
| `qr` | `qr_size_m` 1.0, `vision_max_boxes` 3, `batch_reject_grid` 0.70, `batch_reject_min_frames` 5, `batch_reject_frac` 0.8, `align_radius_m` 0.25, `align_results` 10, `align_lost_s` 3, `approach_timeout_s` 20, `check_s` 4, `reject_radius_m` 1.5, `max_checks` 10 |
| `drop` | `drop_alt_m` 5, `drop_descend_speed` 0.4, `drop_hold_s` 2. Spool times in `drone_config.json`, section `spool`: **`lower_time_s` 80, `settle_s` 5, `raise_time_s` 50**, `max_run_s` 90 (longest single spin, max 120): the drone hovers about 2 min 15 s at 5 m for the drop |

A key starting with `_` (e.g. `"_readme"`) is a note and is ignored. Any other unknown key stops the script.

Hard limits in the code:
- horizontal speed 1.5 m/s everywhere, except the red-zone dash: 5 m/s;
- climb at most 1 m/s, descent at most 0.5 m/s;
- at most 12 m altitude.

## Mission on the Pixhawk (AUTO)

**The upload replaces the mission on the Pixhawk.** `run_mission.py` writes it during pre-flight, before GO:

| Item | What |
|---|---|
| 0 | home (placeholder, ArduPilot fills it in) |
| 1 | `DO_CHANGE_SPEED` `lane_speed` (1.5 m/s) |
| 2 .. | one waypoint per lane point (lane 1 start, lane 1 end, lane 2 start, ...) at `search_alt_m` (10 m) |
| next | `NAV_LOITER_UNLIM` at the last lane point (10 m): holds there |
| next | green corridor WP1 .. WP3 at `alt_m` (1.6 m) |
| next | `NAV_LOITER_UNLIM` at green WP3 (1.6 m) |
| next | blue corridor WP1 .. WP3 at 1.6 m |
| next | `NAV_LOITER_UNLIM` at blue WP3 (1.6 m) |

Each segment ends with a `NAV_LOITER_UNLIM`, so AUTO holds at the end of a segment and never flies on into the next
one (for example from the 10 m lanes down into a 1.6 m corridor) before the script has switched to GUIDED. The log
prints the item numbers (`... green corridor items 15..19; blue corridor items 21..25`).

- **At GO:** the script reads back the number of mission items. If someone wrote another mission meanwhile (Mission
  Planner), it uploads it again. Mission Planner shows it after the upload ("Read WPs").
- **Each AUTO start** (a corridor or the lanes): the script sets the current item to the first waypoint of that
  segment, switches to **AUTO** and sends `DO_CHANGE_SPEED` (corridor 0.7 m/s, lanes 1.5 m/s). ArduPilot goes back to
  `WPNAV_SPEED` each time AUTO is entered, so the speed is sent after every switch.
- **In AUTO the script never sends velocity commands.** On the lanes it only watches: QR, red zone, picture lost, last
  lane waypoint reached. In a corridor it only watches for the end. Each of these switches to **GUIDED** first (the
  Pixhawk brakes and holds).
- **Back to AUTO on the lanes:** after a wrong QR, the red-zone dash or the picture coming back, at the same lane
  waypoint (or at the next one, if the dash already passed it).
- **Right QR:** the drop happens in GUIDED. Then the drone climbs back to 10 m and flies straight to the blue
  corridor. The remaining lanes are skipped.
- **Last lane waypoint reached:** the blue corridor.
- **AUTO refused by the Pixhawk** (no mission, or a mode check fails): the error is logged and the rest (lanes and
  corridors) is flown in GUIDED through the same waypoints.
- **Ctrl-C or an error during AUTO:** the script switches to GUIDED and hovers.
- **Pilot:** switching mode on the RC during AUTO stops the script, as in GUIDED.

ArduPilot parameters to check:
- `WPNAV_RADIUS` 200 .. 250 (cm): the corridor waypoint radius (see "The corridors").
- `MIS_RESTART` should be 0 (resume). The script sets the current item again after every switch to AUTO anyway.
- `WP_YAW_BEHAVIOR`: by default the nose turns to the next waypoint: along the corridor (wanted), and a 90 deg turn on
  each lane connector. Every position uses the heading reported with the frame. The camera counts as straight down
  only while the gimbal yaw is within 5 deg (`gimbal_tol_deg`): if the turns make the lanes stop and restart, set
  `WP_YAW_BEHAVIOR` 0 (keep the heading).
- `WPNAV_ACCEL`: how quickly AUTO reaches its speed and stops at the lane ends.

## Several QRs in view

**Every frame:**
- **Detection:** the 3 most confident QR boxes (`vision_max_boxes`) get corners and a ground position.
- **Exclusion:** the reference QR and every QR already marked wrong are dropped by their ground point (1.5 m).
- **Matching:** the rest are matched against the reference together. A frame counts as a match only if:
  - the best QR agrees on >= 90 % of its data modules;
  - it beats the second-best QR in the frame by >= 0.10;
  - SIFT does not veto it.

  4 matching frames of the last 6 confirm it.

**Decisions:**

| Situation | Decision |
|---|---|
| Several QRs seen on the lane | The **nearest** one is stopped for and checked for 4 s |
| The right QR anywhere in view (during a check, or already on the lane) | Centre on **that** QR and drop |
| The checked QR is wrong | It is marked wrong, plus every **other** QR the same check read clearly as wrong (batch reject, below); back to AUTO |
| A QR the check could not judge | It keeps its own stop later |
| Two identical QRs in one frame | Not confirmed until one leaves the picture (margin rule) |
| 10 checks done (`max_checks`) | No more checks, lanes only |

**Batch reject.** Another QR in view during a check (not the checked one) is also marked wrong when all of these
hold over the 4 s:
- it was read clearly in at least `batch_reject_min_frames` (5) frames. Clearly means:
  - its fixed patterns were readable;
  - it is at least 1.8 px per module in the picture (an 0.8 m QR at 10 m is about 2.0);
  - its pose height is plausible;
- it scored below `batch_reject_grid` (**0.70**) in at least `batch_reject_frac` (80 %) of those frames;
- it never scored >= 0.90 (the match threshold) in any frame.

A wrong QR scores about 0.5 and the right one about 1.0, so the right QR is not rejected by mistake. Each QR rejected
this way saves one stop (about 10-15 s). The log names every QR rejected this way and every QR that could not be
judged.

## Vision speed (changed after the flight of 2026-10-29)

That flight flew the lane well (vision 40-60 ms) until a QR came into view. Then:
- one vision pass took 0.25-2.5 s;
- the camera decoder, a thread in the same Python process, got the CPU back late: 25 fps dropped to 3 fps. The
  recorded video still looked smooth, because it writes every decoded frame at a fixed 25 fps: late frames are
  hidden;
- every result older than 0.6 s stopped the drone (stop-and-go), APPROACH timed out and rejected the right QR, and
  ALIGN crawled.

Now:
- **Corners once per box.** QR corners (`get_quad`) are found once per box per frame, not twice.
- **Fewer boxes and less red-zone work.** At most `vision_max_boxes` (3) boxes per frame. The red-zone detector runs
  on every `red_every`-th (2nd) frame, and only on the lanes and routes at 10 m.
- **Faster thread switching.** Python switches threads every 1 ms instead of 5 ms, so the decoder is not held up.
- **Ground positions from the frame.** QR positions use the drone position when the frame was processed, so a late
  result still gives the right ground point at 1.5 m/s.
- **Centring flies to the QR's ground point.** Each sighting refines that point. A missed or slow result no longer
  stops the drone; the QR counts as lost only after `align_lost_s` (3 s) without a sighting.
- **An APPROACH timeout leads to a check, not a reject.** The QR is checked from where the drone is.
- **Slow passes are logged.** A pass slower than 300 ms is logged with the time per step, for example `vision slow
  420 ms: yolo 30, corners 150 (3+0 excl), match 220, red 15 ms`.

The video stream itself is unchanged (finalone `camera_stream.py`, main format).

## The red-zone dash

- The SkyScan red-zone detector (`skyscan/redzone.py`) runs on every 2nd frame at 10 m and fills a map of confirmed
  zones. Each zone needs 3 frames in a row; partial views are fitted to a 10 ft square.
- When the current leg (a lane, or the flight to the blue corridor) passes through a zone (red + white border) within
  `red_lookahead_m`:
  1. the drone flies to `red_stop_before_m` (0.75 m) before it;
  2. it dashes along the leg at `red_dash_speed` (4.5 m/s), slowing down over the last metres (`red_decel`
     2 m/s²) so it stops `red_clear_after_m` (1 m) past the zone;
  3. it carries on (lanes: AUTO again at 1.5 m/s).
- About 5 m (3 m zone + margins) at up to 4.5 m/s takes roughly 2-3 s, inside the 3-5 s allowed.
- No QR matching during the dash, and the dash is never stopped for a lost picture.
- At 4.5 m/s the drone tilts a lot. Check in SITL / a test field that the copter reaches that speed and stops cleanly
  (WPNAV_ACCEL / ANGLE_MAX).

## Ground-board alignment (only with a corridor `"enabled": false`)

The old way through a corridor, kept as the alternative (`green_banner` / `blue_banner`):
- **Green:** camera straight ahead, 45 deg down; 1 m diagonally forward-left, then 3.5 m forward looking for the green
  ground board (colour, rectangle, size 3.45 x 0.25 m on the ground, white border) -> found: slide sideways until the
  board is ahead of the nose -> straight down to 2 m -> 7 m forward -> climb to 10 m. Not found / not aligned: at 5 m
  straight to the start of lane 1.
- **Blue:** after the lanes or the drop: end of the final lane, fence corner 4 (3 m inside), down to 5 m, nose back to
  the take-off heading, then the same search / alignment / 7 m. Not found / not aligned: RTL at once.
- If the gimbal settles a few degrees off the target (it reported 38.9 for 45), the board is projected with the
  angles it reports.
- Note: the 7 m forward are measured from where the drone stopped (the board was confirmed 1.7-12 m ahead), not from
  the board.

## Fields (`config/fields.json`)

| Field | Size | Note |
|---|---|---|
| `competition` | about 24 x 17 m (not rectangular) | **selected**. Management fence, in this order: 1 13.1704983, 77.5330067 / 2 13.1705532, 77.5328524 / 3 13.1707569, 77.5329316 / 4 13.1707047, 77.5330657. HOME_LAT/LON = the reference QR point. Lanes **east-west** (`lane_start_edge` "3" = edge corner 4 -> corner 1, the east side; heading 285.6 / 105.6 deg, the fence is turned ~20 deg): `lane_count` 3: with `fence_buffer_m` 3 at 10 m: 3 lanes, 5.3 m apart, 100 % coverage (the camera alone needs 2). Lane 1 = the south lane, starts at the east side near corner 1, flies west; lane 2 back east; lane 3 (north) west, ends at the west side about 13 m from blue WP1 |
| `old` | 40 x 30 m | near 11.08 N, 76.99 E |
| `test` | 40 x 30 m | |
| `small` | as typed | its corners make a field only about 12 x 5.5 m: with `fence_buffer_m` 3 nothing is left. The plan check fails with "FENCE_BUFFER_M = 3.0 m leaves nothing of the field". Fix the corners before using it |

Corner order, seen from HOME looking into the field: 1 near-left, 2 far-left, 3 far-right, 4 near-right; lane 1 starts
at corner 1. Select a profile with `"field"` in the `zigzag` section.

The corridors lie partly OUTSIDE this fence (green WP1 about 9 m outside, blue WP3 about 10 m outside; the reference
point about 11 m outside). The script's fence is only used for the lanes. **A geofence on the flight controller
(`FENCE_ENABLE`, polygon) must include the take-off point, the reference point and both corridors**, or it will
trigger.

With `old` / `test` at 10 m: 3 lanes, 7.43 m apart, 100 % coverage. With `competition` (east-west, `lane_count` 3): 3 lanes, 5.3 m apart.

## Tested

**Not flown, not run with the real camera / YOLO / gimbal yet.**

Management points (latest change: 3-point corridors, `competition` fence, reference QR point) - checked only:
- `run_mission.py` compiles; `mission_config.json` loads with no errors (`ref_latlon`, field `competition`, both corridors);
- `--plan-only` on `competition`, lanes east-west, `lane_count` 3: PASSED, 3 lanes 5.3 m apart, 100 % coverage. It warns "stopping budget ... margin
  left -0.45 m: TOO SMALL" (red-zone stop at 1.5 m/s, 10 m): fly the lanes slower (e.g. `lane_speed` 1.2) or accept it;
- corridor lengths / exits computed (tables above).

Corridors by GPS waypoints - checked only:
- `run_mission.py` and `drone_control.py` compile; `mission_config.json` loads; the corridor settings pass their checks;
- the drone descends at WP1 itself (entry_before_m 0), the exit points come out 1 m past WP3 (tables above);
- the minimal alignment maths with simulated board positions: board 0.8 m right -> corridor moved 0.80 m, 1.5 m
  left -> 1.50 m, 3 m -> not trusted (max 2 m), waypoints as typed; the offset along the corridor is not applied;
- the mission layout (lanes, loiter, green, loiter, blue, loiter) and its item numbers.

**Not yet run with the corridors:** the dry run, SITL and a flight. Run the dry run (step 6 above) with the
competition field selected, then test one corridor on its own with the lidar avoidance before the full mission.

Checked before the corridor change (board alignment, lanes, QR, dash):
- `--plan-only`: `old` and `test` PASSED (3 lanes, 100 % coverage). `small` fails, as explained above.
- The whole mission against a simulated drone with simulated detections on the `old` field (board alignment, wrong QR
  rejected, red-zone dash, right QR dropped, RTL), also with no banners and no right QR.
- The banner detector (from `green_banner_side.py`): 10/10 synthetic cases, including the arch board rejected.
- Lanes in AUTO with the simulated drone: AUTO -> GUIDED for a wrong QR and the dash and back; AUTO refused -> GUIDED
  lanes; picture lost in AUTO -> GUIDED hover -> AUTO again.
- The mission protocol (`drone_control.py`) against a fake ArduPilot over UDP: upload (including a lost request),
  Mission Planner's traffic ignored, item count read back, current item set, `DO_CHANGE_SPEED`.
- Still to do: SITL with AUTO (`MIS_RESTART`, speed after each switch, the corridors), `--camera-test` with the real
  gimbal, a dry run, SITL for the dash speed, then the flight.
