# SkyScan: open-surface search with red-zone avoidance

Team VaanYukthi, SAE AeroTHON 2026, Mission 2 "SkyScan".

The drone flies a zigzag (boustrophedon) over the 40 m × 30 m delivery area in GUIDED mode. A downward-facing SIYI A8 mini looks for the one 10 ft red banner. When the banner blocks the path, the drone stops, steps around it with the safety margin, and returns to the line it was searching. It finishes at a safe exit point and switches to RTL.

```
skyscan_mission/
  config.py        the ONLY file you edit (validated on import, units in every name)
  calibration/     a8mini_calib.json + K.npy, dist.npy, img_size.npy, rms.npy, mean_err.npy
  geo_utils.py     LOCAL (x North, y West) <-> ENU <-> lat/lon, polygon maths, shortest-path routing
  camera.py        calibration, undistortion, pixel -> ground, footprint, pose buffer, synthetic camera
  redzone.py       #FF0000 detector, known-size square fitting, zone map, keep-out polygon
  path_planner.py  lanes and the whole plan in metres, re-planning from a saved path state, output files
  avoidance.py     the flowchart as an explicit state machine
  fly_mission.py   MAVLink + safety layer, ties everything together
  sim_test.py      synthetic-camera harness, edge cases, grid, fake ArduCopter over MAVLink
  output/          plan.png, waypoints.csv, mission.waypoints, fence.waypoints, logs, test figures
```

Requirements: Python 3 with `numpy`, `opencv-python`, `pymavlink` and `matplotlib`. Nothing else is needed (no shapely).

```powershell
conda activate <env>        # or plain Python
pip install numpy opencv-python pymavlink matplotlib
cd skyscan_mission
```

## How to run

| Step | Command | What it does |
|---|---|---|
| 1. Plan | `python path_planner.py` | Prints the plan in metres: waypoints, length, time, coverage, stopping budget. Writes `output/plan.png`, `waypoints.csv`, `mission.waypoints` and `fence.waypoints`. Exits with an error if a lane is outside the fence or coverage is below 95 %. |
| 2. Dry run | `python fly_mission.py --dry-run` | Same as step 1. Also shows the plan re-planned around `KNOWN_RED_ZONES` (`plan_known_zones.png`). Never connects to or arms the drone. |
| 3. Tests | `python sim_test.py` | Unit tests, 33 edge cases, a grid of 49 zone positions, and 7 fake-MAVLink flights. About 15 min. Results are printed and saved under `output/`. |
| 4. SITL | `python fly_mission.py --sim-camera --yes` | Flies in SITL (`tcp:127.0.0.1:5763`) using synthetic frames from `KNOWN_RED_ZONES`. Start SITL at HOME. |
| 4b. No SITL | `python sim_test.py --fake-vehicle`, then step 4 in a second window | Uses the built-in fake ArduCopter instead of SITL. |
| 4c. Camera | `python fly_mission.py --camera-test` | Points the gimbal down (`GIMBAL_PITCH_DEG`), shows the live picture with the detector overlay and the gimbal angle. Never connects to the drone. `--no-gimbal` leaves the gimbal where it is. |
| 4d. Video delay | `python fly_mission.py --latency-test` | Swings the gimbal 20° six times and times when the picture moves. Put the result in `VIDEO_LATENCY_S`. Point the camera at something with texture. Never connects to the drone. |
| 5. Real drone | Set `CONNECTION_STRING = "udpin:0.0.0.0:14551"` (Mission Planner forwarding), then run `python fly_mission.py` (add `--show` for the live overlay) | Runs the pre-flight checks, then waits until you type GO. |
| 6. After the flight | `python fly_mission.py --plot-log output/flight_log.csv` | Overlays the flown track on the plan (`plan_with_track.png`). |

### Fence corner order

Type the corners in this order. `FENCE_LOCAL_M` and `FENCE` in `config.py` use it, and `output/fence.waypoints` is written in the same order:

```
   2 ---------- 3        1 = start edge, LEFT corner (lane 1 starts here and flies 1 -> 2)
   |   field    |        2 = far edge, left
   |            |        3 = far edge, right
   1 ---------- 4        4 = start edge, right
        HOME
```

**Lane 1 always starts at point 1** (`START_EDGE = "point1"`, the default). The lanes run along the long side, starting on the short edge that touches point 1, and step away from point 1. Where HOME is does not matter. Lane 1 starts 3 m in from the start edge (`FENCE_BUFFER_M`) and about 7.5 m in from the side, so the camera's view still reaches the fence. The other corners only need to go round the field in order without crossing; checked with every corner as point 1, in both directions, and with HOME on either side (16/16). `START_EDGE = "auto"` instead starts on the short edge nearest HOME at `START_CORNER`.

### Viewing the plan in Mission Planner

| What | Where in Mission Planner | File |
|---|---|---|
| Mission | PLAN, then Load WP File | `output/mission.waypoints` |
| Field fence (view only) | PLAN dropdown: Fence, then Load | `output/fence.waypoints` (F1–F4 also appear on `plan.png`) |
| ArduPilot backstop fence (to upload and enable) | PLAN dropdown: Fence, then Load, then Write | `output/fence_backstop.waypoints` |

The mission file is for viewing and backup only. The script flies the mission itself in GUIDED.

The backstop fence is one polygon around HOME plus the field, with 5 m to spare. Do **not** upload and enable the field-only fence: HOME is outside the field, so it would breach at take-off.

### Testing in Mission Planner (SITL) before the real flight

1. **Start SITL at HOME.**
   - In Mission Planner, go to PLAN and set Home Location to `HOME_LAT/HOME_LON`.
   - Open the SIMULATION tab and choose Multirotor; it starts ArduCopter SITL.
   - Check the drone appears at HOME on the map.
   - If it starts somewhere else, run SITL from the command line with `-O 11.07917486,76.98810920,0,0`.
2. **Load the plan files** as in the table above: the field fence, the mission, and the backstop fence. Check that F1–F4 sit as in the diagram and that the lanes lie inside the field.
3. **Check the fence itself.**
   - In SITL, enable the backstop fence: `FENCE_ENABLE = 1`, `FENCE_TYPE = 7`, `FENCE_ACTION = 1`.
   - Fly by hand in POSHOLD past the polygon. ArduCopter must switch to RTL.
   - Then fly the mission (next step) and confirm it never triggers.
4. **Fly the script against SITL.**
   - Run `python fly_mission.py --sim-camera --yes`. It connects to `tcp:127.0.0.1:5763`, the spare SITL port next to Mission Planner's 5760.
   - Watch the drone in Mission Planner. It should take off, fly the lanes, stop at the synthetic red zone in `KNOWN_RED_ZONES`, bypass it, finish the last lane and RTL.
5. **Test pilot takeover.** During a run, switch the mode to POSHOLD in Mission Planner (Actions tab). The script must print `PILOT TOOK OVER` and stop sending.
6. **Check the track.** Run `python fly_mission.py --plot-log output/flight_log.csv`.
7. **Real drone.** Only after steps 1–6 pass:
   - Set `CONNECTION_STRING = "udpin:0.0.0.0:14551"` and enable Mission Planner forwarding: Ctrl+F, then MAVLink, then UDP Outbound 127.0.0.1:14551.
   - Run without `--sim-camera`.

### ArduPilot parameters to set before flight

Set these in Mission Planner: CONFIG, then Full Parameter List. The script never writes parameters; it only reads them and checks them before flight.

| Parameter | Value | Why |
|---|---|---|
| `FS_THR_ENABLE` | 1 (RTL) | RC failsafe. The script refuses to fly if this is 0. |
| `FS_GCS_ENABLE` / `FS_GCS_TIMEOUT` | 1 (RTL) / 5 | Laptop link lost: RTL. The script sends a heartbeat every second. |
| `BATT_MONITOR` | your power module, e.g. 4 | Battery voltage for the failsafe (the script only logs it). |
| `BATT_LOW_VOLT` / `BATT_FS_LOW_ACT` | 14.0 (4S) / 2 (RTL) | Low battery: RTL. This is the ONLY battery protection: the script has no battery check and refuses to fly if `BATT_FS_LOW_ACT` is 0. When the FC switches to RTL the script sees the mode change and stops commanding. |
| `BATT_CRT_VOLT` / `BATT_FS_CRT_ACT` | 13.2 / 1 (LAND) | Critical battery: land. |
| `FS_EKF_ACTION` | 1 (LAND) | Bad position estimate. |
| `RTL_ALT` | your choice | RTL climb height. Not checked by the script; pre-flight only prints it. Keep it above the trees / obstacles between the field and HOME. |
| `RTL_SPEED` | 150 (1.5 m/s) | Keeps the RTL leg inside 1.0–1.5 m/s. 0 means `WPNAV_SPEED`, which defaults to 5 m/s. |
| `FENCE_ENABLE`, `FENCE_TYPE`, `FENCE_ACTION`, `FENCE_ALT_MAX`, `FENCE_RADIUS`, `FENCE_MARGIN` | 1, 7, 1 (RTL), 25, 80, 2 | Backstop fence. Upload `fence_backstop.waypoints` as the polygon. |
| `ARMING_CHECK` | 1 (all) | Keep all pre-arm checks on. |
| `GUID_TIMEOUT` | 3 (default) | The drone stops if velocity commands stop. |
| RC flight modes | include POSHOLD and RTL | Lets the pilot take over with one switch. An abort or Ctrl+C switches to `HOLD_MODE` = POSHOLD (config.py), the same mode. |
| `SERIALx_PROTOCOL` / `SERIALx_BAUD` for the HM30 port | 2 (MAVLink2) / the HM30's baud rate | Telemetry over the HM30. |

### Real-flight checklist

1. The script points the gimbal itself (`GIMBAL_CONTROL = "siyi"`): follow mode, yaw 0, pitch `GIMBAL_PITCH_DEG` = −90. Pre-flight FAILS if the measured angle is more than `GIMBAL_TOL_DEG` = 5° off. Close the SIYI app so it does not move the gimbal.
2. Run `python fly_mission.py --camera-test` on the ground. Hold the red banner under the camera (or the 1:10 model with `--cam-height 10`) and confirm the overlay shows it as `full`.
3. Run `python fly_mission.py --latency-test` and set `VIDEO_LATENCY_S` to its result (bench: 0.30–0.33 s). Re-check the plan afterwards: a longer delay means a longer stopping distance.
4. Check the stopping-budget line in the plan printout (see Assumption 4). Detection must run at 15 fps or faster. If it doesn't, fly slower or higher.
5. Mission Planner can stay connected. The script uses GCS id 254 and Mission Planner uses 255.

## How avoidance works (`avoidance.py`)

| Flowchart step | State | What the code does |
|---|---|---|
| 1–2. Follow the zigzag, capture a frame, detect, go to the next waypoint | `FOLLOW` | The detector runs on every frame on every leg: transit, lanes, lane changes and exit. Velocity commands go out at 10 Hz with the yaw held. |
| 3. Detected: stop/hover and save the path state | `STOPPING` | Sends zero velocity until groundspeed is below 0.3 m/s. Saves the lane, the interrupted point, the lane direction and the sweep direction. |
| 4. Zone left/centre/right, choose the shift | `DECIDE` | Uses the zone centre's lateral offset from the lane line, in metres. A zone on the RIGHT gives a LEFT bypass (vy = −`AVOID_VY_MS`). A zone on the LEFT gives a RIGHT bypass (vy = +`AVOID_VY_MS`). For a CENTRE zone, an L->R sweep goes LEFT and an R->L sweep goes RIGHT. |
| 5. Would the shift cross the geofence? | `DECIDE` | If the detour line leaves the inset fence, the other side is used. If neither side fits, the blocked part is skipped (see Assumption 12). |
| 6. Send the avoidance command | `BACKUP` (if needed), then `SHIFT` | Moves sideways at `AVOID_VY_MS`. The distance is the keep-out polygon's lateral extent plus `DETOUR_EXTRA_M`, and position feedback ends the move (not a timer). |
| 7. Move parallel and re-check the fence | `PARALLEL` | If the zone map grows, the drone shifts further out. If that side no longer fits, it retreats along its own track and repeats from step 5. |
| 8. Red zone cleared? | `PARALLEL` | Cleared only when the drone is past the keep-out by `CLEAR_EXTRA_M` along the lane **and** no red is seen ahead. A "not seen" frame on its own (for example glare) never counts as cleared. |
| 9. Return to the saved line and continue | `RETURN`, then re-plan | The rest of the mission is re-planned around the zone map in metres. Later lanes and the exit leg get pre-planned detours and are flown without another stop. |

The detector (`redzone.py`) works on each frame as follows:

1. Undistort the image and apply two HSV bands, because red wraps around hue 0 in OpenCV. Then clean up with morphology and find contours.
2. Project each contour vertex to the ground. The ray goes through the drone's yaw (and roll/pitch if the gimbal is not stabilised) and is intersected with the ground at the current height. The pose used is the buffered one nearest the frame's capture time.
3. Test each blob's area, solidity and aspect ratio against a 3.048 m square. Blobs touching the image edge are kept but marked partial.
4. Fit a square of the known size so its unseen part lies beyond the image edge. A candidate becomes a zone after `CONFIRM_FRAMES` consecutive frames.

## Test results (`python sim_test.py`, run on this PC)

The full log is saved in `output/sim_test_results.txt`.

Overall result: **ALL TESTS PASSED** (exit code 0).

### Unit tests

The pixel -> ground tests render a 1920x1080 frame through the real calibration, including lens distortion, then run the detector on it. The abort-rule tests check that the controller switches to LOITER when it should.

```
== pixel -> ground unit tests (1920x1080, real calibration incl. distortion) ==
  test                             result           centre err m corner err m
  nadir centre                     full OK                 0.003        0.003
  offset + rotated 25              full OK                 0.008        0.016
  yaw 30 deg                       partial OK              0.007        0.009
  12 m AGL corner of image         partial OK              0.049        0.061
  tilt r5 p-4, unstabilised        full OK                 0.003        0.006
  8 m AGL                          full OK                 0.003        0.007
  partial: top edge                partial OK              0.004        0.006
  partial: right edge              partial OK              0.007        0.007
  partial: 45 deg corner           partial OK              0.009        0.012
  pose buffer closest-in-time      OK                      0.000        0.000
  abort: too close to the zone     LOITER OK               0.000        0.000
  abort: beyond max distance       LOITER OK               0.000        0.000
  abort: above max altitude        LOITER OK               0.000        0.000
  abort: waypoint timeout          LOITER OK               0.000        0.000
UNIT TESTS: PASSED
```

### Edge cases (headless: synthetic camera + drone model + full state machine)

Columns:

- **side**: the bypass actually flown. `(pre)` means a pre-planned detour with no stop. `ROUTE` means a non-lane leg was re-routed. `SKIP` means neither side fitted.
- **clear_m**: the closest the true track came to the true red zone plus its border.
- **fence_m**: the smallest distance to the fence while searching.
- **cov_%**: the share of observable QR positions that were seen. **raw_%** is the same over the whole field.

```
case                             result   side           stops  clear_m  fence_m  cov_%  raw_%  blocked  time_s  checks
  lane1_centre                     RTL      RIGHT              1     3.50     2.69   98.3   98.3        -   161.1  PASS
  last_lane_centre                 RTL      LEFT(pre)          0     3.31     2.69   98.8   98.8        -   163.8  PASS
  start_of_first_lane              RTL      ROUTE,ROUTE        2     3.03     2.99   99.5   99.0      [1]   153.9  PASS
  first_lane_start_sliver          RTL      ROUTE,ROUTE,RO     3     3.09     2.99  100.0  100.0      [1]   152.0  PASS
  lane1_end                        RTL      RIGHT,RIGHT(pr     1     3.50     2.69   99.1   97.9      [1]   176.4  PASS
  lane_turn_north                  RTL      LEFT,LEFT(pre)     1     3.12     2.69   99.9   99.9   [1, 2]   168.0  PASS
  lane_turn_south                  RTL      LEFT(pre)          0     3.16     2.69   99.1   99.1   [2, 3]   153.8  PASS
  near_west_fence                  RTL      RIGHT              1     3.51     2.69   99.9   99.9        -   153.1  PASS
  near_east_fence                  RTL      LEFT               1     3.53     2.69   99.9   99.9        -   153.2  PASS
  neither_side_fits                RTL      SKIP               1     3.96     2.67   48.1   47.1      [1]    38.9  PASS
  straddle_lanes_1_2               RTL      LEFT,RIGHT(pre     1     3.51     2.69  100.0  100.0        -   159.9  PASS
  straddle_lanes_2_3               RTL      LEFT,RIGHT(pre     1     3.23     2.69  100.0  100.0        -   163.8  PASS
  partly_outside_west              RTL      -                  0     6.30     2.69  100.0  100.0        -   148.6  PASS
  partly_outside_north             RTL      -                  0     3.16     2.69  100.0  100.0      [2]   146.8  PASS
  under_exit_rtl_line              RTL      LEFT(pre)          0     3.08     2.69  100.0  100.0      [2]   160.1  PASS
  corner_first_sight_45            RTL      LEFT               1     3.19     2.69  100.0  100.0        -   158.7  PASS
  false_red_objects                RTL      RIGHT(pre)         0     3.07     2.69  100.0  100.0        -   159.2  PASS
  glare_mid_bypass                 RTL      RIGHT              1     3.50     2.69   98.3   98.3        -   161.1  PASS
  detour_toward_unsearched_lane    RTL      LEFT,RIGHT(pre     1     3.35     2.69  100.0  100.0        -   159.3  PASS
  detection_during_detour          RTL      RIGHT              1     3.62     2.69   97.4   97.4        -   162.6  PASS
  false_square_tarp_near_zone      RTL      RIGHT,RIGHT(pr     1     3.62     1.93   90.1   90.1        -   196.8  PASS
  shadow_red                       RTL      LEFT(pre)          0     3.10     2.69  100.0  100.0        -   163.1  PASS
  sunlit_washed_red                RTL      LEFT(pre)          0     3.18     2.69  100.0  100.0        -   163.1  PASS
  gps_drift_0p5m                   RTL      LEFT               1     3.54     2.66   99.9   99.9        -   158.4  PASS
  tilted_unstabilised_gimbal       RTL      RIGHT(pre)         0     3.11     2.69  100.0  100.0        -   160.2  PASS
  sweep_R_to_L_centre              RTL      RIGHT(pre)         0     3.21     2.69  100.0  100.0        -   162.9  PASS
  field_rotated_30deg              RTL      LEFT(pre)          0     3.20     2.69  100.0  100.0        -   162.9  PASS
  camera_dropout_3s                RTL      LEFT(pre)          0     3.10     2.69   99.1   99.1        -   166.2  PASS
  camera_lost_on_lane              ABORT: c -                  0      inf     2.69   58.0   58.0        -    67.4  PASS
  camera_lost_on_exit_leg          RTL      -                  0      inf     2.69  100.0  100.0        -   149.1  PASS
  no_zone                          RTL      -                  0      inf     2.69  100.0  100.0        -   148.6  PASS
  31/31 passed
```

Notes on three rows:

- `neither_side_fits` uses a 40 x 12 m field. Lane 1 is reported `BLOCKED`, as expected, so its coverage is not asserted.
- `camera_lost_on_lane` is supposed to end in LOITER, and it does.
- `false_square_tarp_near_zone` only asserts safety (see Known limitations).

### Grid of 49 zone positions

The zone centre was placed at x = 4, 10, 16, 22, 28, 34, 38 and y = 2, 7.5, 11, 15, 19, 22.5, 28, with a random rotation each time.

- **49/49 passed.**
- Minimum clearance: **3.02 m**. The margin is 3.0 m.
- Minimum coverage: **96.2 %**.
- Longest mission: **182 s**.
- Every run ended in RTL, and no run left the fence while searching.

Overlay figures for the closest-clearance cases are in `output/sim_grid_x10_y15.png`, `sim_start_of_first_lane.png` and `sim_grid_x16_y11.png`.

### Fake-MAVLink flights

In these runs `fly_mission.py` runs as its own process and talks over TCP to a fake ArduCopter. The fake vehicle has its own NED physics, lat/lon conversion, 1 Hz heartbeat and the 3 s timeout on velocity commands.

```
full_mission    PASS  clearance 3.08 m  mission complete, landed+disarmed, ended in RTL, zone detected+bypassed,
                                        in fence while searching, log written
pilot_takeover  PASS  takeover seen, no commands after (within one 1 Hz heartbeat), pilot's LOITER kept
battery_low     PASS  battery -> RTL
gps_fix_lost    PASS  GPS abort, no commands after, no mode change sent
camera_lost     PASS  camera fallback -> LOITER (lane ahead not yet mapped)
ctrl_c          PASS  Ctrl+C -> LOITER
preflight_fail  PASS  FS_THR_ENABLE = 0 -> refused, never armed
```

In `full_mission`, the drone confirmed the zone at (24.0, 20.0); its true position is (24, 20). It stopped and found the zone RIGHT of the image, so it made a LEFT bypass with vy = -1.00 m/s for 3.00 m. It moved parallel, cleared the zone, returned to lane 1 at s = 30.2, and finished the zigzag. It then switched to RTL at 157 s and landed.

The flown track is in `output/fake_mavlink_full_mission.png`, and the log is `output/fake_full_mission_log.csv`.

## Assumptions

Wherever the brief was ambiguous, the safest option was chosen and made a config value.

### Frames and geometry

1. **LOCAL frame.** x points along `FIELD_X_HEADING_DEG` (North by default) and y points 90° to its left (West). The frame is anchored by `HOME_LAT/LON` and `HOME_LOCAL_M`. A `LATLON` fence is converted into the same frame.
2. **Ground and camera position.**
   - The ground is flat. Height above ground is ArduPilot's relative altitude, which assumes HOME is at field level. No rangefinder is used.
   - The camera sits at the GPS antenna; the lever arm (under 10 cm) is ignored.
   - The red banner lies flat on the ground and is square.
3. **Gimbal.** The script commands the gimbal (SIYI SDK, UDP 192.168.144.25:37260) to follow mode, yaw 0°, pitch `GIMBAL_PITCH_DEG` = −90°, and reads the angle back 4 times a second. The same value is used for the ground projection, so the command and the maths cannot disagree. If the angle is measured more than 5° off in flight, frames are ignored and the camera-lost fallback (Assumption 18) applies. With `GIMBAL_CONTROL = "mavlink"` (gimbal wired to the FC) the angle is commanded but not read back. `GIMBAL_STABILIZED = True` means the A8 mini's 3-axis gimbal cancels the drone's roll and pitch, so only yaw is applied. Set it to `False` to apply roll and pitch from ATTITUDE; the unit tests cover both settings. `GIMBAL_PITCH_DEG = -90`, the gimbal yaw follows the body, and image-up = drone forward.
4. **Stopping budget.** The red zone first appears at the top of the image, about 4.5 m ahead at 10 m height. With 15 fps detection, the measured 0.30 s video delay and 1.0 m/s, +0.27 m of margin is left before the keep-out (at 1.2 m/s it would be 0.00 m, so `SEARCH_SPEED_MS` is 1.0). Every plan prints this number. In the simulation (10 fps) the closest approach was still more than 3.0 m (see the results). On the real drone, keep detection at 15 fps or faster, or fly slower or higher.

### Coverage and pattern

5. **Coverage.**
   - Lanes must show every QR in the whole fence (`COVERAGE_REGION = "FENCE"`), using 90 % of the frame minus the QR size, with 25 % sidelap. At 10 m this gives 3 lanes spaced 7.53 m apart.
   - The lane footprint comes from K (17.72 m × 9.94 m at 10 m), not from a FOV figure.
   - In the tests, "covered" means the QR fits fully inside the usable footprint of a frame that was actually processed.
6. **Yaw.** The yaw is held at the lane-1 heading for the whole flight, so lanes 2, 4, … are flown backwards. That keeps the body right equal to the image right equal to the L->R sweep direction, so the flowchart's vy signs are body-frame vy.
7. **Left/centre/right.** This uses the zone centre's lateral offset from the lane line, with a ±`AVOID_CENTRE_BAND_M` = 0.5 m centre band.

### Avoidance behaviour

8. **When to stop.** Stop/hover happens only when the keep-out blocks the leg being flown. A zone seen from a neighbouring lane only re-plans the later legs, with no stop.
9. **Blocked non-lane legs.** If a transit, lane-change or exit leg is blocked, the drone stops and is re-routed. The new route is the shortest path inside the inset fence around the keep-out, not the shift/parallel/return manoeuvre.
10. **Zone over a lane end.** The lane is finished on the detour line if that line fits inside the fence. Otherwise the lane ends at the keep-out. Either way the part is reported as `BLOCKED`, and so is a lane start inside the keep-out.
11. **Corner pockets.** Some corners behind a zone that sits against the fence can't be seen without breaking the margin. The test treats them as unobservable and reports both coverage numbers, `cov_%` (observable ground) and `raw_%`.
12. **Neither side fits.** The drone flies to the stop point, backs out along the lane to its start, and continues with the next lane. The skipped part is logged as `BLOCKED` and not retried; in a convex field it can't be reached anyway.

### Detection

13. **Partial views.**
    - When only part of the banner is visible, the unseen part of the known-size square is placed beyond the image edge. If the placement is ambiguous, the union of the possible placements is used.
    - While only partial views exist, the zone footprint is the hull of all partial fits, so it only grows. After 2 full views it is refined to their mean.
14. **False positives** (shirts, bags):
    - A partial blob needs at least 0.25 m² of visible area and at least 0.95 m along the image edge before it can confirm. A real corner of the banner showing 0.25 m² always shows at least 1.0 m along the edge.
    - Any red, square-cornered object with a longer edge is treated as a zone. That is safe but costs a detour.
    - A confirmed zone is never removed, because glare could otherwise erase the real one. Red objects entirely outside the fence are ignored.

### Control and safety

15. **Control.**
    - The script sends velocity commands with absolute yaw at 10 Hz. If the laptop stops sending, ArduPilot stops the drone after 3 s, and the GCS failsafe follows.
    - All cruise speeds are within 1.0–1.5 m/s. Slowing down near a waypoint is the only time the speed drops below 1.0 m/s.
16. **Parameters.** The script never writes ArduPilot parameters; pre-flight only reads them. RTL speed is ArduPilot's (`RTL_SPEED`/`WPNAV_SPEED`), and the script only warns about it.
17. **Abort thresholds.**
    - Red-zone abort is at 1.5 m from the red zone plus its border (half the margin).
    - The other limits are 80 m from HOME, 20 m altitude, and at least 10 satellites with HDOP ≤ 1.5 before take-off.
    - Battery: no check in the script. The FC battery failsafe set in Mission Planner acts; pre-flight only requires `BATT_FS_LOW_ACT` to be on and prints the voltage.
    - Every abort switches to `HOLD_MODE` = POSHOLD, so the pilot flies it with the sticks.
18. **Camera lost** (more than 2 s without a frame):
    - The drone hovers. It continues only if the rest of the current leg, and a corridor of 3.65 m (border + margin + 0.5 m) around it, has already been seen and is free of red zones.
    - Otherwise it waits up to `CAMERA_RECOVER_WAIT_S` = 5 s for the stream, then switches to POSHOLD. Set that value to 0 to switch at once.
19. **Pilot takeover.** This is detected from the 1 Hz HEARTBEAT, so up to 1 s of velocity commands can still go out. ArduPilot ignores them outside GUIDED.
20. **GPS fix lost.** The script stops commanding and sends no mode change; ArduPilot's GPS/EKF failsafe takes over.
21. **Exit and RTL.**
    - With `RETURN_VIA_SAFE_EXIT = False` (the default), the drone switches to RTL right at the end of the last lane. It does this only if the straight RTL line home clears every keep-out.
    - If that line is blocked, or if the option is `True`, it first flies to the point on the inset edge nearest HOME whose route there and RTL line home both clear every keep-out. If no such point exists, the plan fails.
23. **Bypass fence limit.**
    - Lanes and routes stay `FENCE_BUFFER_M` = 3 m inside the fence. A bypass line may come to `BYPASS_FENCE_BUFFER_M` = 2 m.
    - This lets a zone on lane 1 be bypassed on the fence side, the rule's preferred side, which keeps the strip between the zone and the fence in view so QR codes there are seen.
    - With a 3 m bypass limit, that bypass would be pushed to the other side and the strip would be missed.
24. **Stopping budget is a hard check.** The plan fails if the camera cannot see a zone ahead early enough to stop outside the keep-out. At 1.0 m/s with a 0.30 s video delay, 10 m works (+0.27 m); at 1.2 m/s it does not.
22. **Field shape.** There is one convex geofence, and HOME is outside the field.
25. **Video reader.** `video.py` reads the stream in its OWN PROCESS (`VIDEO_READER_PROCESS = True`) and hands the newest frame over in shared memory, so the detector, the `--show` window (its own thread) and the MAVLink loop can never starve it. In the 27-10 QR flights a reader starved inside the mission process froze the SIYI stream right after take-off. The reader keeps only the newest frame, with FFmpeg's low-delay options: no input buffer, no RTP reorder queue (500 ms by default on UDP), single-thread decoding. On the bench (A8 mini, 1080p25 HEVC, UDP), "gimbal command -> picture moves" was 859 ms with the old reader, 328 ms (max 375) with OpenCV and 320 ms (max 563) with PyAV. These numbers include the gimbal's own reaction time. OpenCV is the default because it was steadier; `VIDEO_BACKEND = "pyav"` switches. These delays were measured with the in-process reader; the process reader adds one 1080p copy (a few ms), so re-run `--latency-test`.
26. **Commands re-sent.** Mode changes are re-sent every 0.5 s until the heartbeat shows the new mode, arming every 2 s and take-off every 1 s until the autopilot answers (27-10: a single lost packet gave "Could not enter LAND mode").

## Known limitations / not verified here

- **Not flown in SITL.** SITL is not installed on this PC. The MAVLink tests use the fake ArduCopter in `sim_test.py`, a separate MAVLink endpoint with its own physics. Run step 4 in real SITL before flying.
- **Real camera only bench-tested.** The stream, the gimbal control and the video delay were tested indoors on the real A8 mini. The colour thresholds have not been tried on the real banner outdoors. Check them with `--camera-test` in sun and in shadow.
- **Video delay over the air.** The 0.30 s delay was measured indoors at short range. At range, with radio packet loss, it may be longer. Run `--latency-test` with the drone on the field before the first flight.
- **Large red objects.** Red objects with a straight edge of about 1 m or more that look like the banner's corner are mapped as zones. This is safe, but it can cost coverage (test `false_square_tarp_near_zone`: coverage 90 %).
