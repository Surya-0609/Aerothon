# Delivery-zone search: zigzag plan for the 40 × 30 m area

Team VaanYukthi, SAE AeroTHON 2026. This note goes with `search_planner.py`, `demo_search.py`, `stress_test.py` and `test_search_planner.py`.

## 1. Numbers that set the pattern (10 m AGL, SIYI A8 mini, nadir)

| Quantity | Value | Note |
|---|---|---|
| Horizontal FOV | 81° | from the camera spec |
| Vertical FOV | 51° (assumed) | assumes a 16:9 stream. **Calibrate this.** |
| Ground footprint | 17.1 m across × 9.5 m along | at 10 m AGL |
| Usable swath | 14.0 m across × 7.6 m along | 85 % of the frame, minus the QR size (0.5 m assumed) |
| Lane spacing | 9.0 m (3 lanes) | 25 % sidelap |
| Path length | about 120 m | about 70 s at 2 m/s, including corner stops |
| GSD at 1280 px | 1.3 cm/px | a 0.5 m QR is about 37 px wide |

The QR is detectable at 10 m. It may be too small to *match* reliably at that size (module-grid comparison needs at least 3 px per module). So the sweep only flags candidates, and the match is confirmed from about 5 m, which is the delivery height anyway.

## 2. Pattern rules

1. **Lanes run along the long (40 m) edge.** This gives 3 lanes and 2 turns. Lanes across the short edge would need 4 lanes and 3 turns.
2. **Yaw is held constant for the whole sweep.** Alternate lanes are flown backwards. The nadir camera does not care which way the drone moves. Fixed yaw removes the 180° turns and keeps the footprint orientation, so georeferencing stays simple. The long image axis lies across the lanes.
3. **Lanes are pulled in from the fence only as far as needed.** The camera must still see 1 m past the fence. With a 3 m fence buffer, the outer lanes sit 6 m inside the boundary.
4. **The start corner is chosen automatically.** The planner picks whichever of the 4 corners is closest to the corridor exit. It also tries to finish near the corridor re-entry point.
5. **The drone stops at every waypoint.** Use GUIDED position targets with a 0.3 m acceptance radius. A large waypoint radius cuts corners into the red-zone buffer.

## 3. Geofence handling

* The organisers give lat/lon points. `LocalFrame` converts them to ENU metres, with the origin at a fence corner.
* The planner works inside an inset copy of the fence, 3 m in by default. This margin absorbs GPS error, position-hold error and wind.
* Upload the organiser fence itself to ArduPilot as a polygon fence. That is the hard backstop. The inset fence is the planner's soft limit.
* The geofence must be convex. Any rectangle qualifies.

## 4. Red zones: a map, not a left/right reflex

1. **Pixel checks:** each detection must pass `accept_red_box`, which tests confidence, minimum area and aspect ratio.
2. **Projection to the ground:** `bbox_to_ground` projects each accepted box, and `image_footprint` gives the area the frame covered.
3. **Mapping:** `RedZoneMap` is an occupancy grid with 0.3 m cells.
   * A cell counts as red when it was red in at least 3 frames and in at least 60 % of the frames that saw it. This implements the "consecutive frames" check on the ground, so it still works while the drone moves.
   * A zone cut off by the image edge is assumed to continue 3 m past that edge until the camera has looked there. This prevents detours into the unseen part of a zone.
   * Zones closer than 2 m to each other are merged. You cannot safely fly between them anyway.
4. **Replanning:** the planner receives `set_red_zones(zones, pos)` and returns one of:
   * **`NOW`**: the leg being flown enters a keep-out area. Hold, then call `replan(pos)`.
   * **`LATER`**: a later leg is affected. Call `replan(pos)` and do not stop.
   * **`None`**: no change.
5. **Bypass:** the bypass is the shortest path around the 3 m keep-out area that stays inside the inset fence. It uses a visibility graph and Dijkstra.
   * This covers the report's rules automatically: zone on the left means shift right, and if the fence blocks one side, the other side is used.
   * Progress along each lane is recorded, so the sweep rejoins the lane exactly where it left it.

## 5. QR candidates

* `QRCandidateTracker` clusters detections by ground position, so one physical QR gives one candidate. It stores the match score against the take-off reference.
* **Strong candidate:** if at least 3 sightings have a median score of at least 0.8, interrupt the sweep. Fly over the candidate, descend to 5 m, verify and deliver.
* **Verification fails:** mark the candidate rejected, call `replan(pos)`, and the sweep resumes where it stopped.
* **Sweep ends with no strong candidate:** visit `ranked()` candidates in order and verify each from 5 m.

## 6. Simulation results (`demo_search.py`, `stress_test.py`)

The test layout is two 6 m red zones: one in the centre and one against the fence. Position error is modelled as slowly drifting GPS bias.

| Case | Path | Coverage outside red zones | Min. true clearance to red zone |
|---|---|---|---|
| A: empty area | 120 m | 100 % | not applicable |
| B: zones known from entry pre-scan | 118 m | 96 % | 3.1 m |
| C: zones found in flight, 2 m/s, 0.4 s latency, 0.5 m drift | about 129 m | 94–95 % | 1.6–2.7 m |
| C at 3 m/s | – | about 94 % | down to 0.8 m |
| C with 1.5 m drift (pessimistic) | – | about 94 % | can reach 0 m |

What the results mean:

* **Along-track lookahead is the limit.** At nadir, a zone straight ahead becomes visible only about 4.8 m ahead. Spend roughly 0.6 m confirming it, 0.8 m on latency, and 1.3 m braking from 2 m/s, and about 2 m of margin is left. At 3 m/s that margin is gone. Keep the sweep at 2 m/s or slower.
* **Zones beside the lane are not a problem.** The across-track view reaches 8.6 m to each side, so a zone next to the current lane is normally mapped from the previous lane, before the drone gets there.
* **Pre-scan red zones at entry (recommended).** At the corridor exit, at search altitude, pitch the gimbal down about 45–60° and look across the whole area. Red zones are large, easy targets. Feed the detections into `RedZoneMap` before calling `plan()`. Most zones are then handled as in case B, and reactive replanning becomes the backup.

## 7. Still to confirm before flight

* QR size and red-zone sizes from the rulebook.
* Whether overflying a red zone is forbidden, or only landing in one.
* The actual stream resolution and vertical FOV. Do an OpenCV calibration, and undistort pixels before `pixel_to_ground`.
* End-to-end latency over the HM30 link plus YOLO inference.
* The maximum altitude allowed by the rules.
* The real fence coordinates.
