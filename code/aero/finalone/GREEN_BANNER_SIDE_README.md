# Green banner (side search): find the ground board to the left, line up with it, descend, fly on, land

Team VaanYukthi, SAE AeroTHON 2026. Script: `green_banner_side.py`. Settings: `green_banner_side_config.json`.

```
GO (throttle DOWN) -> TAKEOFF 5 m -> START_HOVER 3 s           camera: 45 deg LEFT of the nose, pitch -45 deg
  -> SEARCH    fly 2 m forward; stops while a board candidate is being confirmed
               not confirmed by the end of the 2 m (+2 s) -> LAND in place
  -> STOPPING  hover, measure the board's position on the ground (>= 5 views, >= 1.5 s)
  -> TURN      camera to straight ahead (yaw 0), pitch -45 deg; hover until the gimbal reports it
  -> ALIGN     slide sideways (the distance ahead is kept) until the board centre is straight ahead of the nose
               (within 0.10 m for 10 ticks)
  -> DESCEND   straight down to 2 m, holding position (no centring)
  -> FORWARD   3 m forward along the nose, at 2 m
  -> LAND
Anything abnormal -> POSHOLD: the pilot flies it with the sticks.
```

- The board is the **green GROUND board**: 11.5 x 1 ft, lying flat. Its green part is 136 x 10 in (3.45 x 0.254 m),
  colour #00B140, with a 1-inch white border.
- The heading is held for the whole flight: the drone slides sideways and never turns.
- **Where it lands:** the 3 m forward flight starts from the aligned point, and ALIGN keeps the distance to the board.
  - Board 3 m ahead at alignment: the drone lands about over it.
  - Board 5 m ahead: it lands 2 m before it.
- If the board is already in view while hovering after take-off, the drone stops there and does not fly the 2 m.

## How the board is found

The camera looks **45 deg left and 45 deg down**, so the board can lie at any angle in the picture. Image shape
alone is not enough, so every candidate is checked in **metres on the ground**:

1. **Colour:** #00B140 (OpenCV H 60-82, S >= 120, V >= 40), then the shape is cleaned up and the contours are found.
2. **Shape:** rectangularity >= 0.65, solidity >= 0.80.
3. **Size on the ground:** the 4 corners are projected onto flat ground. The projection uses the A8 mini
   calibration, the gimbal yaw / pitch and the altitude.
   - The size must be 3.45 x 0.254 m, +-40 %, plus 3 pixels of ground size for a far, thin board.
   - The **upright arch board** (same green) and green tarps fail this check.
4. **White border:** at least 30 % of a thin ring just outside must be white. This is only checked once the
   1-inch border is big enough to see.
5. A candidate **cut off by the picture edge** is only checked for not being too big. Its position is never used,
   and it never stops the drone.
6. **Confirmed** after 3 full views in a row at the same spot (within 1.5 m). Lost after 5 misses.

In STOPPING the position is averaged over several views and stored as a fixed point. ALIGN steers to that point. The
camera now looks straight ahead, so the board comes into view as the drone slides, and full views of the same board
keep refining the point.

## Gimbal direction: check it first

The SIYI yaw sign is not certain. `gimbal_control.py` assumes a positive yaw turns the camera **right**, so
"45 deg left" is sent as -45 (`siyi_yaw_positive_left: false`).

```powershell
python green_banner_side.py --camera-test
```

- The picture **must look to the LEFT** of the drone's nose.
- If it looks right, set `"siyi_yaw_positive_left": true` in the config.
- Press `f` to switch between the search view and straight ahead. Press `q` to quit.
- The test shows every green candidate with its size in metres, or the reason it was rejected (`big 6.86x1.36m`,
  `border 0.00`, ...). It uses `--alt` (default 5 m) as the camera height: hold the camera at that height, or pass
  your height, e.g. `--alt 1.5`.

## How to run

```powershell
conda activate gpu
cd "D:\F Drive\Aerothon-\finalone"
```

| Step | Command | What to check |
|---|---|---|
| 1. Camera + gimbal | `python green_banner_side.py --camera-test` | Looks LEFT, pitch -45; the board is outlined in green with about 3.45 x 0.25 m |
| 2. Dry run | `python green_banner_side.py` | Loads everything with the real camera; the drone is simulated. Type GO |
| 3. Recorded video | `python green_banner_side.py --camera test.mp4 --loop-video` | Dry run on footage |
| 4. Real flight | `python green_banner_side.py --fly` | Throttle **DOWN** at GO, **CENTRE** after take-off |

The video comes from finalone's main `camera_stream.py` (PyAV, FFmpeg defaults). Logs go to `logs/`:
`green_banner_side_<time>.log`, a per-tick `.csv`, `_raw.mp4` and `_overlay.mp4`. Recording starts as soon as the
camera is open.

## What happens when

| Situation | Result |
|---|---|
| Board not confirmed within the 2 m (+ `search_end_wait_s` 2 s) | LAND in place |
| Board lost while measuring | back to SEARCH |
| Board not measured in 10 s, gimbal not straight ahead in 10 s, ALIGN 30 s, DESCEND 25 s, FORWARD 30 s | POSHOLD |
| Gimbal reported off its angles for 5 s | POSHOLD |
| More than 20 m from the take-off point | POSHOLD |
| Camera / telemetry lost, program error, Ctrl-C, `q` | POSHOLD (refused -> LAND) |
| Pilot switches mode, radio failsafe | the script stops at once, sends nothing more |

Hard limits (`qr_pnp_align.py`): altitude at most 5 m, horizontal speed at most 1.0 m/s, descent at most 0.5 m/s.

## Main settings (`green_banner_side_config.json`)

| Key | Default | Meaning |
|---|---|---|
| `alt` / `pass_alt` | 5 / 2 | take-off and search altitude / altitude after the descent |
| `search_look_left_deg` / `gimbal_pitch_deg` | 45 / -45 | camera while searching; after the turn: yaw 0, same pitch |
| `siyi_yaw_positive_left` | false | gimbal yaw sign (see above) |
| `search_dist_m` / `search_speed` | 2 / 0.3 | forward search |
| `forward_dist_m` / `forward_speed` | 3 / 0.4 | after the descent |
| `align_tol_m` / `align_frames` | 0.10 / 10 | ALIGN done |
| `board_length_m` / `board_width_m` / `size_tol_frac` | 3.45 / 0.254 / 0.4 | board size check |
| `h_lo`..`v_hi`, `border_check`, `min_border_white` | see file | colour and white border |
| `max_range_m` | 12 | candidates farther away are ignored |

## Tested

**Not flown, and not run with the real camera yet.** Checked so far:
- **Detector** on frames rendered through the real A8 mini calibration (grass background, board with a white border),
  10/10 cases:
  - the board 45 deg left, across, along and rotated 45 deg: found, centre within 0.03 m
  - the board 8.5 m away: found, within 0.02 m
  - straight ahead from 5 m and from 2 m: found, within 0.01 m
  - the upright arch board, a 2 x 1 m green tarp and a board-sized strip without the white border: rejected
  - the board and the arch board together: the board was chosen
- **State machine** against a simulated drone, with board sightings from the same camera geometry:
  - board 3 m ahead, 3 m left: measured within 0.01 m, slid left, aligned (0.04 m), descended, 3 m forward, LAND
  - board 4.5 m ahead, 2 m left: the same, aligned within 0.06 m
  - no board, or a board on the right: LAND after the 2 m
- Still to do: `--camera-test` with the real gimbal (yaw direction!) and the real board, a dry run, then the flight.
  Real grass and sunlight are not in the synthetic frames: check the colour limits on real footage.
