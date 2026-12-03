# QR alignment and payload drop

Team VaanYukthi, SAE AeroTHON 2026.

The drone takes off, flies forward, finds a QR code on the ground with the downward-facing SIYI A8 mini, and centres over it. `solvePnP` gives the QR position in metres. The drone hovers over the QR, lowers the payload on a spool, retracts the rope and returns to launch (RTL). Everything runs on the offboard laptop over the HM30 MAVLink link.

```
qr code/
  test_solvepnp_camera.py  bench test of the QR position measurement (camera only, no drone)
  qr_detect_align.py       mission: takeoff -> forward -> align over any QR -> hover -> LAND
  qr_payload_drop.py       same mission, but after the hover: payload drop -> retract -> RTL
  spool_servo.py           spool servo (MAV_CMD_DO_SET_SERVO) + bench-test CLI
  qr_pnp_align.py          shared code: vision, solvePnP, controller, safety, logging
                           (also a mission on its own: align over one registered target QR, hold)
  best.pt                  YOLO QR model
  logs/                    per-run .log and per-frame .csv
```

Shared files these scripts import from other folders (found automatically, nothing to copy):

| File | Where |
|---|---|
| `banner_detector.py`, `camera_stream.py`, `green_banner_align.py`, `gimbal_control.py` | `../green banner/` |
| `drone_control.py`, `set_mode.py`, `drone_config.json` (link and timeouts) | `../green banner/` |
| `qr_hybrid_matcher_fast.py` | `../` |
| `a8mini_calib.json` (camera calibration) | `aero/` |

Requirements: the `gpu` conda env (`ultralytics`, `opencv-python`, `numpy`, `pymavlink`, `av`).

```powershell
conda activate gpu
cd "offboard processing\qr code"
```

## How to run

**Every mission script is a dry run unless you add `--fly`.** In a dry run, nothing is sent to the drone: the commands are printed and the vehicle is simulated.

| Step | Command | What it checks |
|---|---|---|
| 1. Measurement | `python test_solvepnp_camera.py --gimbal-pitch-deg 0 --qr-size-m 0.19` | QR on a wall, camera facing it. Hold the QR at 1.00 m and 2.00 m (tape measure) and press SPACE: `z` must match the tape. |
| 2. Spool | `python spool_servo.py --test` | Neutral / down / neutral / up. The `FC SERVO9 output` must follow the commanded PWM, and the spool must turn the right way. |
| 3. Spool timing | `python spool_servo.py --pwm 1300 --time 10` | Measure how much rope comes out. Set `LOWER_TIME_S` / `RAISE_TIME_S`. |
| 4. Spool sequence | `python spool_servo.py --deliver` | Lower → settle → retract, exactly as in the mission. |
| 5. Mission dry run | `python qr_payload_drop.py --alt 1.5 --qr-size-m 0.19` | Hold the camera (gimbal down) 1.5 m above the QR. Watch FORWARD → ALIGN → HOVER → PAYLOAD_DELIVERY → RTL in the log. |
| 6. Real flight | `python qr_payload_drop.py --fly --qr-size-m 0.19` | Outdoors, with GPS, pilot on the RC. |

`qr_detect_align.py` takes the same flags. Use it for flights without the payload (it lands over the QR).

### Things to get right

- **`--qr-size-m` is the edge-to-edge size of the black finder squares**, not the paper or the white margin. Measure it with a ruler. Every distance scales with this number: a 0.19 m QR run with the 0.40 default reads about 2× too far, and the drone overshoots.
- **`--alt` and the QR size go together.** A 19 cm QR seen from 3 m is only about 45 px wide. Use a bigger QR, or a lower `--alt` for testing. A pose whose height differs from the drone altitude by more than 40 % is ignored. In a dry run the simulated drone believes it is at `--alt`, so hold the camera at that height.
- **The gimbal is pointed straight down automatically** (`--gimbal-pitch-deg -90`). Check the log for `gimbal set to yaw 0, pitch -90.0 deg`. If it says `gimbal NOT set`, the script carries on anyway: stop, and set the gimbal by hand. Use `--gimbal-pitch-deg 0` only for the wall test in step 1.
- **Press Ctrl-C once**, then wait. A second Ctrl-C interrupts the shutdown.
- **Don't run `spool_servo.py` while a mission script is connected.** It opens its own MAVLink link.

## Mission: qr_payload_drop.py

```
PREFLIGHT -> TAKEOFF (3 m) -> FORWARD (3 m) -> ALIGN -> HOVER (6 s) -> PAYLOAD_DELIVERY -> RTL
                                 | QR seen -> ^                          lower   10 s  PWM 1300
                                 v                                       settle   3 s  neutral
                              SEARCH (10 s) -- no QR --> LAND in place   retract 10 s  PWM 1700
```

- **PREFLIGHT** checks the camera, YOLO, the calibration, telemetry and GPS. It also sends the spool to neutral and needs the flight controller to accept that, so a servo problem stops the script on the ground.
- **ALIGN / HOVER**: P-control on the solvePnP position, at constant altitude and heading.
- **PAYLOAD_DELIVERY**: zero velocity (GUIDED holds position on GPS) and no vision corrections, because the rope hangs in the camera view. The spool commands go over the mission's own MAVLink link; no second connection is opened.
- **After the delivery**: RTL by default. Use `--after-delivery land` (land in place) or `--after-delivery hold` (hover for the pilot) to change it.

Useful flags: `--alt`, `--forward-dist-m`, `--hover-s`, `--lower-time-s`, `--settle-s`, `--raise-time-s`, `--servo-num`, `--after-delivery`, `--abort-action`. `--help` lists them all.

## Spool servo: spool_servo.py

laptop → HM30 → STRIX H7 (ArduCopter 4.6.1) → servo output S9 → continuous-rotation servo → worm-gear spool → Dyneema rope → passive hook (it opens when the payload touches the ground).

A continuous-rotation servo has no position, so the rope length is time × speed. There is no end stop: retracting longer than you lowered winds the hook into the spool.

All settings are at the top of `spool_servo.py`:

| Setting | Value | Meaning |
|---|---|---|
| `SERVO_NUM` | 9 | FC servo output. The S9 → SERVO9 mapping is **not confirmed yet**: check it with `--test`. |
| `PWM_NEUTRAL` / `PWM_DOWN` / `PWM_UP` | 1500 / 1300 / 1700 | stop / lower / retract |
| `LOWER_TIME_S` / `SETTLE_S` / `RAISE_TIME_S` | 10 / 3 / 10 | delivery timings |
| `PWM_MIN`, `PWM_MAX` | 1000, 2000 | every PWM is clamped to this range |
| `MAX_RUN_S` | 30 | no single spin may be longer |
| `HB_MAX_AGE_S` | 2 | no message of any type from the autopilot for this long means the link is stale (the HM30 link loses heartbeats while other telemetry still arrives) |

Bench-test commands:

```
python spool_servo.py --stop                  # neutral
python spool_servo.py --pwm 1700 --time 4     # spin 4 s, then neutral (--time is required)
python spool_servo.py --test                  # neutral / down / neutral / up, prints the FC output
python spool_servo.py --deliver               # lower -> settle -> retract
python spool_servo.py --servo 10 --connect udpin:0.0.0.0:14551 --test
```

### Flight controller parameters

| Parameter | Value | Why |
|---|---|---|
| `SERVO9_FUNCTION` | 0 (Disabled) | ArduPilot refuses DO_SET_SERVO on an output that has a function |
| `SERVO9_MIN` / `MAX` / `TRIM` | 1000 / 2000 / 1500 | |
| `BRD_SAFETY_MASK` | add channel 9 (bench only) | outputs are off while the safety switch is engaged; you can also just press the switch |
| `RTL_ALT` | your choice | RTL climbs to this height first (the default is 15 m) |

### What the spool does when something goes wrong

| Event | Spool | Drone |
|---|---|---|
| Pilot changes mode, radio failsafe, disarm, or stale telemetry while lowering or settling | stops at neutral, then retracts **only what was paid out** | the script stops; the pilot / FC is in charge |
| FC refuses the command, or no ACK after 3 tries | neutral; error explains why | abort: LAND (`--abort-action`) |
| Ctrl-C or `q` in the window | neutral at once, **no retract** | zero velocity, then LAND |
| Link lost while spinning | neutral is sent, but it may not get through | |

After an abort, bring the rope back on the ground with `python spool_servo.py --pwm 1700 --time <seconds>`.

**Known limitation:** the flight controller keeps the last PWM it received. If the link drops while the servo is spinning, the servo keeps turning until the link comes back. No laptop-side code can prevent this.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `ModuleNotFoundError: banner_detector` | The `green banner` folder is missing or renamed. It must sit next to `qr code`. |
| Drone does not arm, log says `DRY-RUN` | Add `--fly`. |
| Distances about 2× too large | `--qr-size-m` is wrong. Measure the black squares. |
| `pose rejected: height ... vs alt ...` | `--qr-size-m` is wrong, or (in a dry run) the camera isn't at `--alt` above the QR. |
| `FC refused DO_SET_SERVO` | Set `SERVO9_FUNCTION = 0`, or check the servo number. |
| `FC SERVO9 output n/a` | No `SERVO_OUTPUT_RAW` with servo 9 is arriving. Servos 9–16 need a MAVLink2 link. |
| Servo creeps at 1500 | Trim the servo's centre pot, or adjust `PWM_NEUTRAL`. |
| Stops at preflight: `No LOCAL_POSITION_NED` / GPS | Indoors, or no GPS fix. Fly outdoors. |
