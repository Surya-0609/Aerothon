VaanYukthi AeroTHON 2026 - zigzag search with red-zone avoidance + RTL
======================================================================

Files
  config.py        <- EDIT THIS: connection, home, fence corners, red zones,
                      altitude, speeds, red-zone safety margin, camera
  geo_utils.py     lat/lon <-> metres, polygon maths (no need to edit)
  redzone.py       red zone shapes, keep-out areas, detour routing
  path_planner.py  builds the zigzag, checks it, writes output/ files
  fly_mission.py   flies the plan in GUIDED over MAVLink, then RTL
  make_field.py    optional: makes a test fence/red zone in front of HOME

Install once
  pip install numpy matplotlib pymavlink

1) Check the plan (no drone needed)
  python path_planner.py
  -> must end with "PLAN CHECK: PASSED"; open output/plan.png

2) Look at it in Mission Planner
  PLAN tab > Load File > output/mission_auto.waypoints
  PLAN tab, dropdown Mission -> Fence > Load File > output/fence_and_redzone.waypoints
     (view only - do not enable this fence: HOME is outside it)

3) Fly it in SITL (simulator must start at HOME from config.py)
  python fly_mission.py        (type GO)
  afterwards:  python path_planner.py output/flight_log.csv
