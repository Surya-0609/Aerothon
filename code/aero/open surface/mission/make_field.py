"""
make_field.py -- show the delivery area and red zones from config.py as
GPS coordinates (and as metres in your x = North, y = West field frame).
 
    python make_field.py
 
Use it to:
  * check where the corners land on the map (type them into Mission Planner
    or Google Maps),
  * copy the printed FENCE block into config.py if you switch to
    FENCE_INPUT = "LATLON".
"""
import config as C
from path_planner import PathPlanner
 
 
def main():
    p = PathPlanner(C)
    hx, hy = p.view(p.home)[0]
    print(f"HOME  {C.HOME_LAT:.8f}, {C.HOME_LON:.8f}   (x {hx:.1f} m N, y {hy:.1f} m W)")
    print("\nFENCE = [")
    for q in p.fence:
        lat, lon = p.geo.to_latlon(*q)
        x, y = p.view(q)[0]
        print(f"    ({lat:.8f}, {lon:.8f}),   # x {x:5.1f} m N, y {y:5.1f} m W")
    print("]\n")
    for z in p.zones:
        lat, lon = p.geo.to_latlon(*z.center)
        x, y = p.view(z.center)[0]
        print(f'dict(name="{z.name}", lat={lat:.8f}, lon={lon:.8f}, size_ft={z.size_m / 0.3048:g}, '
              f'border_ft={z.border_m / 0.3048:g})   # x {x:.1f} m N, y {y:.1f} m W')
 
 
if __name__ == "__main__":
    main()
 