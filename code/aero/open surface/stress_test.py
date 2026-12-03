"""Monte-Carlo stress test of the reactive red-zone handling (scenario C)."""
import numpy as np
import demo_search as d
from search_planner import SearchParams

print("speed  latency  pos_err | min_clear  min_cov  max_replans  max_stops  unreachable")
for sp in (1.5, 2.0, 3.0):
    for lat in (0.4, 0.8):
        for nz in (0.5, 1.5):
            cl, cv, rp, st, un = [], [], [], [], []
            for seed in range(4):
                pl = d.make_planner(SearchParams(speed=sp))
                pl.plan(d.CORRIDOR_EXIT, end_enu=d.CORRIDOR_EXIT)
                path, r, c, t, s = d.simulate(pl, d.CORRIDOR_EXIT, d.ZONES, latency=lat,
                                              gps_noise=nz, seed=seed)
                cl.append(c); cv.append(pl.coverage(path)[0]); rp.append(r); st.append(s)
                un.append(len(pl.unreachable))
            print(f"{sp:4}   {lat:5}    {nz:5}  |  {min(cl):6.2f}    {min(cv):.3f}      {max(rp):3}"
                  f"         {max(st):2}          {max(un)}")
