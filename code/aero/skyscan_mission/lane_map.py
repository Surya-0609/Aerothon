"""
lane_map.py  --  draws the field, lanes and HOME in LOCAL metres (x = North, y = West), with every
lane start/end labelled as (x, y). Uses config.py (FIELD) and the same planner as the flight.

    python lane_map.py          -> output/lane_map.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as cfg
from path_planner import Field, initial_plan, out_path


def main():
    fld = Field(cfg)
    res = initial_plan(fld, cfg)
    fence = np.array(fld.fence_input_order)
    home = fld.home

    fig, ax = plt.subplots(figsize=(9, 11))
    # map view: North (x) up, West (y) to the LEFT -> plot (y, x) with the y axis reversed
    ring = np.vstack([fence, fence[:1]])
    ax.plot(ring[:, 1], ring[:, 0], "k-", lw=2.5, label="fence")
    ins = np.vstack([fld.inset, fld.inset[:1]])
    ax.plot(ins[:, 1], ins[:, 0], "k--", lw=1, label=f"inset {cfg.FENCE_BUFFER_M:g} m")
    for i, (x, y) in enumerate(fence):
        ax.annotate(f"F{i + 1}\n({x:.0f}, {y:.0f})", (y, x), textcoords="offset points",
                    xytext=(-14 if y >= fence[:, 1].mean() else 14, 10 if x > fence[:, 0].mean() else -26),
                    ha="center", fontsize=10, fontweight="bold")

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:red", "tab:brown"]
    prev = home
    for L in res.legs:
        pts = np.vstack([prev, np.array(L.pts)]) if hasattr(L, "pts") else None
        if pts is None:
            break
        if L.kind == "lane":
            c = colors[L.lane % len(colors)]
            ax.plot(pts[:, 1], pts[:, 0], "-", color=c, lw=3, label=f"lane {L.lane + 1}")
            a, b = pts[0], pts[-1]
            ax.annotate("", (b[1], b[0]), (a[1], a[0]), arrowprops=dict(arrowstyle="-|>", color=c, lw=3,
                                                                       mutation_scale=22))
            ax.plot(a[1], a[0], "o", color=c, ms=9)
            ax.plot(b[1], b[0], "s", color=c, ms=9)
            lo, hi = -6.0, 4.5                  # labels just outside the fence, clear of the lines
            for p, tag, dy in ((a, "start", lo if a[0] < b[0] else hi), (b, "end", hi if a[0] < b[0] else lo)):
                ax.text(p[1], p[0] + dy, f"L{L.lane + 1} {tag}\n({p[0]:.2f}, {p[1]:.2f})", ha="center",
                        fontsize=9, color=c, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=c, alpha=0.9))
        else:
            ax.plot(pts[:, 1], pts[:, 0], ":", color="gray", lw=2,
                    label="transit / connector" if L.kind == "transit" else None)
        prev = pts[-1]
    ax.plot([prev[1], home[1]], [prev[0], home[0]], ":", color="green", lw=1.5, label="RTL")
    ax.plot(home[1], home[0], "k^", ms=14, label="HOME")
    ax.annotate(f"HOME ({home[0]:.2f}, {home[1]:.2f})", (home[1], home[0]), textcoords="offset points",
                xytext=(0, -22), ha="center", fontsize=10, fontweight="bold")

    ax.invert_xaxis()                       # y (West) grows to the left, like a map
    ax.set_aspect("equal")
    ax.set_xlabel("y  (metres West)")
    ax.set_ylabel("x  (metres North)")
    ax.set_xticks(np.arange(np.floor(min(fence[:, 1].min(), home[1]) / 5) * 5 - 5, fence[:, 1].max() + 6, 5))
    ax.set_yticks(np.arange(np.floor(min(fence[:, 0].min(), home[0]) / 5) * 5 - 5, fence[:, 0].max() + 6, 5))
    ax.grid(True, alpha=0.35)
    ax.set_title(f"SkyScan lanes, field '{cfg.FIELD}', LOCAL metres (x, y)\n"
                 f"{len(fld.lanes)} lanes, spacing {fld.lane_spacing:.2f} m, altitude {cfg.SEARCH_ALT_M:g} m")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fname = out_path(cfg, "lane_map.png")
    fig.savefig(fname, dpi=130, bbox_inches="tight")
    print(f"wrote {fname}")


if __name__ == "__main__":
    main()
