"""
final_qr_mission(1).py  --  SAE AeroTHON 2026, Team VaanYukthi
A/B test copy of final_qr_mission.py: the SAME mission, with the camera stream FORCED to UDP and the earlier
low-latency settings (camera_stream_udp.py). Everything else is identical: it runs final_qr_mission.py's own
code and reads the same drone_config.json (section "final_qr_mission").

    python ".\\final_qr_mission(1).py" --fly        # same flags as final_qr_mission.py (--help lists them)

    final_qr_mission.py      camera_stream.py       stream opened like gimbal_control.py (FFmpeg defaults)
    final_qr_mission(1).py   camera_stream_udp.py   forced UDP, 4 MB buffer, reorder_queue_size 0, max_delay 0,
                                                    nobuffer / low_delay, small probe, slice threading,
                                                    1.5 s stall timeout

Logs, CSV and videos are named final_qr_mission_udp_<time>... so the two runs can be told apart in logs/.
No other file is changed by this one: the camera reader is swapped only inside this process.
"""
import camera_stream_udp
import qr_pnp_align as base

base.CameraStream = camera_stream_udp.CameraStream     # the ONLY difference: Mission.preflight() opens this reader

import final_qr_mission as fm  # noqa: E402  (after the swap, so nothing can pick up the other reader first)


class FinalMissionUDP(fm.FinalMission):
    NAME = "final_qr_mission_udp"                      # log / csv / video file prefix and window title


if __name__ == "__main__":
    base.main(fm.FinalConfig, FinalMissionUDP, __doc__)
