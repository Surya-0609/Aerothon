"""
runner.py  --  SAE AeroTHON 2026, Team VaanYukthi
The order of the steps (fly) and the endings of a run (execute). Everything is already loaded (resources.py):
preflight checks, then wait_go() asks for GO, then a quick re-check and the flight.
"""
from banner_phase import BannerPhase
from drone_control import PilotTookOver
from phases import CorridorPhase, Corner4Phase, RegisterPhase, StartHoverPhase
from qr_drop_phase import QRDropPhase
from skyscan_phase import SkyScanPhase
from util import LoiterAbort, StopCommanding


def fly(m, wait_go):
    """Steps 1-12. Returns a one-line result ("quit" when Q was typed instead of GO)."""
    st, log = m.st, m.log
    m.preflight()
    if not wait_go(m):
        return "quit"
    m.go_given = True
    m.recheck()                                                         # state may have changed while waiting
    m.takeoff()                                                         # 1
    m.run_phase(StartHoverPhase(m))

    out = m.run_phase(RegisterPhase(m))                                 # 2
    if out != "registered":
        if st.register.on_fail == "land":
            m.land(f"REGISTER {out}")
            return f"landed after REGISTER: {out}"
        log.warning(f"REGISTER {out} - continuing WITHOUT a reference QR (no QR check, no payload drop)")

    out = m.run_phase(BannerPhase(m, st.green, "GREEN_BANNER"))         # 3, 4
    if out != "passed":
        if st.green.on_fail == "land":
            m.land(f"GREEN_BANNER {out}")
            return f"landed after GREEN_BANNER: {out}"
        log.warning(f"GREEN_BANNER {out} - continuing with the corridor from here")

    m.run_phase(CorridorPhase(m))                                       # 5

    scan = SkyScanPhase(m)
    out = m.run_phase(scan)                                             # 6, 7, 8
    dropped = False
    if out == "match":
        out = m.run_phase(QRDropPhase(m, scan.track))                   # 9
        dropped = out == "delivered"
        if not dropped:
            if st.qr_drop.on_fail == "land":
                m.land(f"QR_DROP {out}")
                return f"landed after QR_DROP: {out}"
            log.warning(f"QR_DROP {out} - NO payload dropped, continuing to fence corner {st.corner4.corner}")
    else:
        log.warning("zigzag finished without finding the registered QR - NO payload dropped")

    m.run_phase(Corner4Phase(m, st.blue.gimbal_pitch_deg))              # 10
    out = m.run_phase(BannerPhase(m, st.blue, "BLUE_BANNER"))           # 11
    if out != "passed":
        if st.blue.on_fail == "land":
            m.land(f"BLUE_BANNER {out}")
            return f"landed after BLUE_BANNER: {out}"
        log.warning(f"BLUE_BANNER {out} - returning home")
    m.rtl("mission complete")                                           # 12
    log.info("MISSION COMPLETE")
    return f"MISSION COMPLETE (payload {'dropped' if dropped else 'NOT dropped'})"


def execute(m, wait_go):
    """Run the mission with every ending handled (pilot took over, safety mode change, Ctrl-C, error).
    Returns a one-line result. The run's own files are closed; shared resources stay loaded."""
    log = m.log
    log.info("settings: " + m.config_dump())
    if not m.dry_run:
        log.warning("*** --fly: MAVLink commands WILL be sent to the vehicle ***")
    try:
        result = fly(m, wait_go)
    except PilotTookOver as e:
        result = f"PILOT TOOK OVER ({e}). Script stopped, no more commands sent."
        log.warning(result)
    except StopCommanding as e:
        result = f"{e} - stopped commanding, nothing more is sent (ArduPilot failsafe in charge)"
        log.error(result)
    except LoiterAbort as e:
        mode = m.switch_mode(e.mode, f"SAFETY: {e}")
        result = f"SAFETY: {e} -> {mode}"
    except KeyboardInterrupt as e:
        m.emergency(f"Ctrl-C {e}")
        result = f"ABORTED ({e or 'Ctrl-C'}) -> {m.st.mission.abort_action.upper()}"
    except Exception as e:
        log.exception("error")
        m.emergency(repr(e))
        result = f"ERROR {e!r} -> {m.st.mission.abort_action.upper()}"
    finally:
        m.close()
    log.info(f"RESULT: {result}")
    return result
