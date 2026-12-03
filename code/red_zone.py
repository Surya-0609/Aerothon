import math
import threading
import time
import cv2
import numpy as np
from pymavlink import mavutil
import red_config as config

vehicle = None
latest_frame = None
latest_frame_time = 0.0
frame_lock = threading.Lock()
stop_camera_thread = False
pilot_takeover = False

def log(msg): print(f"[RED-ZONE] {msg}", flush=True)

def connect_vehicle():
    global vehicle
    vehicle = mavutil.mavlink_connection(config.FLIGHT_CONNECTION, baud=config.BAUD_RATE)
    vehicle.wait_heartbeat(timeout=config.HEARTBEAT_TIMEOUT)
    log("Heartbeat received")

def get_global_position():
    m = vehicle.recv_match(type="GLOBAL_POSITION_INT", blocking=False)
    if m is None: return None
    return m.lat/1e7, m.lon/1e7, m.relative_alt/1000.0

def get_altitude():
    m = vehicle.recv_match(type="GLOBAL_POSITION_INT", blocking=False)
    return None if m is None else m.relative_alt/1000.0

def get_current_mode():
    m = vehicle.recv_match(type="HEARTBEAT", blocking=False)
    return None if m is None else mavutil.mode_string_v10(m)

def change_mode(mode, timeout=5):
    mapping = vehicle.mode_mapping()
    if not mapping or mode not in mapping:
        log(f"Mode unavailable: {mode}"); return False
    vehicle.mav.set_mode_send(vehicle.target_system, mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mapping[mode])
    end = time.time()+timeout
    while time.time() < end:
        m = vehicle.recv_match(type="HEARTBEAT", blocking=False)
        if m and mavutil.mode_string_v10(m) == mode:
            return True
        time.sleep(.05)
    return False

def is_armed():
    m = vehicle.recv_match(type="HEARTBEAT", blocking=False)
    return bool(m and (m.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED))

def arm_vehicle():
    end=time.time()+config.ARM_TIMEOUT
    while time.time()<end:
        vehicle.mav.command_long_send(vehicle.target_system, vehicle.target_component, mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0,0,0,0,0,0)
        time.sleep(.5)
        if is_armed(): return True
    return False

def takeoff():
    vehicle.mav.command_long_send(vehicle.target_system, vehicle.target_component, mavutil.mavlink.MAV_CMD_NAV_TAKEOFF, 0,0,0,0,0,0,0,config.TARGET_ALTITUDE)
    end=time.time()+config.TAKEOFF_TIMEOUT
    while time.time()<end:
        alt=get_altitude()
        if alt is not None and alt >= config.TARGET_ALTITUDE-config.ALTITUDE_TOLERANCE: return True
        time.sleep(.1)
    return False

def send_body_velocity(forward, right, down=0):
    mask = (mavutil.mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE |
            mavutil.mavlink.POSITION_TARGET_TYPEMASK_YAW_RATE_IGNORE)
    vehicle.mav.set_position_target_local_ned_send(0, vehicle.target_system, vehicle.target_component,
        mavutil.mavlink.MAV_FRAME_BODY_NED, mask, 0,0,0,float(forward),float(right),float(down),0,0,0,0,0)

def stop_vehicle(): send_body_velocity(0,0,0)

def camera_worker(cap):
    global latest_frame, latest_frame_time
    while not stop_camera_thread:
        ok, frame=cap.read()
        if ok and frame is not None:
            with frame_lock:
                latest_frame=frame
                latest_frame_time=time.time()
        else: time.sleep(.02)

def get_latest_frame():
    with frame_lock:
        return (None, latest_frame_time) if latest_frame is None else (latest_frame.copy(), latest_frame_time)

def open_camera():
    cap=cv2.VideoCapture(config.CAMERA_DEVICE, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
    end=time.time()+config.CAMERA_START_TIMEOUT
    while time.time()<end:
        if cap.isOpened():
            ok, frame=cap.read()
            if ok and frame is not None: return cap
        time.sleep(.1)
    cap.release(); raise RuntimeError("Camera failed to start")

def detect_red(frame):
    hsv=cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    m1=cv2.inRange(hsv,np.array(config.HSV_LOWER_RED1,np.uint8),np.array(config.HSV_UPPER_RED1,np.uint8))
    m2=cv2.inRange(hsv,np.array(config.HSV_LOWER_RED2,np.uint8),np.array(config.HSV_UPPER_RED2,np.uint8))
    mask=cv2.bitwise_or(m1,m2)
    k=np.ones((config.MORPH_KERNEL_SIZE,config.MORPH_KERNEL_SIZE),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,k)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k)
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return {"detected":False,"area":0,"position":"NONE","mask":mask}
    c=max(contours,key=cv2.contourArea); area=float(cv2.contourArea(c))
    if area < config.MIN_RED_CONTOUR_AREA: return {"detected":False,"area":area,"position":"NONE","mask":mask}
    mom=cv2.moments(c); cx=(mom['m10']/mom['m00']) if mom['m00'] else frame.shape[1]/2
    w=frame.shape[1]
    pos="LEFT" if cx<w*config.CENTER_LEFT_RATIO else "RIGHT" if cx>w*config.CENTER_RIGHT_RATIO else "CENTER"
    return {"detected":area>=config.RED_TRIGGER_AREA,"area":area,"position":pos,"mask":mask}

def side_area(mask, side):
    w=mask.shape[1]
    region=mask[:,:int(w/3)] if side=="LEFT" else mask[:,int(2*w/3):]
    return cv2.countNonZero(region)

def choose_direction(d):
    if d["position"]=="LEFT": return "RIGHT"
    if d["position"]=="RIGHT": return "LEFT"
    return "RIGHT" if side_area(d["mask"],"RIGHT") < side_area(d["mask"],"LEFT") else "LEFT"

def bypass_red_zone(d):
    stop_vehicle(); time.sleep(config.RED_STOP_HOVER_TIME)
    frame,ts=get_latest_frame()
    if frame is None or time.time()-ts>config.CAMERA_LOSS_TIMEOUT: return False
    d=detect_red(frame)
    if not d["detected"]: return True
    direction=choose_direction(d)
    lateral=config.RED_BYPASS_SPEED if direction=="RIGHT" else -config.RED_BYPASS_SPEED
    log(f"RED DETECTED: {d['area']:.0f}; bypass={direction}")
    start=time.time(); clear_start=None; distance=0; last=start
    while time.time()-start < config.RED_MAX_BYPASS_TIME and distance < config.RED_MAX_LATERAL_DISTANCE:
        frame,ts=get_latest_frame(); now=time.time()
        if frame is None or now-ts>config.CAMERA_LOSS_TIMEOUT:
            stop_vehicle(); return False
        distance += abs(lateral)*(now-last); last=now
        d=detect_red(frame)
        if d["area"] < config.RED_CLEAR_AREA:
            clear_start = clear_start or now
            if now-clear_start >= config.RED_CLEAR_CONFIRM_TIME:
                stop_vehicle(); log("RED ZONE CLEAR - resume forward"); return True
        else: clear_start=None
        send_body_velocity(0,lateral,0)
        time.sleep(config.IDLE_SLEEP)
    stop_vehicle(); log("FAILSAFE: bypass timeout/distance"); return False

def haversine_forward(start_lat,start_lon,lat,lon,heading):
    R=6371000.0; a1=math.radians(start_lat); a2=math.radians(lat)
    north=math.radians(lat-start_lat)*R
    east=math.radians(lon-start_lon)*R*math.cos((a1+a2)/2)
    h=math.radians(heading)
    return max(0,north*math.cos(h)+east*math.sin(h))

def get_heading():
    m=vehicle.recv_match(type="VFR_HUD",blocking=False)
    return None if m is None else float(m.heading)

def land_vehicle():
    stop_vehicle()
    if not change_mode("LAND"): return False
    end=time.time()+config.LAND_TIMEOUT
    while time.time()<end:
        alt=get_altitude()
        if alt is not None and alt<=.25: return True
        time.sleep(.2)
    return False

def run_mission():
    global stop_camera_thread
    cap=None
    try:
        connect_vehicle(); cap=open_camera()
        threading.Thread(target=camera_worker,args=(cap,),daemon=True).start()
        time.sleep(.5)
        if not change_mode("GUIDED"): raise RuntimeError("GUIDED failed")
        if not arm_vehicle(): raise RuntimeError("ARM failed")
        if not takeoff(): raise RuntimeError("TAKEOFF failed")
        stop_vehicle(); time.sleep(config.FIRST_HOVER_TIME)
        p=None
        while p is None: p=get_global_position(); time.sleep(.05)
        slat,slon,_=p; heading=get_heading() or 0
        while True:
            mode=get_current_mode()
            if mode not in ("GUIDED",None):
                stop_vehicle(); log(f"Pilot/non-GUIDED takeover: {mode}"); return False
            frame,ts=get_latest_frame()
            if frame is None or time.time()-ts>config.CAMERA_LOSS_TIMEOUT:
                stop_vehicle(); log("FAILSAFE: camera lost"); return land_vehicle()
            d=detect_red(frame)
            if d["detected"]:
                if not bypass_red_zone(d): return land_vehicle()
            else: send_body_velocity(config.CRUISE_FORWARD_SPEED,0,0)
            p=get_global_position()
            if p is not None and haversine_forward(slat,slon,p[0],p[1],heading)>=config.MAX_SEARCH_DISTANCE:
                stop_vehicle(); return land_vehicle()
            time.sleep(config.IDLE_SLEEP)
    except Exception as e:
        log(f"ERROR: {e}"); stop_vehicle()
        if vehicle is not None: return land_vehicle()
        return False
    finally:
        stop_camera_thread=True
        if cap is not None: cap.release()
        try: stop_vehicle()
        except: pass

if __name__ == "__main__":
    ok=run_mission(); log("MISSION SUCCESS" if ok else "MISSION FAILED/TAKEOVER")
