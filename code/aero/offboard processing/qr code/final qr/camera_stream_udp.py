"""
camera_stream_udp.py  --  SAE AeroTHON 2026, Team VaanYukthi
FORCED-UDP variant of camera_stream.py, for an A/B test. Used ONLY by final_qr_mission(1).py.
The normal mission (final_qr_mission.py) uses camera_stream.py, which opens the stream like gimbal_control.py
(FFmpeg defaults). This file keeps the earlier low-latency settings: forced UDP, 4 MB socket buffer,
reorder_queue_size 0, max_delay 0, nobuffer / low_delay, small probe, slice threading, 1.5 s stall timeout.

    from camera_stream_udp import CameraStream
    cam = CameraStream()                    # SIYI A8 mini over the HM30 link
    frame, ts = cam.read()                  # newest frame + the time it was received (time.time())

Sources:
  * RTSP URL      -> PyAV, low-delay decoder, auto-reconnect, in its OWN PROCESS (see below)
  * camera index  -> OpenCV DirectShow, MJPG                      (same as the QR matcher)
  * video file    -> OpenCV, paced to the file's own FPS so it behaves like a live camera
                     (added for offline / SITL tests; loop=True restarts it at the end)
  * anything else -> OpenCV FFmpeg with nobuffer/low_delay        (same as the QR matcher)

RTSP in its own process: the decoder runs in a child python (this file, "--worker"), so YOLO, video
writers, the display and every other thread of the mission can never starve it through the GIL. The
child writes each decoded frame into shared memory (3 slots, seqlock); read() copies the newest one out
once per new frame. If the child dies it is restarted; if this process dies the child exits by itself
(heartbeat). If the child cannot be started the stream falls back to a reader thread in this process.

NOTE: ts is the time the frame was DECODED on the laptop, not the time the camera took it.
The encoder + HM30 radio delay (typically 150-300 ms) is not included in frame age.
"""
import os
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory

import cv2
import numpy as np

try:
    import av
except ImportError:                               # only needed for RTSP
    av = None


def quiet_decoder():
    """Hide the H.265 decoder's "Could not find ref with POC n / Error constructing the frame RPS" lines.
    They are normal: after (re)connecting, frames that refer to frames sent before the first keyframe
    cannot be decoded and are dropped (the SIYI stream has a keyframe every ~2 s).
    Called before every connect, because importing torchvision (YOLO) turns PyAV logging back on."""
    av.logging.set_level(None)
    av.logging.set_libav_level(av.logging.PANIC)  # (set_level(FATAL) actually turned PyAV's logging ON)


if av is not None:
    quiet_decoder()

# =====================================================================
# DEFAULTS  (same values as qr_hybrid_matcher_fast.py)
# =====================================================================
CAMERA_SOURCE = "rtsp://192.168.144.25:8554/main.264"   # SIYI gimbal camera. 0 = laptop webcam
FRAME_WIDTH = 1280          # asked from a webcam (RTSP keeps the camera's own size)
FRAME_HEIGHT = 720

VIDEO_EXTS = (".mp4", ".avi", ".mkv", ".mov", ".m4v", ".h264", ".264", ".ts")

AV_OPTIONS = {
    "rtsp_transport": "udp",            # TCP freezes the WHOLE stream on one lost radio packet (HM30)
    "buffer_size": "4194304",           # 4 MB socket buffer: Windows' default (64 KB) overflows on a keyframe burst
    "fflags": "nobuffer",
    "flags": "low_delay",
    "max_delay": "0",
    "reorder_queue_size": "0",          # do not wait for late UDP packets to put them in order
    "probesize": "32768",
    "analyzeduration": "0",
}
# (open, read) timeouts: a stalled stream raises after 1.5 s and is reopened; stall + retry
# + reconnect + first keyframe must fit inside the missions' 5 s camera-lost abort
AV_TIMEOUT = (30.0, 1.5)
RECONNECT_WAIT_S = 0.2

# ---------------------------------------------------------------------
# shared memory layout (RTSP reader process -> this process)
#   header (1024 B): int64[64] at 0, float64[16] at 512, error text (256 B) at 640
#   then N_SLOTS frame slots of MAX_W * MAX_H * 3 bytes (BGR)
# ---------------------------------------------------------------------
MAX_W, MAX_H = 3840, 2160                         # largest frame the slots can hold
N_SLOTS = 3
HDR_BYTES = 1024
SLOT_BYTES = MAX_W * MAX_H * 3
ERR_OFF, ERR_LEN = 640, 256
# int64 header
I_LATEST, I_COUNT, I_STOP = 0, 1, 2               # newest slot (-1 = none), frames published, stop request
I_VER, I_NUM, I_H, I_W = 8, 12, 16, 20            # per slot (N_SLOTS entries each): seqlock version (odd = being
                                                  #   written), frame number, height, width
# float64 header
F_FPS, F_HB, F_TS = 0, 1, 2                       # stream fps, parent heartbeat (time.time()), per-slot arrival time
HB_TIMEOUT_S = 10.0                               # no parent heartbeat this long -> the reader process exits
                                                  #   (generous: a long GIL hold in the parent must not kill it)


class _Shared:
    """numpy views onto the shared block (same code on both sides)."""

    def __init__(self, shm):
        self.shm = shm
        self.i = np.ndarray((64,), np.int64, shm.buf, 0)
        self.f = np.ndarray((16,), np.float64, shm.buf, 512)

    def slot(self, k, h, w):
        return np.ndarray((h, w, 3), np.uint8, self.shm.buf, HDR_BYTES + k * SLOT_BYTES)

    def set_error(self, text):
        raw = text.encode("utf-8", "replace")[:ERR_LEN - 1]
        self.shm.buf[ERR_OFF:ERR_OFF + ERR_LEN] = raw.ljust(ERR_LEN, b"\0")

    def get_error(self):
        raw = bytes(self.shm.buf[ERR_OFF:ERR_OFF + ERR_LEN]).split(b"\0", 1)[0]
        return raw.decode("utf-8", "replace") or None

    def close(self):
        self.i = self.f = None                    # exported pointers must go before shm.close()
        try:
            self.shm.close()
        except BufferError:
            pass


class CameraStream:
    """Background reader that always holds the newest frame (no RTSP lag buffer).

    read() never blocks: it returns (frame, ts) of the newest frame, or (None, 0.0) before the first one.
    Old frames are simply overwritten, so a slow consumer never builds up latency.
    """

    def __init__(self, src=CAMERA_SOURCE, width=FRAME_WIDTH, height=FRAME_HEIGHT, loop=False, use_process=True):
        self.src = src
        self.width, self.height = width, height
        self.loop = loop
        self._fps, self._error = 0.0, None
        self.eof = False                            # video file finished (loop=False)
        self._frame_count = 0                       # frames received since start
        self.lock, self.frame, self.ts = threading.Lock(), None, 0.0
        self._stop = threading.Event()
        self.cap = None
        self._sh = self._shm = self._proc = None    # RTSP reader process (None = reading in this process)
        self._proc_error = None
        self._seen = 0                              # frame number of self.frame in process mode

        s = str(src)
        is_idx = s.isdigit()
        if not is_idx and s.startswith("rtsp"):
            if av is None:
                raise RuntimeError("RTSP needs PyAV:  pip install av")
            self.url = s
            if use_process and self._start_process():
                return
            target = self._loop_av                  # connects in the background; no waiting here
        elif not is_idx and os.path.isfile(s) and s.lower().endswith(VIDEO_EXTS):
            self.cap = cv2.VideoCapture(s)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open video file {s!r}")
            file_fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.file_period = 1.0 / file_fps if 1.0 <= file_fps <= 240.0 else 1.0 / 30.0
            target = self._loop_file
        else:
            if is_idx:
                self.cap = cv2.VideoCapture(int(s), cv2.CAP_DSHOW)
                if not self.cap.isOpened():
                    self.cap = cv2.VideoCapture(int(s))
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            else:
                os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS",
                                      "rtsp_transport;udp|fflags;nobuffer|flags;low_delay")
                self.cap = cv2.VideoCapture(s, cv2.CAP_FFMPEG)
            if not self.cap.isOpened():
                raise RuntimeError(f"Cannot open camera {src!r}. Use 0, 1, 2 ... or an RTSP URL, "
                                   f"or close other apps using the camera.")
            target = self._loop
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()

    # ---------------------------------------------------------------- stats (header in process mode)
    @property
    def fps(self):
        return self._fps if self._sh is None else float(self._sh.f[F_FPS])

    @fps.setter
    def fps(self, value):
        self._fps = value

    @property
    def frame_count(self):
        return self._frame_count if self._sh is None else int(self._sh.i[I_COUNT])

    @frame_count.setter
    def frame_count(self, value):
        self._frame_count = value

    @property
    def error(self):
        if self._sh is None:
            return self._error
        return self._sh.get_error() or self._proc_error

    @error.setter
    def error(self, value):
        self._error = value

    # ---------------------------------------------------------------- readers
    def _publish(self, img):
        with self.lock:
            self.frame, self.ts = img, time.time()
            self.frame_count += 1

    def _tick(self, count, start):
        """Update the measured camera/stream FPS once per second."""
        elapsed = time.perf_counter() - start
        if elapsed >= 1.0:
            self.fps = count / elapsed
            return 0, time.perf_counter()
        return count, start

    def _loop(self):
        count, start = 0, time.perf_counter()
        while not self._stop.is_set():
            ok, f = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            self._publish(f)
            count, start = self._tick(count + 1, start)

    def _loop_file(self):
        """Play a video file at its real frame rate (frames the consumer misses are dropped, as live)."""
        count, start = 0, time.perf_counter()
        next_t = time.perf_counter()
        while not self._stop.is_set():
            ok, f = self.cap.read()
            if not ok:
                if self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.eof = True
                return
            next_t += self.file_period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.perf_counter()        # fell behind: don't try to catch up
            self._publish(f)
            count, start = self._tick(count + 1, start)

    def _loop_av(self):
        """Decode the RTSP stream in this process (fallback); if it stalls or drops, reconnect instead of freezing."""
        while not self._stop.is_set():
            container = None
            try:
                quiet_decoder()
                container = av.open(self.url, options=AV_OPTIONS, timeout=AV_TIMEOUT)
                stream = container.streams.video[0]
                stream.thread_type = "SLICE"                # frame threading holds back several frames
                stream.codec_context.flags |= 0x00080000    # AV_CODEC_FLAG_LOW_DELAY
                count, start = 0, time.perf_counter()
                for decoded in container.decode(stream):
                    if self._stop.is_set():
                        break
                    self._publish(decoded.to_ndarray(format="bgr24"))
                    self.error = None
                    count, start = self._tick(count + 1, start)
            except Exception as exc:
                self.error = str(exc)
                print(f"[STREAM] {exc} - reconnecting")
            finally:
                if container is not None:
                    container.close()
            if not self._stop.is_set():
                time.sleep(RECONNECT_WAIT_S)

    # ---------------------------------------------------------------- RTSP reader process
    def _start_process(self):
        """Create the shared block, start the reader process and its monitor thread. False = not possible."""
        try:
            self._shm = shared_memory.SharedMemory(create=True, size=HDR_BYTES + N_SLOTS * SLOT_BYTES)
            sh = _Shared(self._shm)
            sh.i[:] = 0
            sh.i[I_LATEST] = -1
            sh.f[:] = 0.0
            sh.f[F_HB] = time.time()
            sh.set_error("")
            self._sh = sh
            self._spawn()
        except Exception as exc:
            print(f"[STREAM] reader process not available ({exc!r}) - reading in this process")
            self._teardown_shared()
            return False
        self._thread = threading.Thread(target=self._monitor, daemon=True)
        self._thread.start()
        return True

    def _spawn(self):
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0   # Ctrl-C stops the mission, not the reader
        self._proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", self._shm.name, self.url],
                                      creationflags=flags)

    def _monitor(self):
        """Parent side: heartbeat for the reader, and restart it if it dies."""
        while not self._stop.wait(0.25):
            self._sh.f[F_HB] = time.time()
            if self._proc.poll() is None:
                continue
            self._proc_error = f"camera reader process exited (code {self._proc.returncode})"
            print(f"[STREAM] {self._proc_error} - restarting")
            if self._stop.wait(0.5):
                return
            try:
                self._spawn()
                self._proc_error = None
            except Exception as exc:
                self._proc_error = f"camera reader process cannot restart: {exc!r}"

    def _teardown_shared(self):
        if self._sh is not None:
            self._sh.close()
            self._sh = None
        elif self._shm is not None:
            try:
                self._shm.close()
            except BufferError:
                pass
        if self._shm is not None:
            try:
                self._shm.unlink()                  # no-op on Windows (the block goes with the last handle)
            except (FileNotFoundError, OSError):
                pass
            self._shm = None

    def _read_shared(self):
        """Copy the newest frame out of the shared block, once per new frame (every consumer then gets the cache)."""
        sh = self._sh
        with self.lock:
            n = int(sh.i[I_COUNT])
            if n == 0 or n == self._seen:
                return self.frame, self.ts
            for _ in range(10):                     # seqlock: retry if the reader overwrote the slot while copying
                k = int(sh.i[I_LATEST])
                v1 = int(sh.i[I_VER + k])
                if v1 & 1:
                    time.sleep(0.001)
                    continue
                h, w = int(sh.i[I_H + k]), int(sh.i[I_W + k])
                img = np.array(sh.slot(k, h, w), copy=True)
                ts, num = float(sh.f[F_TS + k]), int(sh.i[I_NUM + k])
                if int(sh.i[I_VER + k]) == v1:
                    self.frame, self.ts, self._seen = img, ts, num
                    break
            return self.frame, self.ts

    # ---------------------------------------------------------------- API
    def read(self):
        """Newest frame and the time.time() it arrived. (None, 0.0) until the first frame."""
        if self._sh is not None:
            return self._read_shared()
        with self.lock:
            return self.frame, self.ts

    def age(self):
        """Seconds since the newest frame arrived (inf before the first frame)."""
        if self._sh is not None:
            sh = self._sh
            if int(sh.i[I_COUNT]) == 0:
                return float("inf")
            return time.time() - float(sh.f[F_TS + int(sh.i[I_LATEST])])
        with self.lock:
            return float("inf") if self.frame is None else time.time() - self.ts

    def wait_first_frame(self, timeout=15.0):
        """Block until a frame arrives. Returns True on success."""
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.read()[0] is not None:
                return True
            if self.eof:
                return False
            time.sleep(0.02)
        return False

    def release(self):
        self._stop.set()
        if self._shm is not None:                   # RTSP reader process
            if self._sh is not None:
                self._sh.i[I_STOP] = 1
            self._thread.join(timeout=1.0)
            if self._proc is not None:
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            self._teardown_shared()
            return
        self._thread.join(timeout=1.0)              # the PyAV thread may sit in a read for up to 10 s;
        if self.cap is not None:                    # it is a daemon, so it cannot keep Python alive
            self.cap.release()


# =====================================================================
# RTSP READER PROCESS  (python camera_stream.py --worker <shared memory name> <url>)
# =====================================================================
def _worker_main(shm_name, url):
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)    # only the parent decides when this process ends
    sh = _Shared(shared_memory.SharedMemory(name=shm_name))

    def watchdog():
        while True:
            time.sleep(0.5)
            if sh.i[I_STOP] or time.time() - sh.f[F_HB] > HB_TIMEOUT_S:
                os._exit(0)                         # asked to stop, or the parent is gone

    threading.Thread(target=watchdog, daemon=True).start()

    n, count, start = int(sh.i[I_COUNT]), 0, time.perf_counter()
    had_error = False
    while True:
        container = None
        try:
            quiet_decoder()
            container = av.open(url, options=AV_OPTIONS, timeout=AV_TIMEOUT)
            stream = container.streams.video[0]
            stream.thread_type = "SLICE"                # frame threading holds back several frames
            stream.codec_context.flags |= 0x00080000    # AV_CODEC_FLAG_LOW_DELAY
            count, start = 0, time.perf_counter()
            for decoded in container.decode(stream):
                img = decoded.to_ndarray(format="bgr24")
                h, w = img.shape[:2]
                if h > MAX_H or w > MAX_W:
                    raise RuntimeError(f"frame {w}x{h} is larger than the shared slots ({MAX_W}x{MAX_H})")
                n += 1
                k = (int(sh.i[I_LATEST]) + 1) % N_SLOTS
                sh.i[I_VER + k] += 1                    # odd: slot is being written
                np.copyto(sh.slot(k, h, w), img)
                sh.i[I_H + k], sh.i[I_W + k], sh.i[I_NUM + k] = h, w, n
                sh.f[F_TS + k] = time.time()
                sh.i[I_VER + k] += 1                    # even: slot is complete
                sh.i[I_LATEST] = k
                sh.i[I_COUNT] = n
                if had_error:
                    sh.set_error("")
                    had_error = False
                count += 1
                elapsed = time.perf_counter() - start
                if elapsed >= 1.0:
                    sh.f[F_FPS] = count / elapsed
                    count, start = 0, time.perf_counter()
        except Exception as exc:
            sh.set_error(str(exc))
            had_error = True
            print(f"[STREAM] {exc} - reconnecting", flush=True)
        finally:
            if container is not None:
                container.close()
        time.sleep(RECONNECT_WAIT_S)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "--worker":
        _worker_main(sys.argv[2], sys.argv[3])
        sys.exit(0)
    # quick check:  python camera_stream.py [source]
    cam = CameraStream(sys.argv[1] if len(sys.argv) > 1 else CAMERA_SOURCE)
    print("waiting for the first frame ...")
    if not cam.wait_first_frame(30):
        sys.exit(f"no frame ({cam.error})")
    last = 0.0
    while True:
        f, ts = cam.read()
        if ts != last:
            last = ts
            cv2.putText(f, f"{cam.fps:4.1f} fps  age {1000 * cam.age():3.0f} ms", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("camera_stream", f)
        if cv2.waitKey(1) & 0xFF == ord("q") or cam.eof:
            break
    cam.release()
    cv2.destroyAllWindows()
