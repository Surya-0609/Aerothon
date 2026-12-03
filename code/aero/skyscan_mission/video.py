"""
video.py  --  low-latency RTSP reader for the SIYI A8 mini.

Two backends with the same interface (ready / get / close / name / rx_fps / frame_age):
  * PyAV   (VIDEO_BACKEND "pyav", used by "auto" when `pip install av` is done):
           FFmpeg with no input buffering, no RTP reorder queue (default 500 ms on UDP!) and
           slice-threaded decoding (frame threading holds back one frame per decoder thread,
           which alone is 0.3-0.5 s on a 12-16 thread laptop).
  * OpenCV (VIDEO_BACKEND "opencv"): cv2.VideoCapture(CAP_FFMPEG) with the same FFmpeg options as
           far as OpenCV passes them through. Fallback when PyAV is missing.
Both read in their own thread and keep ONLY the newest frame, so a slow detector never builds a
queue of old frames. A dropped stream is reopened automatically.

VIDEO_READER_PROCESS = True (default): that reader runs in a CHILD python process (this file, "--worker")
and hands every frame over in shared memory (3 slots, seqlock). The detector, the display and the MAVLink
loop then can never starve the decoder through the GIL -- in the final QR flights of 27-10 a starved
in-process reader froze the SIYI stream right after take-off. The child is restarted if it dies and exits
by itself if this process goes away (heartbeat). If it cannot be started, the reader runs in a thread here.

get() returns (t_capture, t_rx, bgr_image) with t_capture = t_rx - VIDEO_LATENCY_S (monotonic clock).

Changes in this version (loss handling; the decode / latency path is untouched):
  * open / read timeouts and a time-based stall rule: a dead stream is noticed after ~STALL_S and reopened
    after REOPEN_DELAY_S. Before: the OpenCV reader had no read timeout (a blocked read() could last very
    long) and counted 40 failed reads, then slept 1 s.
  * "VIDEO LOST" / "VIDEO BACK" lines in the log (with the length of the gap).
  * frame_age(): seconds since the newest frame arrived (None before the first frame), so the mission can
    test CAMERA_LOST_S without relying on get() returning None.
  * PyAV only: prints once if frame.is_corrupt does not exist (the corrupt-frame filter would be silent),
    and optional SKIP_TO_KEYFRAME (off by default).
"""
import os
import subprocess
import sys
import threading
import time
from multiprocessing import shared_memory

import cv2
import numpy as np

LOW_DELAY = {
    "fflags": "nobuffer",
    "flags": "low_delay",
    "probesize": "32768",
    "analyzeduration": "0",
    # 4 MB socket receive buffer: Windows' default (~64 KB) overflows on a 1080p keyframe burst -> lost
    # packets -> grey blocks / smeared frames until the next keyframe (28-10 flight)
    "buffer_size": "4194304",
}

# ---- loss handling -------------------------------------------------------------------------------------
OPEN_TIMEOUT_S = 3.0        # opening the RTSP stream may block at most this long
READ_TIMEOUT_S = 1.5        # one frame read may block at most this long (OpenCV >= 4.5.2, PyAV)
STALL_S = 2.0               # stream was running, then no new frame for this long -> reopen
FIRST_FRAME_S = 4.0         # after (re)opening: wait this long for the first frame (it needs a keyframe)
REOPEN_DELAY_S = 0.3        # pause before reopening
LOST_LOG_S = 1.0            # no frame for this long -> "VIDEO LOST" line in the log
SKIP_TO_KEYFRAME = False    # PyAV only: after a corrupt frame, ignore frames until the next keyframe (the frames
                            # in between refer to the damaged one and can stay smeared without being flagged).
                            # Costs up to one keyframe interval without frames after each damaged frame, so
                            # bench-test it before enabling.


def ffmpeg_options(transport, jitter_s):
    """FFmpeg input options. jitter_s = how long RTP may wait for a late / reordered packet before the frame
    is decoded without it (0 = never wait: lowest delay, but every late radio packet corrupts a frame)."""
    o = dict(LOW_DELAY, rtsp_transport=transport, max_delay=str(int(jitter_s * 1e6)))
    if jitter_s <= 0:
        o["reorder_queue_size"] = "0"
    return o


def have_pyav():
    try:
        import av  # noqa: F401
        return True
    except ImportError:
        return False


def open_stream(cfg):
    """Pick the backend from cfg.VIDEO_BACKEND and start reading (in a reader process if
    cfg.VIDEO_READER_PROCESS)."""
    backend = cfg.VIDEO_BACKEND
    if backend == "auto":
        backend = "pyav" if have_pyav() else "opencv"
        if backend == "opencv":
            print("  video: PyAV not installed (pip install av) -> OpenCV reader, expect more latency")
    extra = (getattr(cfg, "VIDEO_JITTER_S", 0.1), getattr(cfg, "VIDEO_DROP_CORRUPT", True))
    if getattr(cfg, "VIDEO_READER_PROCESS", True):
        try:
            return ProcessStream(backend, cfg.CAMERA_RTSP_URL, cfg.VIDEO_LATENCY_S, cfg.VIDEO_RTSP_TRANSPORT, *extra)
        except Exception as e:
            print(f"  video: reader process not available ({e!r}) -- reading in this process")
    return BACKENDS[backend](cfg.CAMERA_RTSP_URL, cfg.VIDEO_LATENCY_S, cfg.VIDEO_RTSP_TRANSPORT, *extra)


class _Stream:
    name = "?"

    def __init__(self, url, latency, transport, jitter_s=0.1, drop_corrupt=True):
        self.url, self.latency, self.transport = url, latency, transport
        self.jitter_s, self.drop_corrupt = jitter_s, drop_corrupt
        self.n_corrupt, self.t_report = 0, time.monotonic()     # corrupt frames dropped since the last report
        self.latest = None               # (t_rx, raw frame)
        self.lock = threading.Lock()
        self.run = True
        self.n_rx, self.t_rate, self.rx_fps = 0, time.monotonic(), 0.0
        self.t_last = None               # arrival time of the newest frame (None until the first one)
        self.lost, self.t_lost = False, 0.0
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()
        self.wd = threading.Thread(target=self._watch, daemon=True)
        self.wd.start()

    def _put(self, raw):
        t = time.monotonic()
        with self.lock:
            self.latest = (t, raw)
            self.n_rx += 1
            if t - self.t_rate >= 1.0:
                self.rx_fps = self.n_rx / (t - self.t_rate)
                self.n_rx, self.t_rate = 0, t
            was_lost, t_lost = self.lost, self.t_lost
            self.lost = False
            self.t_last = t
        if was_lost:
            print(f"  video: VIDEO BACK at {time.strftime('%H:%M:%S')} after {t - t_lost:.1f} s")

    def _watch(self):
        """Log one line when frames stop and one when they return (the gap is easy to find after a flight)."""
        while self.run:
            time.sleep(0.25)
            t = time.monotonic()
            with self.lock:
                last = self.t_last
                if last is None or self.lost or t - last < LOST_LOG_S:
                    continue
                self.lost, self.t_lost = True, last
            print(f"  video: VIDEO LOST at {time.strftime('%H:%M:%S')} (no frame for {t - last:.1f} s)")

    def frame_age(self):
        """Seconds since the newest frame arrived; None before the first frame."""
        with self.lock:
            last = self.t_last
        return None if last is None else time.monotonic() - last

    def ready(self):
        with self.lock:
            return self.latest is not None

    def get(self):
        with self.lock:
            f, self.latest = self.latest, None
        if f is None:
            return None
        t, raw = f
        return t - self.latency, t, self._to_bgr(raw)

    def _to_bgr(self, raw):
        return raw

    def _report(self):
        """Every 5 s: how many corrupted frames (lost radio packets) were dropped."""
        t = time.monotonic()
        if t - self.t_report >= 5.0:
            if self.n_corrupt:
                print(f"  video: {self.n_corrupt} corrupted frames dropped in {t - self.t_report:.0f} s "
                      f"(packets lost on the radio link)")
            self.n_corrupt, self.t_report = 0, t

    def close(self):
        self.run = False


class PyAvStream(_Stream):
    name = "pyav"

    def _loop(self):
        import av
        opts = dict(ffmpeg_options(self.transport, self.jitter_s),
                    timeout=str(int(READ_TIMEOUT_S * 1e6)))              # socket timeout in us
        checked = False
        while self.run:
            suspect = False                           # only used with SKIP_TO_KEYFRAME
            try:
                with av.open(self.url, options=opts, timeout=(OPEN_TIMEOUT_S, READ_TIMEOUT_S)) as box:
                    vs = box.streams.video[0]
                    vs.thread_type = "SLICE"         # no frame-threading delay
                    for packet in box.demux(vs):
                        if not self.run:
                            return
                        try:
                            frames = packet.decode()
                        except av.error.FFmpegError:  # a damaged packet: skip it, keep the stream open
                            self.n_corrupt += 1
                            suspect = True
                            frames = []
                        for frame in frames:
                            if not checked:
                                checked = True
                                if not hasattr(frame, "is_corrupt"):
                                    print("  video (pyav): this PyAV version has no frame.is_corrupt -- "
                                          "the corrupt-frame filter does nothing")
                            if self.drop_corrupt and getattr(frame, "is_corrupt", False):
                                self.n_corrupt += 1   # decoded with missing data: smeared -> never detect on it
                                suspect = True
                                continue
                            if suspect and SKIP_TO_KEYFRAME and self.drop_corrupt:
                                if getattr(frame, "key_frame", False):
                                    suspect = False
                                else:
                                    self.n_corrupt += 1
                                    continue
                            self._put(frame)          # colour conversion only for frames we use (get)
                        self._report()
            except Exception as e:                    # av.error.*: stream dropped / not reachable
                if self.run:
                    print(f"  video (pyav): {type(e).__name__}: {e} -- reopening in {REOPEN_DELAY_S:g} s")
                    time.sleep(REOPEN_DELAY_S)

    def _to_bgr(self, raw):
        return raw.to_ndarray(format="bgr24")


class OpenCvStream(_Stream):
    name = "opencv"

    def _loop(self):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "|".join(       # (OpenCV cannot see corrupt frames)
            f"{k};{v}" for k, v in ffmpeg_options(self.transport, self.jitter_s).items())
        params = []
        if hasattr(cv2, "CAP_PROP_N_THREADS"):
            params += [cv2.CAP_PROP_N_THREADS, 1]
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):               # OpenCV >= 4.5.2: without these a blocked
            params += [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(OPEN_TIMEOUT_S * 1000)]   # open / read can last
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):               # a very long time on a dead link
            params += [cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(READ_TIMEOUT_S * 1000)]
        while self.run:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG, params)
            t_ok = time.monotonic()                  # time of the last good frame (or of the open)
            got = False                              # a frame arrived since this open
            while self.run and cap.isOpened():
                try:
                    ok, img = cap.read()
                except cv2.error:
                    break
                if ok:
                    t_ok, got = time.monotonic(), True
                    self._put(img)
                else:
                    if time.monotonic() - t_ok > (STALL_S if got else FIRST_FRAME_S):
                        break                        # time-based, so it does not depend on how long a read blocks
                    time.sleep(0.05)
            cap.release()
            if self.run:
                print(f"  video (opencv): stream lost -- reopening in {REOPEN_DELAY_S:g} s")
                time.sleep(REOPEN_DELAY_S)


BACKENDS = {"pyav": PyAvStream, "opencv": OpenCvStream}

# ---------------------------------------------------------------------------------------------------
# Reader process. Shared block: header (1024 B) + N_SLOTS BGR frame slots of MAX_W x MAX_H.
#   int64[16] at 0:    count, latest slot, stop, then per slot: version (odd = being written), height, width
#   float64[8] at 256: parent heartbeat, rx fps, then per slot: arrival time (time.time(), shared clock)
#   error text (256 B) at 512
# ---------------------------------------------------------------------------------------------------
MAX_W, MAX_H = 3840, 2160
N_SLOTS = 3
HDR_BYTES = 1024
SLOT_BYTES = MAX_W * MAX_H * 3
I_COUNT, I_LATEST, I_STOP, I_VER, I_H, I_W = 0, 1, 2, 3, 6, 9
F_HB, F_FPS, F_TS = 0, 1, 2
ERR_OFF, ERR_LEN = 512, 256
HB_TIMEOUT_S = 10.0             # no heartbeat from the mission this long -> the reader process exits


class _Shared:
    def __init__(self, shm):
        self.shm = shm
        self.i = np.ndarray((16,), np.int64, shm.buf, 0)
        self.f = np.ndarray((8,), np.float64, shm.buf, 256)

    def slot(self, k, h, w):
        return np.ndarray((h, w, 3), np.uint8, self.shm.buf, HDR_BYTES + k * SLOT_BYTES)

    def set_error(self, text):
        raw = text.encode("utf-8", "replace")[:ERR_LEN - 1]
        self.shm.buf[ERR_OFF:ERR_OFF + ERR_LEN] = raw.ljust(ERR_LEN, b"\0")

    def close(self):
        self.i = self.f = None                  # the numpy views must go before shm.close()
        try:
            self.shm.close()
        except BufferError:
            pass


class ProcessStream:
    """Same interface as _Stream (ready / get / close / name / rx_fps / frame_age); the backend runs in a child process."""

    def __init__(self, backend, url, latency, transport, jitter_s=0.1, drop_corrupt=True):
        self.name = f"{backend}, own process"
        self.backend, self.url, self.latency, self.transport = backend, url, latency, transport
        self.jitter_s, self.drop_corrupt = jitter_s, drop_corrupt
        self.lock = threading.Lock()
        self.run = True
        self._seen = 0                          # frame count of the last frame handed out by get()
        self.shm = shared_memory.SharedMemory(create=True, size=HDR_BYTES + N_SLOTS * SLOT_BYTES)
        self.sh = _Shared(self.shm)
        self.sh.i[:] = 0
        self.sh.i[I_LATEST] = -1
        self.sh.f[:] = 0.0
        self.sh.f[F_HB] = time.time()
        try:
            self._spawn()
        except Exception:
            self._free()
            raise
        self.th = threading.Thread(target=self._monitor, daemon=True)
        self.th.start()

    def _spawn(self):
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0   # Ctrl+C stops the mission only
        self.proc = subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker", self.shm.name,
                                      self.backend, self.url, self.transport, str(self.jitter_s),
                                      "1" if self.drop_corrupt else "0"], creationflags=flags)

    def _monitor(self):
        while self.run:
            self.sh.f[F_HB] = time.time()
            if self.proc.poll() is not None and self.run:
                print(f"  video: reader process exited (code {self.proc.returncode}) -- restarting")
                time.sleep(0.5)
                try:
                    self._spawn()
                except Exception as e:
                    print(f"  video: reader process cannot restart: {e!r}")
            time.sleep(0.25)

    @property
    def rx_fps(self):
        return float(self.sh.f[F_FPS]) if self.sh is not None else 0.0

    def ready(self):
        return self.sh is not None and int(self.sh.i[I_COUNT]) > 0

    def frame_age(self):
        """Seconds since the newest frame arrived in the reader process; None before the first frame."""
        sh = self.sh
        if sh is None or int(sh.i[I_COUNT]) == 0:
            return None
        k = int(sh.i[I_LATEST])
        if k < 0:
            return None
        return max(0.0, time.time() - float(sh.f[F_TS + k]))

    def get(self):
        sh = self.sh
        with self.lock:
            if sh is None:
                return None
            n = int(sh.i[I_COUNT])
            if n == 0 or n == self._seen:
                return None
            for _ in range(10):                 # seqlock: retry if the child rewrote the slot while we copied
                k = int(sh.i[I_LATEST])
                v1 = int(sh.i[I_VER + k])
                if v1 & 1:
                    time.sleep(0.001)
                    continue
                h, w = int(sh.i[I_H + k]), int(sh.i[I_W + k])
                img = np.array(sh.slot(k, h, w), copy=True)
                ts = float(sh.f[F_TS + k])
                if int(sh.i[I_VER + k]) == v1:
                    self._seen = n
                    t = time.monotonic() - max(0.0, time.time() - ts)     # wall clock -> monotonic
                    return t - self.latency, t, img
            return None

    def _free(self):
        if self.sh is not None:
            self.sh.close()
            self.sh = None
        try:
            self.shm.unlink()                   # no-op on Windows (the block goes with the last handle)
        except (FileNotFoundError, OSError):
            pass

    def close(self):
        if not self.run:
            return
        self.run = False
        self.sh.i[I_STOP] = 1
        self.th.join(timeout=1.0)
        try:
            self.proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        with self.lock:
            self._free()


def _worker_main(shm_name, backend, url, transport, jitter_s, drop_corrupt):
    """Child process: run the backend, copy every new frame into the shared block."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)        # only the mission decides when this ends
    try:
        shm = shared_memory.SharedMemory(name=shm_name, track=False)    # Python 3.13+
    except TypeError:
        shm = shared_memory.SharedMemory(name=shm_name)
    sh = _Shared(shm)

    def watchdog():
        while True:
            time.sleep(0.5)
            if sh.i[I_STOP] or time.time() - sh.f[F_HB] > HB_TIMEOUT_S:
                os._exit(0)                             # asked to stop, or the mission is gone

    threading.Thread(target=watchdog, daemon=True).start()
    s = BACKENDS[backend](url, 0.0, transport, float(jitter_s), drop_corrupt == "1")
    n = int(sh.i[I_COUNT])
    while True:
        f = s.get()
        if f is None:
            time.sleep(0.002)
            continue
        _, t_rx, img = f
        h, w = img.shape[:2]
        if h > MAX_H or w > MAX_W:
            sh.set_error(f"frame {w}x{h} larger than the shared slots ({MAX_W}x{MAX_H})")
            print(f"  video: frame {w}x{h} larger than {MAX_W}x{MAX_H} -- not passed on")
            time.sleep(1.0)
            continue
        k = (int(sh.i[I_LATEST]) + 1) % N_SLOTS
        sh.i[I_VER + k] += 1                            # odd: being written
        np.copyto(sh.slot(k, h, w), img)
        sh.i[I_H + k], sh.i[I_W + k] = h, w
        sh.f[F_TS + k] = time.time() - (time.monotonic() - t_rx)
        sh.i[I_VER + k] += 1                            # even: complete
        sh.i[I_LATEST] = k
        n += 1
        sh.i[I_COUNT] = n
        sh.f[F_FPS] = s.rx_fps


if __name__ == "__main__":
    if len(sys.argv) == 8 and sys.argv[1] == "--worker":
        _worker_main(*sys.argv[2:])
