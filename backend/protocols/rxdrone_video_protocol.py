"""
Video adapter for RxDrone / HF UFO drones (com.xaufohf.rxdrone; Jieli AC79 chip).

How the stock app gets video on 192.168.80.x (dev_desc.txt reports net_type=1):
  1. CTP over UDP to <drone>:2228:  APP_ACCESS, then OPEN_RT_STREAM {format,w,h,fps,rate}
  2. the drone pushes JPEG slices to the phone's UDP port 2224
     (no RTP and no SDP server, unlike cooingdv_jieli; see RxdroneVideoModel)
  3. CTP_KEEP_ALIVE (empty payload) keeps the session up; CLOSE_RT_STREAM stops it

Second camera (pointing down): OPEN_PULL_RT_STREAM / CLOSE_PULL_RT_STREAM, same
slice format, pushed to the phone's UDP port 2225. The drone streams one camera
at a time: to switch, close the current stream and open the other one
(switch_camera(); verified on the drone on 2026-12-03).

The camera is mounted sideways: frames arrive as 240x320 portrait and are
rotated (default 90 deg clockwise, RXDRONE_ROTATE) before being handed on.

This adapter sends only session/video CTP topics. It never touches flight control.
"""

from __future__ import annotations

import json
import logging
import os
import queue
import select
import socket
import struct
import threading
import time
from typing import Final, Optional

from models.rxdrone_video_model import RxdroneVideoModel
from models.video_frame import VideoFrame
from protocols.base_video_protocol import BaseVideoProtocolAdapter
from utils.cooingdv_jieli_ctp import build_ctp_packet, split_ctp_packets

logger = logging.getLogger(__name__)


class RxdroneVideoProtocolAdapter(BaseVideoProtocolAdapter):
    DEFAULT_DRONE_IP: Final = "192.168.80.1"
    DEFAULT_CTP_PORT: Final = 2228
    DEFAULT_VIDEO_PORT: Final = 2224
    DEFAULT_REAR_VIDEO_PORT: Final = 2225
    SWITCH_SETTLE_S: Final = 0.3
    KEEPALIVE_S: Final = 5.0
    NO_DATA_REOPEN_S: Final = 3.0
    NO_DATA_GIVEUP_S: Final = 15.0
    STATS_INTERVAL_S: Final = 5.0
    DUMP_SECONDS: Final = 30.0

    TOPIC_APP_ACCESS: Final = "APP_ACCESS"
    TOPIC_KEEP_ALIVE: Final = "CTP_KEEP_ALIVE"
    TOPIC_OPEN_RT_STREAM: Final = "OPEN_RT_STREAM"
    TOPIC_CLOSE_RT_STREAM: Final = "CLOSE_RT_STREAM"
    TOPIC_OPEN_PULL_RT_STREAM: Final = "OPEN_PULL_RT_STREAM"
    TOPIC_CLOSE_PULL_RT_STREAM: Final = "CLOSE_PULL_RT_STREAM"
    TOPIC_BAT_STATUS: Final = "BAT_STATUS"
    ALLOWED_TOPICS: Final = frozenset(
        {
            TOPIC_APP_ACCESS,
            TOPIC_KEEP_ALIVE,
            TOPIC_OPEN_RT_STREAM,
            TOPIC_CLOSE_RT_STREAM,
            TOPIC_OPEN_PULL_RT_STREAM,
            TOPIC_CLOSE_PULL_RT_STREAM,
        }
    )
    CAMERA_FRONT: Final = 0
    CAMERA_DOWN: Final = 1
    # camera -> (open topic, close topic)
    CAMERA_TOPICS: Final = {
        CAMERA_FRONT: (TOPIC_OPEN_RT_STREAM, TOPIC_CLOSE_RT_STREAM),
        CAMERA_DOWN: (TOPIC_OPEN_PULL_RT_STREAM, TOPIC_CLOSE_PULL_RT_STREAM),
    }

    FORMAT_JPEG: Final = 0
    ROTATE_CODES: Final = {
        90: "ROTATE_90_CLOCKWISE",
        180: "ROTATE_180",
        270: "ROTATE_90_COUNTERCLOCKWISE",
    }

    def __init__(
        self,
        drone_ip: str = DEFAULT_DRONE_IP,
        control_port: int = DEFAULT_CTP_PORT,
        video_port: int = DEFAULT_VIDEO_PORT,
        *,
        rear_video_port: int = DEFAULT_REAR_VIDEO_PORT,
        camera: int = CAMERA_FRONT,
        width: int = 640,
        height: int = 480,
        fps: int = 25,
        rotate: int = 90,
        jpeg_quality: int = 90,
        dump_dir: Optional[str] = None,
        debug: bool = False,
    ) -> None:
        super().__init__(drone_ip, control_port, video_port)
        if camera not in self.CAMERA_TOPICS:
            raise ValueError(f"camera must be 0 (front) or 1 (down), not {camera}")
        self.rear_video_port = rear_video_port
        self.camera = camera
        self.requested_camera = camera  # set by switch_camera(), applied by the session thread
        self.width = width
        self.height = height
        self.fps = fps
        self.rotate = rotate % 360
        self.jpeg_quality = jpeg_quality
        self.dump_dir = dump_dir
        self.debug = debug
        self.battery_level: Optional[int] = None

        self._cv2 = None
        self._np = None
        if self.rotate:
            if self.rotate not in self.ROTATE_CODES:
                raise ValueError(f"rotate must be 0, 90, 180 or 270, not {rotate}")
            try:
                import cv2
                import numpy as np

                self._cv2, self._np = cv2, np
            except ImportError:
                logger.warning("[rxdrone-video] OpenCV not available: rotation disabled")
                self.rotate = 0

        self.model = RxdroneVideoModel()
        self._running = threading.Event()
        self._threads: list[threading.Thread] = []
        self._ctp_sock: Optional[socket.socket] = None
        self._video_sock: Optional[socket.socket] = None
        self._rear_video_sock: Optional[socket.socket] = None
        self._switch_requested = threading.Event()
        self._frame_q: "queue.Queue[VideoFrame]" = queue.Queue(maxsize=2)
        self._packets = 0
        self._last_data = 0.0

    # ────────── lifecycle ────────── #
    def start(self) -> None:
        if self._running.is_set():
            return
        self._ctp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._ctp_sock.bind(("", 0))
        self._ctp_sock.settimeout(0.5)

        self._video_sock = self._open_video_socket(self.video_port)
        self._rear_video_sock = self._open_video_socket(self.rear_video_port)

        self._running.set()
        self._last_data = time.monotonic()
        for target, name in (
            (self._video_loop, "RxdroneVideoRx"),
            (self._ctp_loop, "RxdroneCtpRx"),
            (self._session_loop, "RxdroneSession"),
        ):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

        self._send_ctp(self.TOPIC_APP_ACCESS, {"type": "0", "ver": "1.0"})
        # a stream of the other camera left open (e.g. backend restarted) would
        # keep its camera even after our OPEN: close it first
        self._send_ctp(self.CAMERA_TOPICS[1 - self.camera][1], {"status": "1"})
        time.sleep(0.3)
        self.send_start_command()
        logger.info(
            "[rxdrone-video] started: CTP %s:%s, listening UDP %s (front) and %s (down), camera %s",
            self.drone_ip,
            self.control_port,
            self.video_port,
            self.rear_video_port,
            self.camera_name,
        )

    def stop(self) -> None:
        # _running may already be cleared by the session watchdog; clean up anyway
        if self._ctp_sock is None and self._video_sock is None:
            return
        for _, close_topic in self.CAMERA_TOPICS.values():
            self._send_ctp(close_topic, {"status": "1"})
        self._running.clear()
        for thread in self._threads:
            thread.join(timeout=1.5)
        self._threads.clear()
        for sock in (self._ctp_sock, self._video_sock, self._rear_video_sock):
            if sock:
                try:
                    sock.close()
                except OSError:
                    pass
        self._ctp_sock = self._video_sock = self._rear_video_sock = None
        logger.info(
            "[rxdrone-video] stopped (frames %d, dropped %d, bad %d)",
            self.model.completed,
            self.model.dropped,
            self.model.bad_packets,
        )

    def is_running(self) -> bool:
        return self._running.is_set()

    def get_frame(self, timeout: float = 1.0) -> Optional[VideoFrame]:
        try:
            return self._frame_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_packets(self) -> list[bytes]:
        return []

    @property
    def camera_name(self) -> str:
        return "front" if self.camera == self.CAMERA_FRONT else "down"

    def switch_camera(self) -> int:
        """Toggle front/down camera and return the camera requested.
        Non-blocking: the session thread closes the old stream and opens the new one."""
        self.requested_camera = (
            self.CAMERA_DOWN if self.requested_camera == self.CAMERA_FRONT else self.CAMERA_FRONT
        )
        self._switch_requested.set()
        return self.requested_camera

    # ────────── BaseVideoProtocolAdapter API ────────── #
    def send_start_command(self) -> None:
        self._send_ctp(
            self.CAMERA_TOPICS[self.camera][0],
            {
                "format": str(self.FORMAT_JPEG),
                "w": str(self.width),
                "h": str(self.height),
                "fps": str(self.fps),
                "rate": "0",
            },
        )

    def create_receiver_socket(self):
        return self._video_sock

    def handle_payload(self, payload: bytes) -> Optional[VideoFrame]:
        frame = self.model.ingest_chunk(payload=payload)
        if frame is None or not self.rotate:
            return frame
        return VideoFrame(
            frame.frame_id,
            self._rotate(frame.data),
            format_type=frame.format,
            timestamp=frame.timestamp,
        )

    # ────────── internals ────────── #
    @staticmethod
    def _open_video_socket(port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        except OSError:
            pass
        sock.bind(("", port))
        sock.setblocking(False)
        return sock

    def _do_switch(self) -> None:
        old, new = self.camera, self.requested_camera
        if new == old:  # e.g. two quick presses
            return
        self._send_ctp(self.CAMERA_TOPICS[old][1], {"status": "1"})
        time.sleep(self.SWITCH_SETTLE_S)
        self.model = RxdroneVideoModel()  # drop half-assembled frames of the old camera
        self.camera = new
        self._last_data = time.monotonic()  # give the new stream time before re-opening
        self.send_start_command()
        logger.info("[rxdrone-video] switched camera to %s", self.camera_name)

    def _rotate(self, jpeg: bytes) -> bytes:
        if not self.rotate or self._cv2 is None:
            return jpeg
        cv2 = self._cv2
        img = cv2.imdecode(self._np.frombuffer(jpeg, self._np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return jpeg
        img = cv2.rotate(img, getattr(cv2, self.ROTATE_CODES[self.rotate]))
        ok, encoded = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return encoded.tobytes() if ok else jpeg

    def _send_ctp(self, topic: str, params: Optional[dict[str, str]] = None) -> None:
        if topic not in self.ALLOWED_TOPICS:
            raise RuntimeError(f"rxdrone video adapter refuses topic {topic}")
        sock = self._ctp_sock
        if sock is None:
            return
        operation = None if topic == self.TOPIC_KEEP_ALIVE else "PUT"
        try:
            sock.sendto(
                build_ctp_packet(topic, params, operation=operation),
                (self.drone_ip, self.control_port),
            )
        except OSError as exc:
            logger.debug("[rxdrone-video] send %s failed: %s", topic, exc)
            return
        if self.debug and topic != self.TOPIC_KEEP_ALIVE:
            logger.debug("[rxdrone-video] TX %s %s", topic, params)

    def _open_dump(self):
        """Optional raw capture for debugging: <len u32 LE><datagram> records."""
        if not self.dump_dir:
            return None
        try:
            os.makedirs(self.dump_dir, exist_ok=True)
            return open(os.path.join(self.dump_dir, f"rxdrone_udp_{int(time.time())}.bin"), "wb")
        except OSError as exc:
            logger.warning("[rxdrone-video] cannot dump packets: %s", exc)
            return None

    def _push_frame(self, frame: VideoFrame) -> None:
        try:
            self._frame_q.put_nowait(frame)
        except queue.Full:
            try:
                self._frame_q.get_nowait()
            except queue.Empty:
                pass
            self._frame_q.put_nowait(frame)

    def _video_loop(self) -> None:
        stats_t = time.monotonic()
        stats_frames = 0
        dump = self._open_dump()
        dump_until = time.monotonic() + self.DUMP_SECONDS
        try:
            front, down = self._video_sock, self._rear_video_sock
            while self._running.is_set():
                try:
                    ready, _, _ = select.select([front, down], [], [], 0.5)
                except (OSError, ValueError):
                    break
                packet = None
                for sock in ready:
                    try:
                        data, _ = sock.recvfrom(65535)
                    except BlockingIOError:
                        continue
                    except OSError:
                        return
                    # one camera at a time: ignore stragglers from the other port
                    if (sock is front) == (self.camera == self.CAMERA_FRONT):
                        packet = data
                if packet is None:
                    continue
                now = time.monotonic()
                if dump:
                    if now < dump_until:
                        dump.write(struct.pack("<I", len(packet)) + packet)
                    else:
                        dump.close()
                        dump = None
                self._packets += 1
                self._last_data = now
                frame = self.handle_payload(packet)
                if frame is not None:
                    stats_frames += 1
                    self._push_frame(frame)
                if now - stats_t >= self.STATS_INTERVAL_S:
                    logger.info(
                        "[rxdrone-video] %.1f fps, %d pkts total, frames %d, dropped %d, bad %d",
                        stats_frames / (now - stats_t),
                        self._packets,
                        self.model.completed,
                        self.model.dropped,
                        self.model.bad_packets,
                    )
                    stats_t, stats_frames = now, 0
        finally:
            if dump:
                dump.close()

    def _ctp_loop(self) -> None:
        while self._running.is_set():
            try:
                data, _ = self._ctp_sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break
            for topic, body in split_ctp_packets(data)[0]:
                if topic == self.TOPIC_KEEP_ALIVE and not self.debug:
                    continue
                if self.debug or topic in (
                    self.TOPIC_APP_ACCESS,
                    self.TOPIC_OPEN_RT_STREAM,
                    self.TOPIC_CLOSE_RT_STREAM,
                    self.TOPIC_OPEN_PULL_RT_STREAM,
                    self.TOPIC_CLOSE_PULL_RT_STREAM,
                    self.TOPIC_BAT_STATUS,
                ):
                    logger.info("[rxdrone-video] RX %s %s", topic, body)
                if topic == self.TOPIC_BAT_STATUS:
                    try:
                        self.battery_level = int(json.loads(body)["param"]["level"])
                    except (ValueError, KeyError, TypeError):
                        pass

    def _session_loop(self) -> None:
        last_keepalive = time.monotonic()
        last_reopen = 0.0
        while self._running.is_set():
            if self._switch_requested.wait(0.5):
                self._switch_requested.clear()
                self._do_switch()
                last_reopen = time.monotonic()
            now = time.monotonic()
            if now - last_keepalive >= self.KEEPALIVE_S:
                self._send_ctp(self.TOPIC_KEEP_ALIVE)
                last_keepalive = now
            idle = now - self._last_data
            if idle >= self.NO_DATA_GIVEUP_S:
                logger.warning("[rxdrone-video] no video for %.0fs; restarting adapter", idle)
                self._running.clear()  # VideoReceiverService will recreate us
                return
            if idle >= self.NO_DATA_REOPEN_S and now - last_reopen >= self.NO_DATA_REOPEN_S:
                logger.info(
                    "[rxdrone-video] no video for %.1fs, re-sending %s",
                    idle,
                    self.CAMERA_TOPICS[self.camera][0],
                )
                self.send_start_command()
                last_reopen = now
