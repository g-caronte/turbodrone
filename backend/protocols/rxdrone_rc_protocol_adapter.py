"""
RC adapter for RxDrone / HF UFO drones (com.xaufohf.rxdrone; Jieli AC79 chip).

On 192.168.80.x the app sends raw UDP stick packets to <drone>:3456 every 50 ms
and picks the packet format from dev_desc.txt "protocol_version". This drone has
no such field -> "-1" -> PROTOCOL_PLANE = 2 -> com.Util.protocol.ProtocolOfHY,
a 20-byte packet (verified on the drone on 2026-12-03: LEDs stop blinking,
motors/stop/calibration respond). It is the same layout research notes call
ProtocolOfQuanzhi; the 13-byte Protocol1 is NOT accepted by this firmware.

        66 14 roll pitch throttle yaw flag1 flag2 00x10 xor(bytes 2..17) 99

  - sticks: 0..255, 128 = centre
  - flag1: 0x01 take-off AND land (same bit, the drone toggles), 0x02 motor stop,
           0x04 gyro calibration, 0x08 flip
  - flag2: 0x01 headless
  - one-shot flags are held for ~1 s, then cleared (the app does the same)
  - on start the app sends a few single 0x00 bytes

SAFETY: nothing is sent unless RXDRONE_RC_ENABLED is true. While disabled the
adapter builds packets (so the UI and logs work) but never opens the socket.
"""

from __future__ import annotations

import logging
import socket
import time
from typing import Final, Optional

from models.cooingdv_rc import CooingdvRcModel
from protocols.base_protocol_adapter import BaseProtocolAdapter

logger = logging.getLogger(__name__)


class RxdroneRcProtocolAdapter(BaseProtocolAdapter):
    DEFAULT_DRONE_IP: Final = "192.168.80.1"
    DEFAULT_PORT: Final = 3456

    START_MARKER: Final = 0x66
    PACKET_LENGTH: Final = 0x14  # 20
    END_MARKER: Final = 0x99
    RESERVED_BYTES: Final = 10

    FLAG1_TAKEOFF_LAND: Final = 0x01
    FLAG1_EMERGENCY_STOP: Final = 0x02
    FLAG1_GYRO: Final = 0x04
    FLAG1_FLIP: Final = 0x08
    FLAG2_HEADLESS: Final = 0x01

    ONESHOT_HOLD_S: Final = 1.0
    STARTUP_ZERO_BYTES: Final = 10
    STARTUP_ZERO_INTERVAL_S: Final = 0.05
    DEBUG_LOG_INTERVAL_S: Final = 1.0

    def __init__(
        self,
        drone_ip: str = DEFAULT_DRONE_IP,
        control_port: int = DEFAULT_PORT,
        *,
        enabled: bool = False,
    ) -> None:
        self.drone_ip = drone_ip
        self.control_port = control_port
        self.enabled = enabled
        self.debug_packets = False
        self._oneshot = 0
        self._oneshot_until = 0.0
        self._pkt_counter = 0
        self._last_log = 0.0
        self.sock: Optional[socket.socket] = None

        if not self.enabled:
            logger.warning(
                "[rxdrone] RC DISABLED (set RXDRONE_RC_ENABLED=true to send flight commands). "
                "No packets will be sent to %s:%s.",
                drone_ip,
                control_port,
            )
            return

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.sock.bind(("", control_port))  # the app binds the same local port
        except OSError as exc:
            logger.warning(
                "[rxdrone] Could not bind local UDP port %s (%s); using ephemeral port.",
                control_port,
                exc,
            )
            self.sock.bind(("", 0))
        self.sock.setblocking(False)
        for _ in range(self.STARTUP_ZERO_BYTES):  # the app's start-up sequence
            self._raw_send(b"\x00")
            time.sleep(self.STARTUP_ZERO_INTERVAL_S)
        logger.warning("[rxdrone] RC ENABLED -> %s:%s", drone_ip, control_port)

    # ────────── packet building ────────── #
    def build_packet(self, roll: int, pitch: int, throttle: int, yaw: int, flag1: int, flag2: int) -> bytes:
        body = bytes([roll & 0xFF, pitch & 0xFF, throttle & 0xFF, yaw & 0xFF, flag1 & 0xFF, flag2 & 0xFF])
        body += bytes(self.RESERVED_BYTES)
        checksum = 0
        for value in body:
            checksum ^= value
        return bytes([self.START_MARKER, self.PACKET_LENGTH]) + body + bytes([checksum, self.END_MARKER])

    def build_control_packet(self, drone_model: CooingdvRcModel) -> bytes:
        self._collect_oneshots(drone_model)
        flag2 = self.FLAG2_HEADLESS if drone_model.headless_flag else 0
        return self.build_packet(
            self._clamp_axis(drone_model.roll),
            self._clamp_axis(drone_model.pitch),
            self._clamp_axis(drone_model.throttle),
            self._clamp_axis(drone_model.yaw),
            self._oneshot,
            flag2,
        )

    def _collect_oneshots(self, model: CooingdvRcModel) -> None:
        bits = 0
        if model.takeoff_flag or model.land_flag:
            bits |= self.FLAG1_TAKEOFF_LAND
        if model.stop_flag:
            bits |= self.FLAG1_EMERGENCY_STOP
        if model.flip_flag:
            bits |= self.FLAG1_FLIP
        if model.calibration_flag:
            bits |= self.FLAG1_GYRO
        self._clear_one_shot_flags(model)

        now = time.monotonic()
        if bits:
            # emergency stop wins over everything else
            self._oneshot = self.FLAG1_EMERGENCY_STOP if bits & self.FLAG1_EMERGENCY_STOP else bits
            self._oneshot_until = now + self.ONESHOT_HOLD_S
            logger.info(
                "[rxdrone] one-shot flags 0x%02X%s",
                self._oneshot,
                "" if self.enabled else " (RC disabled: not sent)",
            )
        elif self._oneshot and now > self._oneshot_until:
            self._oneshot = 0

    @staticmethod
    def _clear_one_shot_flags(model: CooingdvRcModel) -> None:
        model.takeoff_flag = False
        model.land_flag = False
        model.stop_flag = False
        model.flip_flag = False
        model.calibration_flag = False

    @staticmethod
    def _clamp_axis(value: float) -> int:
        return max(0, min(255, int(round(value))))

    # ────────── transport ────────── #
    def send_control_packet(self, packet: bytes) -> None:
        self._pkt_counter += 1
        if self.debug_packets:
            now = time.monotonic()
            if now - self._last_log >= self.DEBUG_LOG_INTERVAL_S:  # 1 line/s, not 20
                logger.debug(
                    "[rxdrone] #%05d %s%s",
                    self._pkt_counter,
                    packet.hex(" "),
                    "" if self.enabled else " (not sent)",
                )
                self._last_log = now
        self._raw_send(packet)
        self._drain()

    def _raw_send(self, data: bytes) -> None:
        if self.sock is None:
            return
        try:
            self.sock.sendto(data, (self.drone_ip, self.control_port))
        except OSError:
            pass

    def _drain(self) -> None:
        """The drone answers on this port (10-byte 66 2a ... status); don't let it pile up."""
        if self.sock is None:
            return
        try:
            while True:
                self.sock.recvfrom(2048)
        except OSError:
            pass

    def toggle_debug(self) -> bool:
        self.debug_packets = not self.debug_packets
        logger.info("[rxdrone] debug %s", "ON" if self.debug_packets else "OFF")
        return self.debug_packets

    def stop(self) -> None:
        if self.sock is None:
            return
        try:
            self.sock.close()
        except OSError:
            pass
        self.sock = None
