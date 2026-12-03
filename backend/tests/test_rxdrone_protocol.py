import socket
import struct
import threading
import time
import unittest

from models.cooingdv_rc import CooingdvRcModel
from models.rxdrone_video_model import RxdroneVideoModel
from protocols.rxdrone_rc_protocol_adapter import RxdroneRcProtocolAdapter
from protocols.rxdrone_video_protocol import RxdroneVideoProtocolAdapter
from utils.cooingdv_jieli_ctp import split_ctp_packets

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - OpenCV is a backend requirement
    cv2 = None


def _slice(seq, frame, offset, chunk, ptype=2):
    """One slice as libjl_player parses it: <type u8><0><len u16><seq><size><offset><ts>."""
    data = frame[offset : offset + chunk]
    return struct.pack("<BBHIIII", ptype, 0, len(data), seq, len(frame), offset, 0) + data


def _jpeg(size):
    return b"\xff\xd8\xff\xe0" + bytes((i * 7) & 0xFF for i in range(size - 6)) + b"\xff\xd9"


def _xor(data):
    checksum = 0
    for value in data:
        checksum ^= value
    return checksum


class RxdroneRcProtocolTests(unittest.TestCase):
    def setUp(self):
        self.adapter = RxdroneRcProtocolAdapter()  # disabled: never opens a socket
        self.model = CooingdvRcModel()

    def test_neutral_packet_matches_stock_app(self):
        packet = self.adapter.build_control_packet(self.model)
        self.assertEqual(packet.hex(" "), "66 14 80 80 80 80 00 00 00 00 00 00 00 00 00 00 00 00 00 99")

    def test_packets_verified_on_the_drone(self):
        # captured from the working HY test on 2026-12-03
        self.assertEqual(
            self.adapter.build_packet(128, 128, 220, 128, 0, 0).hex(" "),
            "66 14 80 80 dc 80 00 00 00 00 00 00 00 00 00 00 00 00 5c 99",
        )
        self.assertEqual(
            self.adapter.build_packet(128, 128, 128, 128, 0x02, 0).hex(" "),
            "66 14 80 80 80 80 02 00 00 00 00 00 00 00 00 00 00 00 02 99",
        )

    def test_takeoff_is_held_then_cleared(self):
        self.model.takeoff()
        for packet in (self.adapter.build_control_packet(self.model), self.adapter.build_control_packet(self.model)):
            self.assertEqual(len(packet), 20)
            self.assertEqual(packet[6], 0x01)
            self.assertEqual(packet[18], _xor(packet[2:18]))

        self.adapter._oneshot_until = 0
        self.assertEqual(self.adapter.build_control_packet(self.model)[6], 0)

    def test_land_uses_takeoff_bit(self):
        self.model.land()
        self.assertEqual(self.adapter.build_control_packet(self.model)[6], 0x01)

    def test_gyro_and_headless_flags(self):
        self.model.calibrate_gyro()
        self.assertEqual(self.adapter.build_control_packet(self.model)[6], 0x04)
        self.model.toggle_headless()
        self.assertEqual(self.adapter.build_control_packet(self.model)[7], 0x01)

    def test_emergency_stop_overrides_other_flags(self):
        self.model.takeoff_flag = True
        self.model.stop_flag = True
        self.assertEqual(self.adapter.build_control_packet(self.model)[6], 0x02)

    def test_disabled_adapter_never_opens_socket(self):
        self.assertFalse(self.adapter.enabled)
        self.assertIsNone(self.adapter.sock)
        self.adapter.send_control_packet(b"\x66")  # must be a no-op

    # replies captured on the drone (logs/sensor_20261203_170847)
    REPLY_ZERO = bytes.fromhex("662a000000000000002a")
    REPLY_UP = bytes.fromhex("662a000007000700002a")
    REPLY_DOWN = bytes.fromhex("662a00fff3fff300002a")  # -13

    def test_parse_reply_vertical_speed(self):
        self.assertEqual(RxdroneRcProtocolAdapter.parse_reply(self.REPLY_ZERO), [0])
        self.assertEqual(RxdroneRcProtocolAdapter.parse_reply(self.REPLY_UP), [7])
        self.assertEqual(RxdroneRcProtocolAdapter.parse_reply(self.REPLY_DOWN), [-13])

    def test_parse_two_replies_in_one_datagram(self):
        self.assertEqual(RxdroneRcProtocolAdapter.parse_reply(self.REPLY_UP + self.REPLY_DOWN), [7, -13])

    def test_parse_ignores_other_data(self):
        for data in (b"", b"\x00", self.REPLY_UP[:9], bytes(10), bytes.fromhex("660f") + bytes(13)):
            self.assertEqual(RxdroneRcProtocolAdapter.parse_reply(data), [], data.hex())

    def test_handle_reply_keeps_latest_value(self):
        self.assertIsNone(self.adapter.telemetry()["vertical_speed"])
        self.adapter.handle_reply(self.REPLY_UP + self.REPLY_DOWN)
        t = self.adapter.telemetry()
        self.assertEqual(t["vertical_speed"], -13)
        self.assertEqual(t["reply_count"], 2)
        self.assertLess(t["last_reply_age_s"], 1.0)
        self.adapter.handle_reply(b"\x01\x02")  # unknown: ignored
        self.assertEqual(self.adapter.telemetry()["vertical_speed"], -13)

    def test_enabled_adapter_reads_replies_from_fake_drone(self):
        drone = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        drone.bind(("127.0.0.1", 0))
        drone.settimeout(2.0)
        port = drone.getsockname()[1]
        adapter = RxdroneRcProtocolAdapter("127.0.0.1", port, enabled=True)
        try:
            for _ in range(10):  # start-up zero bytes
                drone.recvfrom(64)
            adapter.send_control_packet(adapter.build_control_packet(self.model))
            packet, addr = drone.recvfrom(64)
            self.assertEqual(packet[6:8], b"\x00\x00")  # neutral, no flags
            drone.sendto(self.REPLY_UP + self.REPLY_DOWN, addr)
            deadline = time.time() + 2.0
            while adapter.vertical_speed is None and time.time() < deadline:
                time.sleep(0.02)
                adapter.send_control_packet(adapter.build_control_packet(self.model))
            self.assertEqual(adapter.vertical_speed, -13)
        finally:
            adapter.stop()
            drone.close()


class RxdroneVideoModelTests(unittest.TestCase):
    def setUp(self):
        self.model = RxdroneVideoModel()

    def test_full_plus_short_slice_in_one_datagram(self):
        # real case: seq 5, frame_size 3064 -> [hdr len 2964][2964][hdr len 100][100]
        jpeg = _jpeg(3064)
        datagram = _slice(5, jpeg, 0, 2964) + _slice(5, jpeg, 2964, 100)
        self.assertEqual(len(datagram), 3104)  # matches the captured datagram length
        self.assertEqual(self.model.feed(datagram), [jpeg])
        self.assertEqual(self.model.bad_packets, 0)

    def test_three_slices_no_header_leaks(self):
        jpeg = _jpeg(6136)
        datagram = _slice(11, jpeg, 0, 2964) + _slice(11, jpeg, 2964, 2964) + _slice(11, jpeg, 5928, 208)
        self.assertEqual(self.model.feed(datagram), [jpeg])

    def test_slices_in_separate_datagrams(self):
        jpeg = _jpeg(6000)
        self.assertEqual(self.model.feed(_slice(6, jpeg, 0, 2964)), [])
        self.assertEqual(self.model.feed(_slice(6, jpeg, 2964, 9999)), [jpeg])

    def test_stale_frames_dropped(self):
        f7, f8 = _jpeg(5000), _jpeg(5000)
        self.assertEqual(self.model.feed(_slice(7, f7, 0, 2964)), [])  # frame 7 never completes
        self.assertEqual(self.model.feed(_slice(8, f8, 2964, 9999)), [])
        self.assertEqual(self.model.feed(_slice(8, f8, 0, 2964)), [f8])
        self.assertEqual(self.model.dropped, 1)
        self.assertEqual(self.model.feed(_slice(7, f7, 2964, 9999)), [])  # late slice ignored

    def test_garbage_and_truncated_ignored(self):
        self.assertEqual(self.model.feed(b"short"), [])
        self.assertEqual(self.model.feed(struct.pack("<BBHIIII", 9, 0, 10, 1, 10, 0, 0) + b"x" * 10), [])
        self.assertEqual(self.model.feed(struct.pack("<BBHIIII", 2, 0, 500, 1, 500, 0, 0) + b"x" * 10), [])
        self.assertEqual(self.model.bad_packets, 3)

    def test_flagged_type_0x82_accepted(self):
        # the first frame of a real stream arrives with type 0x82
        jpeg = _jpeg(2552)
        self.assertEqual(self.model.feed(_slice(1, jpeg, 0, 2552, ptype=0x82)), [jpeg])

    def test_ingest_chunk_returns_video_frame(self):
        jpeg = _jpeg(2000)
        frame = self.model.ingest_chunk(payload=_slice(3, jpeg, 0, 2000))
        self.assertEqual(frame.data, jpeg)
        self.assertEqual(frame.format, "jpeg")
        self.assertEqual(frame.size, len(jpeg))


class RxdroneVideoProtocolTests(unittest.TestCase):
    @unittest.skipIf(cv2 is None, "OpenCV not installed")
    def test_rotation_90_clockwise(self):
        img = np.zeros((320, 240, 3), np.uint8)
        img[:20, :20] = 255  # white square top-left
        jpeg = cv2.imencode(".jpg", img)[1].tobytes()

        adapter = RxdroneVideoProtocolAdapter("127.0.0.1", 1, 1, rotate=90)
        rotated = cv2.imdecode(np.frombuffer(adapter._rotate(jpeg), np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertEqual(rotated.shape, (240, 320))
        self.assertGreater(rotated[:20, -20:].mean(), 200)  # top-left moved to top-right
        self.assertEqual(RxdroneVideoProtocolAdapter("127.0.0.1", 1, 1, rotate=0)._rotate(jpeg), jpeg)

    def test_refuses_flight_topics(self):
        adapter = RxdroneVideoProtocolAdapter("127.0.0.1", 1, 1, rotate=0)
        for topic in ("FLYING_CTRL", "CONTROL_MODE"):
            with self.assertRaises(RuntimeError):
                adapter._send_ctp(topic)

    def test_end_to_end_with_fake_drone_on_localhost(self):
        ctp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ctp.bind(("127.0.0.1", 0))
        ctp.settimeout(3)
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.bind(("127.0.0.1", 0))
        video_port = probe.getsockname()[1]
        probe.close()

        adapter = RxdroneVideoProtocolAdapter("127.0.0.1", ctp.getsockname()[1], video_port, rotate=0)
        seen = []
        frames = [_jpeg(3000), _jpeg(7000), _jpeg(4500)]

        def fake_drone():
            while True:
                try:
                    data, _ = ctp.recvfrom(4096)
                except socket.timeout:
                    return
                topics = [topic for topic, _ in split_ctp_packets(data)[0]]
                seen.extend(topics)
                if "OPEN_RT_STREAM" in topics:
                    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    # small slices: WSL mirrored-mode loopback drops datagrams > ~1.5 KB
                    for i, frame in enumerate(frames):
                        for offset in range(0, len(frame), 1200):
                            out.sendto(_slice(100 + i, frame, offset, 1200), ("127.0.0.1", video_port))
                    out.close()
                    return

        thread = threading.Thread(target=fake_drone, daemon=True)
        thread.start()
        adapter.start()
        received = []
        deadline = time.time() + 3
        try:
            while time.time() < deadline and len(received) < 3:
                frame = adapter.get_frame(timeout=0.2)
                if frame:
                    received.append(frame.data)
        finally:
            adapter.stop()
            ctp.close()

        self.assertEqual(seen[:3], ["APP_ACCESS", "CLOSE_PULL_RT_STREAM", "OPEN_RT_STREAM"])
        self.assertFalse({"FLYING_CTRL", "CONTROL_MODE"} & set(seen))
        # the frame queue keeps only the newest 2 frames, so the first may be replaced
        self.assertTrue(received)
        self.assertEqual(received[-1], frames[-1])

    def test_switch_camera_with_fake_drone_on_localhost(self):
        """Front on port A, down camera on port B; switching closes one stream and
        opens the other, and packets from the inactive port are ignored."""
        ctp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        ctp.bind(("127.0.0.1", 0))
        ctp.settimeout(4)
        ports = []
        for _ in range(2):
            probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            probe.bind(("127.0.0.1", 0))
            ports.append(probe.getsockname()[1])
            probe.close()
        front_port, down_port = ports

        adapter = RxdroneVideoProtocolAdapter(
            "127.0.0.1", ctp.getsockname()[1], front_port, rear_video_port=down_port, rotate=0
        )
        front_jpeg, down_jpeg = _jpeg(2500), _jpeg(3500)
        seen = []
        stop = threading.Event()

        def send(port, frame, seq):
            out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            for offset in range(0, len(frame), 1200):
                out.sendto(_slice(seq, frame, offset, 1200), ("127.0.0.1", port))
            out.close()

        def fake_drone():
            active = None
            seq = 1
            while not stop.is_set():
                try:
                    ctp.settimeout(0.05)
                    data, _ = ctp.recvfrom(4096)
                    for topic, _ in split_ctp_packets(data)[0]:
                        seen.append(topic)
                        if topic == "OPEN_RT_STREAM":
                            active = "front"
                        elif topic == "OPEN_PULL_RT_STREAM":
                            active = "down"
                except socket.timeout:
                    pass
                except OSError:
                    return
                if active:
                    # the real drone streams one camera only; here both ports get
                    # their camera's image, to check the adapter ignores the inactive one
                    send(front_port, front_jpeg, seq)
                    send(down_port, down_jpeg, seq + 1)
                    seq += 2

        def frames_for(seconds):
            got = []
            deadline = time.time() + seconds
            while time.time() < deadline:
                frame = adapter.get_frame(timeout=0.1)
                if frame:
                    got.append(frame.data)
            return got

        def wait_for(expected):
            deadline = time.time() + 3
            while time.time() < deadline:
                frame = adapter.get_frame(timeout=0.2)
                if frame and frame.data == expected:
                    return True
            return False

        thread = threading.Thread(target=fake_drone, daemon=True)
        thread.start()
        adapter.start()
        try:
            self.assertTrue(wait_for(front_jpeg))
            got = frames_for(0.5)
            self.assertTrue(got)
            self.assertNotIn(down_jpeg, got)  # inactive port ignored
            self.assertEqual(adapter.switch_camera(), RxdroneVideoProtocolAdapter.CAMERA_DOWN)
            self.assertTrue(wait_for(down_jpeg))
            self.assertEqual(adapter.camera, RxdroneVideoProtocolAdapter.CAMERA_DOWN)
            got = frames_for(0.5)
            self.assertTrue(got)
            self.assertNotIn(front_jpeg, got)
            self.assertEqual(adapter.switch_camera(), RxdroneVideoProtocolAdapter.CAMERA_FRONT)
            self.assertTrue(wait_for(front_jpeg))
        finally:
            adapter.stop()
            stop.set()
            thread.join(timeout=1)
            ctp.close()

        opens = [t for t in seen if t.startswith(("OPEN_", "CLOSE_"))]
        self.assertEqual(
            opens[:6],
            ["CLOSE_PULL_RT_STREAM", "OPEN_RT_STREAM", "CLOSE_RT_STREAM",
             "OPEN_PULL_RT_STREAM", "CLOSE_PULL_RT_STREAM", "OPEN_RT_STREAM"],
        )

    def test_switch_camera_requested_toggles_before_session_applies_it(self):
        adapter = RxdroneVideoProtocolAdapter("127.0.0.1", 1, 1, rotate=0)
        self.assertEqual(adapter.switch_camera(), 1)
        self.assertEqual(adapter.switch_camera(), 0)
        self.assertEqual(adapter.camera, 0)  # not started: nothing applied yet
        with self.assertRaises(ValueError):
            RxdroneVideoProtocolAdapter("127.0.0.1", 1, 1, camera=2)


if __name__ == "__main__":
    unittest.main()
