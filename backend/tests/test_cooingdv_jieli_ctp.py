import unittest

from utils.cooingdv_jieli_ctp import build_ctp_packet, parse_ctp_packet, split_ctp_packets
from protocols.cooingdv_jieli_rc_protocol_adapter import CooingdvJieliRcProtocolAdapter
from models.cooingdv_rc import CooingdvRcModel


class CooingdvJieliCtpTests(unittest.TestCase):
    def test_builds_little_endian_ctp_packet(self):
        packet = build_ctp_packet("CONTROL_MODE", {"state": "1"})

        self.assertTrue(packet.startswith(b"CTP:"))
        topic_len = int.from_bytes(packet[4:6], "little")
        self.assertEqual(topic_len, len("CONTROL_MODE"))
        self.assertEqual(packet[6 : 6 + topic_len], b"CONTROL_MODE")

        topic, payload = parse_ctp_packet(packet)
        self.assertEqual(topic, "CONTROL_MODE")
        self.assertEqual(payload, {"op": "PUT", "param": {"state": "1"}})

    def test_flying_control_payload_preserves_tc_bytes(self):
        model = CooingdvRcModel()
        model.roll = 128
        model.pitch = 129
        model.throttle = 130
        model.yaw = 131
        model.stop_flag = True

        adapter = CooingdvJieliRcProtocolAdapter.__new__(CooingdvJieliRcProtocolAdapter)
        payload = adapter._build_flying_payload(model)

        expected_checksum = 128 ^ 129 ^ 130 ^ 131 ^ 0x04
        self.assertEqual(payload, [102, 128, 129, 130, 131, 4, expected_checksum, 153])

        packet = build_ctp_packet("FLYING_CTRL", {f"BYTE{i}": str(v) for i, v in enumerate(payload)})
        topic, body = parse_ctp_packet(packet)
        self.assertEqual(topic, "FLYING_CTRL")
        self.assertEqual(body["op"], "PUT")
        self.assertEqual(body["param"]["BYTE0"], "102")
        self.assertEqual(body["param"]["BYTE7"], "153")

    def test_no_operation_builds_empty_payload(self):
        packet = build_ctp_packet("CTP_KEEP_ALIVE", operation=None)
        self.assertEqual(packet, b"CTP:" + (14).to_bytes(2, "little") + b"CTP_KEEP_ALIVE" + bytes(4))

    def test_split_handles_multiple_messages_and_remainder(self):
        first = build_ctp_packet("OPEN_RT_STREAM", {"w": "640"})
        second = build_ctp_packet("CTP_KEEP_ALIVE", operation=None)
        partial = build_ctp_packet("BAT_STATUS", {"level": "3"})

        messages, rest = split_ctp_packets(b"junk" + first + second + partial[:9])
        self.assertEqual(
            messages,
            [("OPEN_RT_STREAM", '{"op":"PUT","param":{"w":"640"}}'), ("CTP_KEEP_ALIVE", "")],
        )
        self.assertEqual(rest, partial[:9])

        messages, rest = split_ctp_packets(rest + partial[9:])
        self.assertEqual(messages, [("BAT_STATUS", '{"op":"PUT","param":{"level":"3"}}')])
        self.assertEqual(rest, b"")


if __name__ == "__main__":
    unittest.main()
