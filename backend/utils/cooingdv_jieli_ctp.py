from __future__ import annotations

import json
from typing import Mapping


CTP_SIGNATURE = b"CTP:"
OP_PUT = "PUT"


def build_ctp_packet(
    topic: str,
    params: Mapping[str, str] | None = None,
    *,
    operation: str | None = OP_PUT,
) -> bytes:
    """
    Build the Jieli CTP envelope used by KY FPV's DeviceClient backend.

    Format:
      CTP: + le16(topic_length) + topic + le32(json_length) + json

    With ``operation=None`` the payload is empty, like the Jieli SDK's
    SettingCmd without setOperation() (e.g. RxDrone's CTP_KEEP_ALIVE).
    """
    topic_bytes = topic.encode("utf-8")
    if operation is None:
        json_bytes = b""
    else:
        payload: dict[str, object] = {"op": operation}
        if params:
            payload["param"] = dict(params)
        json_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    return (
        CTP_SIGNATURE
        + len(topic_bytes).to_bytes(2, "little", signed=False)
        + topic_bytes
        + len(json_bytes).to_bytes(4, "little", signed=False)
        + json_bytes
    )


def parse_ctp_packet(packet: bytes) -> tuple[str, dict]:
    """Parse a CTP packet. Intended for tests and diagnostics."""
    if not packet.startswith(CTP_SIGNATURE):
        raise ValueError("missing CTP signature")
    offset = len(CTP_SIGNATURE)
    if len(packet) < offset + 2:
        raise ValueError("missing topic length")
    topic_len = int.from_bytes(packet[offset : offset + 2], "little")
    offset += 2
    topic = packet[offset : offset + topic_len].decode("utf-8")
    offset += topic_len
    if len(packet) < offset + 4:
        raise ValueError("missing payload length")
    payload_len = int.from_bytes(packet[offset : offset + 4], "little")
    offset += 4
    payload = json.loads(packet[offset : offset + payload_len].decode("utf-8"))
    return topic, payload


def split_ctp_packets(buf: bytes) -> tuple[list[tuple[str, str]], bytes]:
    """
    Split a receive buffer into ``(topic, json_text)`` messages.

    Bytes before a ``CTP:`` signature are skipped. Returns the complete
    messages and the incomplete remainder to prepend to the next read.
    """
    messages: list[tuple[str, str]] = []
    while True:
        start = buf.find(CTP_SIGNATURE)
        if start < 0:
            return messages, b""
        offset = start + len(CTP_SIGNATURE)
        if len(buf) < offset + 2:
            return messages, buf[start:]
        topic_len = int.from_bytes(buf[offset : offset + 2], "little")
        offset += 2
        if len(buf) < offset + topic_len + 4:
            return messages, buf[start:]
        topic = buf[offset : offset + topic_len].decode("utf-8", "replace")
        offset += topic_len
        payload_len = int.from_bytes(buf[offset : offset + 4], "little")
        offset += 4
        if len(buf) < offset + payload_len:
            return messages, buf[start:]
        messages.append((topic, buf[offset : offset + payload_len].decode("utf-8", "replace")))
        buf = buf[offset + payload_len :]
