"""
Reassembles RxDrone (HF UFO, Jieli AC79) JPEG frames from the realtime-stream
slices pushed to the phone's UDP port 2224.

Each UDP datagram holds ONE OR MORE consecutive slices: [hdr][data][hdr][data]...
  hdr = 20 bytes little-endian (layout taken from libjl_player.so's UDP receive loop)
    u8  type        & 0x7F: 1..3 valid, 2 = JPEG (0x82 seen on the first frame)
    u8  -
    u16 slice_len   bytes of data that follow THIS header (2964 for full slices,
                    less for the last one; e.g. 2964 + 100 for a 3064-byte frame)
    u32 frame_seq   increments per frame
    u32 frame_size  total frame size in bytes
    u32 offset      where this slice goes inside the frame
    u32 timestamp
The app's player parses headers until fewer than 20 bytes are left and emits a
frame when exactly frame_size bytes have been received.
"""

from __future__ import annotations

import struct
import time
from typing import Final, Optional

from models.base_video_model import BaseVideoModel
from models.video_frame import VideoFrame


class RxdroneVideoModel(BaseVideoModel):
    HEADER: Final = struct.Struct("<BBHIIII")
    TYPE_JPEG: Final = 2
    VALID_TYPES: Final = (1, 2, 3)
    MAX_PENDING: Final = 8
    MAX_FRAME_SIZE: Final = 2_000_000

    SOI_MARKER: Final = b"\xff\xd8"
    EOI_MARKER: Final = b"\xff\xd9"

    def __init__(self) -> None:
        # seq -> [size, buffer, {offset: length}, first_seen]
        self._pending: dict[int, list] = {}
        self._last_emitted = -1
        self._frame_id = 0
        self.completed = 0
        self.dropped = 0
        self.bad_packets = 0

    # ──────────────────────────────────────────────────────────
    # BaseVideoModel interface
    # ──────────────────────────────────────────────────────────
    def ingest_chunk(
        self,
        *,
        stream_id: int | None = None,
        chunk_id: int | None = None,
        payload: bytes,
    ) -> Optional[VideoFrame]:
        """Feed one UDP datagram; return the newest frame it completed, if any."""
        jpegs = self.feed(payload)
        if not jpegs:
            return None
        self._frame_id = (self._frame_id + 1) & 0xFFFF
        return VideoFrame(self._frame_id, jpegs[-1], format_type="jpeg")

    # ──────────────────────────────────────────────────────────
    # Reassembly
    # ──────────────────────────────────────────────────────────
    def feed(self, datagram: bytes) -> list[bytes]:
        """Feed one UDP datagram; return the JPEG frames it completed (usually 0 or 1)."""
        out: list[bytes] = []
        if len(datagram) < self.HEADER.size:
            self.bad_packets += 1
            return out

        pos = 0
        while len(datagram) - pos >= self.HEADER.size:
            ptype, _reserved, slice_len, seq, size, offset, _ts = self.HEADER.unpack_from(datagram, pos)
            start = pos + self.HEADER.size
            end = start + slice_len
            if (ptype & 0x7F) not in self.VALID_TYPES or end > len(datagram):
                self.bad_packets += 1
                break
            pos = end
            if (ptype & 0x7F) != self.TYPE_JPEG:
                continue  # H.264 variants: not requested, skip
            if size == 0 or size > self.MAX_FRAME_SIZE or offset + slice_len > size:
                self.bad_packets += 1
                continue
            frame = self._add_slice(seq, size, offset, datagram[start:end])
            if frame is not None:
                out.append(frame)
        return out

    def _add_slice(self, seq: int, size: int, offset: int, data: bytes) -> Optional[bytes]:
        if seq <= self._last_emitted and self._last_emitted - seq < 1000:
            return None  # late slice of a frame already emitted or abandoned

        entry = self._pending.get(seq)
        if entry is None:
            entry = [size, bytearray(size), {}, time.monotonic()]
            self._pending[seq] = entry
            self._evict()
        entry[1][offset : offset + len(data)] = data
        entry[2][offset] = max(entry[2].get(offset, 0), len(data))

        if not self._covered(entry[2], size):
            return None
        del self._pending[seq]
        # frames older than this one will never be shown: drop them
        for old in [s for s in self._pending if s < seq]:
            del self._pending[old]
            self.dropped += 1
        self._last_emitted = seq

        jpeg = bytes(entry[1])
        if not jpeg.startswith(self.SOI_MARKER):
            self.bad_packets += 1
            return None
        # frame_size is a buffer size: the JPEG ends at its EOI, the rest is padding
        eoi = jpeg.rfind(self.EOI_MARKER)
        if eoi > 0:
            jpeg = jpeg[: eoi + 2]
        self.completed += 1
        return jpeg

    @staticmethod
    def _covered(slices: dict[int, int], size: int) -> bool:
        reach = 0
        for off in sorted(slices):
            if off > reach:
                return False
            reach = max(reach, off + slices[off])
        return reach >= size

    def _evict(self) -> None:
        while len(self._pending) > self.MAX_PENDING:
            del self._pending[min(self._pending)]
            self.dropped += 1
