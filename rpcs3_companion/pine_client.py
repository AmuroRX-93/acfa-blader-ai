"""RPCS3 PINE IPC Client (TCP, zero external dependencies).

Supports RPCS3's built-in IPC Server (Manage -> IPC Settings -> Enable IPC Server, default port 28012).
Implements batched big-endian PS3 guest memory reads for sub-millisecond 60Hz telemetry.
"""

from __future__ import annotations

import socket
import struct


# PINE protocol opcodes (PCSX2 / RPCS3 standard)
MSG_READ8 = 0
MSG_READ16 = 1
MSG_READ32 = 2
MSG_READ64 = 3
MSG_WRITE8 = 4
MSG_WRITE16 = 5
MSG_WRITE32 = 6
MSG_WRITE64 = 7
MSG_VERSION = 8
MSG_TITLE = 0x0B
MSG_ID = 0x0C
MSG_STATUS = 0x0E

IPC_OK = 0x00
IPC_FAIL = 0xFF


class PineError(RuntimeError):
    pass


class PineClient:
    """Synchronous TCP client for RPCS3 PINE IPC."""

    def __init__(self, host: str = "127.0.0.1", port: int = 28012, timeout: float = 2.0):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.sock: socket.socket | None = None

    def connect(self) -> None:
        self.close()
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        s.connect((self.host, self.port))
        self.sock = s

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def _recv_exact(self, n: int) -> bytes:
        assert self.sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise PineError("RPCS3 PINE IPC connection closed")
            buf.extend(chunk)
        return bytes(buf)

    def _transact(self, payload: bytes) -> bytes:
        if self.sock is None:
            raise PineError("Not connected to RPCS3 PINE IPC")
        pkt = struct.pack("<I", len(payload) + 4) + payload
        self.sock.sendall(pkt)
        hdr = self._recv_exact(4)
        total_len = struct.unpack("<I", hdr)[0]
        if total_len < 5:
            raise PineError(f"Invalid PINE reply length: {total_len}")
        body = self._recv_exact(total_len - 4)
        if body[0] != IPC_OK:
            raise PineError(f"RPCS3 PINE returned error status 0x{body[0]:02x}")
        return body[1:]

    def version(self) -> str:
        raw = self._transact(bytes([MSG_VERSION]))
        sz = struct.unpack_from("<I", raw, 0)[0]
        return raw[4 : 4 + sz].rstrip(b"\x00").decode("utf-8", "replace")

    def game_id(self) -> str:
        raw = self._transact(bytes([MSG_ID]))
        sz = struct.unpack_from("<I", raw, 0)[0]
        return raw[4 : 4 + sz].rstrip(b"\x00").decode("utf-8", "replace")

    def game_title(self) -> str:
        raw = self._transact(bytes([MSG_TITLE]))
        sz = struct.unpack_from("<I", raw, 0)[0]
        return raw[4 : 4 + sz].rstrip(b"\x00").decode("utf-8", "replace")

    def read_u32(self, addr: int) -> int:
        raw = self._transact(struct.pack("<BI", MSG_READ32, addr & 0xFFFFFFFF))
        # PINE returns raw memory bytes; PS3 is big-endian!
        return struct.unpack(">I", raw[:4])[0]

    def read_f32(self, addr: int) -> float:
        raw = self._transact(struct.pack("<BI", MSG_READ32, addr & 0xFFFFFFFF))
        return struct.unpack(">f", raw[:4])[0]

    def read_u32_batch(self, addrs: list[int]) -> list[int]:
        """Batch multiple 32-bit big-endian PS3 reads into ONE single TCP packet."""
        if not addrs:
            return []
        payload = bytearray()
        for a in addrs:
            payload.extend(struct.pack("<BI", MSG_READ32, a & 0xFFFFFFFF))
        raw = self._transact(bytes(payload))
        out: list[int] = []
        for i in range(len(addrs)):
            out.append(struct.unpack_from(">I", raw, i * 4)[0])
        return out

    def read_f32_batch(self, addrs: list[int]) -> list[float]:
        """Batch multiple 32-bit big-endian PS3 float reads into ONE single TCP packet."""
        if not addrs:
            return []
        payload = bytearray()
        for a in addrs:
            payload.extend(struct.pack("<BI", MSG_READ32, a & 0xFFFFFFFF))
        raw = self._transact(bytes(payload))
        out: list[float] = []
        for i in range(len(addrs)):
            out.append(struct.unpack_from(">f", raw, i * 4)[0])
        return out

    def read_u64_batch(self, addrs: list[int]) -> list[bytes]:
        """Batch multiple 8-byte reads in ONE TCP packet (fast for scanning!)."""
        if not addrs:
            return []
        payload = bytearray()
        for a in addrs:
            payload.extend(struct.pack("<BI", MSG_READ64, a & 0xFFFFFFFF))
        raw = self._transact(bytes(payload))
        return [raw[i * 8 : (i + 1) * 8] for i in range(len(addrs))]
