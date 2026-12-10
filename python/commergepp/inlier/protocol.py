"""InLiER++'s uplink, protocol version 1, read on the server: its stream key, then one ``bytes`` payload per
keyframe (InLiER++'s ``PROTOCOL.md`` is the spec; this is Commerge++'s own reader of it).

:func:`parse` turns a payload into a :class:`Keyframe`: its pose, ground frame, tokens, residual codes,
incremental base and flips, and the robot's own closures.  :func:`keypoints` rebuilds its keypoints from
the tokens (at each residual step's centre, or at the bins' centres with 0 bits)."""
from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from inlier import InLiER_Config, InLiER_Keypoints, align_ground, unpack_token_ids
from scipy.spatial.transform import Rotation

__all__ = ["VERSION", "POSE", "PLANE", "Keyframe", "keypoints", "parse", "stream_key"]

#: protocol version, the stream key's first field
VERSION = 1
#: bytes of a pose: its rotation vector and translation, 6 little-endian float32
POSE = 24
#: bytes of a ground plane: GS's ``(gz, gx, gy)``, 3 little-endian float32
PLANE = 12
#: bytes of an empty deflate stream, which v1 sends for an empty tokens or flips field
EMPTY = 2
#: bytes of a message besides its tokens in stage1's plain layout (keyframe id uint32, 3x4 float32 pose,
#: ground plane), for :attr:`Keyframe.raw_nbytes` only
RAW_HEADER = 4 + 48 + PLANE


def stream_key(residual_bits: int, incremental: bool, cfg: InLiER_Config) -> int:
    """CRC-32 of what the server must share with a robot to decode its stream: :data:`VERSION`,
    ``residual_bits`` and ``incremental`` as uint8, ``N_h N_r N_s N_a`` as little-endian uint16, then
    ``z_min z_max r_max xy_max`` as little-endian float64 (PROTOCOL.md, "Stream key")."""
    return zlib.crc32(struct.pack("<3B4H4d", VERSION, int(residual_bits), int(bool(incremental)),
                                  int(cfg.N_h), int(cfg.N_r), int(cfg.N_s), int(cfg.N_a),
                                  float(cfg.z_min), float(cfg.z_max), float(cfg.r_max), float(cfg.xy_max)))


@dataclass
class Keyframe:
    """One keyframe message, decoded."""

    k: int                              # keyframe id (scan index)
    T_ws: np.ndarray                    # sensor -> the robot's world, as sent (float32 on the wire)
    T_ground: np.ndarray                # sensor -> ground-aligned, from the plane
    token_id: np.ndarray                # sorted (incremental: its new tracks' only)
    codes: Optional[np.ndarray]         # (n, 3) residual codes, None at 0 bits
    bits: int
    base: Optional[int] = None          # incremental: the link index of its first new track
    flips: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))   # incremental: link indices
    loops: List[Tuple[int, np.ndarray]] = field(default_factory=list)   # the robot's closures: (match, T)
    nbytes: int = 0                     # stage1's count of it: the payload less its closures, an empty tokens or
                                        # flips field (incremental) counted as nothing
    loop_bytes: int = 0                 # its closures' bytes
    res_bytes: int = 0

    @property
    def n(self) -> int:
        return len(self.token_id)

    @property
    def raw_nbytes(self) -> int:
        """Its size in stage1's plain layout: tokens, base and flips as uint32."""
        return RAW_HEADER + 4 * self.n + self.res_bytes + (0 if self.base is None else 4) + 4 * len(self.flips)


def _uleb(buf: bytes, i: int) -> Tuple[int, int]:
    v = shift = 0
    while True:
        if i >= len(buf):
            raise ValueError("truncated LEB128")
        b = buf[i]
        i += 1
        v |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            return v, i


def _ids(buf: bytes, i: int) -> Tuple[np.ndarray, int]:
    """A deflated, LEB128-gapped id list at ``buf[i]``: the ids (sorted) and where the next field starts."""
    d = zlib.decompressobj(-15)
    raw = d.decompress(buf[i:])
    if not d.eof:
        raise ValueError("truncated deflate stream")
    gaps, v, shift = [], 0, 0
    for b in raw:
        v |= (b & 0x7F) << shift
        shift += 7
        if not b & 0x80:
            gaps.append(v)
            v = shift = 0
    ids = np.cumsum(gaps, dtype=np.int64)
    ids = ids.astype(np.uint64 if ids.max(initial=0) > np.iinfo(np.uint32).max else np.uint32)
    return ids, len(buf) - len(d.unused_data)


def _pose(buf: bytes, i: int) -> np.ndarray:
    v = np.frombuffer(buf, dtype="<f4", count=6, offset=i).astype(np.float64)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_rotvec(v[:3]).as_matrix(), v[3:]
    return T


def parse(payload: bytes, residual_bits: int, incremental: bool) -> Keyframe:
    """One keyframe payload, for the stream's ``uplink`` mode (``residual_bits``, ``incremental``)."""
    k, i = _uleb(payload, 0)
    if i + POSE + PLANE > len(payload):
        raise ValueError("truncated pose / plane")
    T_ws = _pose(payload, i)
    gz, gx, gy = np.frombuffer(payload, "<f4", 3, i + POSE).astype(np.float64)
    T_ground = np.asarray(align_ground(np.array([-gx, -gy, 1.0]), np.array([0.0, 0.0, gz])))
    i += POSE + PLANE
    base = None
    if incremental:
        base, i = _uleb(payload, i)
    tid, i = _ids(payload, i)
    nres = (3 * len(tid) * residual_bits + 7) // 8
    if i + nres > len(payload):
        raise ValueError("truncated residuals")
    codes = None
    if residual_bits and len(tid):
        b = np.unpackbits(np.frombuffer(payload, dtype=np.uint8, count=nres, offset=i))
        b = b[:3 * len(tid) * residual_bits].reshape(-1, residual_bits)
        codes = (b @ (1 << np.arange(residual_bits - 1, -1, -1))).astype(np.uint8).reshape(len(tid), 3)
    i += nres
    flips = np.zeros(0, dtype=np.int64)
    if incremental:
        f, i = _ids(payload, i)
        flips = f.astype(np.int64)
    end = i
    loops = []
    while i < len(payload):
        j, i = _uleb(payload, i)
        if i + POSE > len(payload):
            raise ValueError("truncated closure")
        loops.append((j, _pose(payload, i)))
        i += POSE
    # stage1 sent nothing for an empty tokens or flips field under uplink.incremental
    nbytes = end - (EMPTY * ((not len(tid)) + (not len(flips))) if incremental else 0)
    return Keyframe(k, T_ws, T_ground, tid, codes, residual_bits, base, flips, loops,
                    nbytes=nbytes, loop_bytes=len(payload) - end, res_bytes=nres)


def _bins(token_id: np.ndarray, cfg: InLiER_Config):
    """Each token's bin centre in the ground-aligned frame -- ``(range, azimuth, height)`` -- and the
    bins' widths."""
    Nh, Nr = int(cfg.N_h), int(cfg.N_r)
    Ns, Na = int(max(1, cfg.N_s)), int(max(1, cfg.N_a))
    hb, rb, _, ab = unpack_token_ids(token_id, Nr, Ns, Na)
    z_edges = np.linspace(cfg.z_min, cfg.z_max, Nh + 1)
    rw = float(min(cfg.r_max, cfg.xy_max)) / Nr
    aw = 2 * math.pi / Na
    # InLiER's azimuth bins sit on the cardinals
    return ((rb + 0.5) * rw, ab * aw - math.pi, (z_edges[hb] + z_edges[hb + 1]) / 2,
            (rw, aw, float(z_edges[1] - z_edges[0])))


def keypoints(token_id: np.ndarray, T_ground: np.ndarray, cfg: InLiER_Config,
              codes: Optional[np.ndarray] = None, bits: int = 0) -> InLiER_Keypoints:
    """Keypoints from their tokens, in the sensor frame ``T_ground`` belongs to: at each residual step's
    centre of ``codes``, or at the bins' centres without them."""
    rc, ac, zc, (rw, aw, zw) = _bins(token_id, cfg)
    if codes is not None and bits:
        d = ((codes.astype(np.float64) + 0.5) / (1 << bits) - 0.5) * np.array([rw, aw, zw])
        rc, ac, zc = rc + d[:, 0], ac + d[:, 1], zc + d[:, 2]
    pa = np.c_[rc * np.cos(ac), rc * np.sin(ac), zc]
    T_ground = np.asarray(T_ground, dtype=np.float64)
    return InLiER_Keypoints(p=(pa - T_ground[:3, 3]) @ T_ground[:3, :3], T_ground=T_ground)
