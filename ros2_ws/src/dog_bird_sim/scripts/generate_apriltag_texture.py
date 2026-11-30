#!/usr/bin/env python3
"""Generate crisp nearest-neighbor tag36h11 ID 0 PNG texture with 1-cell white quiet border.

The 8x8 inner matrix (1-cell black border + 6x6 data) matches OpenCV cv2.aruco.DICT_APRILTAG_36h11 ID 0
and apriltag_ros family 36h11 ID 0. With a 1-cell white border on all 4 sides (10x10 total grid),
mounting this texture on a 0.125 m x 0.125 m box plate yields an exact 0.100 m black-border tag size.
"""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path

# Verified against cv2.aruco.drawMarker(DICT_APRILTAG_36h11, 0, 8): 0=black, 1=white.
TAG36H11_ID0_8X8 = [
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0, 1, 0],
    [0, 0, 0, 0, 1, 1, 0, 0],
    [0, 1, 0, 1, 1, 1, 0, 0],
    [0, 1, 0, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
]

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "assets" / "apriltag" / "tag36h11_0.png"


def _write_rgb_png(path: Path, width: int, height: int, rgb_rows: list[bytes]) -> None:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + row for row in rgb_rows)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=9))
        + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def generate_tag36h11_id0_png(out_path: Path = DEFAULT_OUT, cell_px: int = 24) -> Path:
    grid_10x10 = [[1] * 10]
    for row in TAG36H11_ID0_8X8:
        grid_10x10.append([1] + row + [1])
    grid_10x10.append([1] * 10)

    size = 10 * cell_px
    rgb_rows: list[bytes] = []
    for r in range(10):
        row_bytes = b"".join((b"\xff\xff\xff" if v else b"\x00\x00\x00") * cell_px for v in grid_10x10[r])
        for _ in range(cell_px):
            rgb_rows.append(row_bytes)
    _write_rgb_png(out_path, size, size, rgb_rows)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cell-px", type=int, default=24)
    args = ap.parse_args()
    p = generate_tag36h11_id0_png(args.out, args.cell_px)
    print(f"Generated {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
