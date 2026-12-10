"""Generates printable ArUco markers (DICT_4X4_50) for maze corners and Thymio II.

Cross-platform Windows/Linux version using pathlib.Path.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / 'maps' / 'aruco_markers'

MARKERS: list[tuple[int, str, str]] = [
    (0, 'marker_0_top_left.png', 'ID 0 - CANTO SUP. ESQ.'),
    (1, 'marker_1_top_right.png', 'ID 1 - CANTO SUP. DIR.'),
    (2, 'marker_2_bottom_right.png', 'ID 2 - CANTO INF. DIR.'),
    (3, 'marker_3_bottom_left.png', 'ID 3 - CANTO INF. ESQ.'),
    (10, 'marker_10_thymio.png', 'ID 10 - THYMIO II (^ FRENTE)'),
]


def _get_aruco_dict():
    if hasattr(cv2.aruco, 'getPredefinedDictionary'):
        return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    return cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)


def _draw_marker(aruco_dict, marker_id: int, size_px: int) -> np.ndarray:
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(aruco_dict, marker_id, size_px)
    return cv2.aruco.drawMarker(aruco_dict, marker_id, size_px)


def generate_markers(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    aruco_dict = _get_aruco_dict()

    marker_size = 400
    border = 60
    tile_w = marker_size + 2 * border
    tile_h = marker_size + 2 * border + 60

    tiles: list[np.ndarray] = []

    for marker_id, filename, label in MARKERS:
        raw = _draw_marker(aruco_dict, marker_id, marker_size)
        tile = np.full((tile_h, tile_w, 3), 255, dtype=np.uint8)
        bgr_marker = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
        tile[border : border + marker_size, border : border + marker_size] = bgr_marker

        cv2.rectangle(tile, (4, 4), (tile_w - 5, tile_h - 5), (180, 180, 180), 2)
        cv2.putText(
            tile,
            label,
            (22, tile_h - 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (20, 20, 20),
            2,
            cv2.LINE_AA,
        )

        if marker_id == 10:
            cx = tile_w // 2
            cv2.arrowedLine(
                tile, (cx, border - 8), (cx, 14), (0, 0, 220), 4, tipLength=0.45
            )

        cv2.imwrite(str(out_path / filename), tile)
        tiles.append(tile)

    sheet_rows, sheet_cols = 2, 3
    sheet = np.full(
        (sheet_rows * tile_h + 60, sheet_cols * tile_w + 60, 3), 255, dtype=np.uint8
    )
    for idx, tile in enumerate(tiles):
        r = idx // sheet_cols
        c = idx % sheet_cols
        y0 = 30 + r * tile_h
        x0 = 30 + c * tile_w
        sheet[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    sheet_path = out_path / 'aruco_sheet.png'
    cv2.imwrite(str(sheet_path), sheet)
    return sheet_path


def main() -> None:
    sheet_path = generate_markers()
    print(f'ArUco markers generated in {sheet_path.parent}')
    print(f'Printable sheet: {sheet_path}')


if __name__ == '__main__':
    main()
