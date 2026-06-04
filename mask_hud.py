from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Rect:
    """Axis-aligned rectangle in image coordinates."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h


def default_output_path(input_path: Path) -> Path:
    """Build the default HUD-mask path beside the input image."""

    return input_path.with_name(f"{input_path.stem}_hud_mask.png")


def load_bgr(path: Path) -> np.ndarray:
    """Load a BGR image from disk."""

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr


def write_mask(path: Path, mask: np.ndarray) -> None:
    """Write a boolean or uint8 mask as black/white PNG."""

    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.where(mask, 255, 0).astype(np.uint8)
    cv2.imwrite(str(path), output)


def expand_rect(rect: Rect, pad: int, width: int, height: int) -> Rect:
    """Expand a rectangle while clipping it to the image bounds."""

    x0 = max(0, rect.x - pad)
    y0 = max(0, rect.y - pad)
    x1 = min(width, rect.x1 + pad)
    y1 = min(height, rect.y1 + pad)
    return Rect(x0, y0, x1 - x0, y1 - y0)


def build_hud_candidate_mask(bgr: np.ndarray) -> np.ndarray:
    """Find pixels that look like neutral HUD material rather than map terrain."""

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    saturation = hsv[:, :, 1]

    dark_or_mid_neutral = (gray < 145) & (saturation < 90)
    bright_neutral = (gray > 218) & (saturation < 70)
    candidate = (dark_or_mid_neutral | bright_neutral).astype(np.uint8) * 255

    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    candidate = cv2.dilate(candidate, dilate_kernel, iterations=1)
    return candidate


def should_keep_hud_rect(rect: Rect, component_area: int, image_width: int, image_height: int) -> bool:
    """Filter connected components down to large edge/top HUD panels."""

    image_area = image_width * image_height
    min_width = max(90, int(image_width * 0.055))
    min_height = max(24, int(image_height * 0.018))
    min_rect_area = max(1_500, int(image_area * 0.00022))
    fill_ratio = component_area / max(1, rect.area)

    if rect.w < min_width or rect.h < min_height or rect.area < min_rect_area:
        return False
    if fill_ratio < 0.12:
        return False

    near_left = rect.x <= image_width * 0.20
    near_right = rect.x1 >= image_width * 0.78
    near_top = rect.y <= image_height * 0.18
    near_bottom = rect.y1 >= image_height * 0.78
    if not (near_left or near_right or near_top or near_bottom):
        return False

    huge_low_fill = rect.area > image_area * 0.25 and fill_ratio < 0.35
    return not huge_low_fill


def detect_hud_rects(bgr: np.ndarray) -> list[Rect]:
    """Detect rectangular HUD and semi-transparent HUD regions."""

    height, width = bgr.shape[:2]
    candidate = build_hud_candidate_mask(bgr)
    component_count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(candidate, 8)

    rects: list[Rect] = []
    for component_idx in range(1, component_count):
        x, y, w, h, area = (int(value) for value in stats[component_idx])
        rect = Rect(x, y, w, h)
        if should_keep_hud_rect(rect, area, width, height):
            rects.append(rect)

    pad = max(4, round(min(width, height) * 0.004))
    rects = [expand_rect(rect, pad, width, height) for rect in rects]
    return rects


def build_hud_mask(bgr: np.ndarray) -> tuple[np.ndarray, list[Rect]]:
    """Build a black/white HUD mask from detected rectangles."""

    height, width = bgr.shape[:2]
    rects = detect_hud_rects(bgr)
    mask = np.zeros((height, width), dtype=bool)
    for rect in rects:
        mask[rect.y : rect.y1, rect.x : rect.x1] = True
    return mask, rects


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect rectangular Foxhole map HUD regions and write a mask.")
    parser.add_argument("input", type=Path, help="Input screenshot path.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output mask path. Defaults to '<input_stem>_hud_mask.png' beside the input.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input
    output_path = args.output or default_output_path(input_path)

    bgr = load_bgr(input_path)
    hud_mask, rects = build_hud_mask(bgr)
    write_mask(output_path, hud_mask)

    print(f"Wrote {output_path}")
    print(f"Detected {len(rects)} HUD rectangles")
    for rect in rects:
        print(f"  x={rect.x} y={rect.y} w={rect.w} h={rect.h}")


if __name__ == "__main__":
    main()
