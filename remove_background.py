from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


SMALL_BLOB_PIXELS = 720
CORE_DISTANCE_PIXELS = 14.0
CORE_REACH_PIXELS = 16.0
REMOVED_FOREGROUND_MASK_VALUE = 96


@dataclass(frozen=True)
class OutputPaths:
    """Output mask paths produced by background removal."""

    background_mask: Path
    icon_mask: Path
    removed_foreground_mask: Path
    log: Path


@dataclass(frozen=True)
class ComponentBox:
    """Inclusive image-space bounding box for a connected component."""

    x1: int
    y1: int
    x2: int
    y2: int
    width: int
    height: int


class RemovalLog:
    """Collect and write foreground/background removal diagnostics."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lines: list[str] = []
        self.event_counts: dict[str, int] = {}

    def header(
        self,
        input_path: Path,
        hud_mask_path: Path,
        image_shape: tuple[int, int],
        apply_component_rejection: bool,
    ) -> None:
        height, width = image_shape
        self.lines.extend(
            [
                "remove_background diagnostics",
                f"input={input_path}",
                f"hud_mask={hud_mask_path if hud_mask_path.exists() else 'none found'}",
                f"image_size={width}x{height}",
                f"small_blob_pixels={SMALL_BLOB_PIXELS}",
                f"core_distance_pixels={CORE_DISTANCE_PIXELS}",
                f"core_reach_pixels={CORE_REACH_PIXELS}",
                f"component_rejection={'enabled' if apply_component_rejection else 'disabled'}",
                "",
            ]
        )

    def event(self, kind: str, box: ComponentBox, area: int, details: Iterable[str] = ()) -> None:
        self.event_counts[kind] = self.event_counts.get(kind, 0) + 1
        detail_parts = " ".join(details)
        if detail_parts:
            detail_parts = f" {detail_parts}"
        self.lines.append(
            f"{kind} bbox=({box.x1},{box.y1})-({box.x2},{box.y2}) "
            f"size={box.width}x{box.height} area={area}{detail_parts}"
        )

    def finish(self) -> None:
        self.lines.append("")
        self.lines.append("summary")
        if not self.event_counts:
            self.lines.append("no_removed_clusters")
        else:
            for kind in sorted(self.event_counts):
                self.lines.append(f"{kind}={self.event_counts[kind]}")

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def default_hud_mask_path(input_path: Path) -> Path:
    """Build the default sibling HUD-mask path for an input image."""

    return input_path.with_name(f"{input_path.stem}_hud_mask.png")


def default_output_paths(input_path: Path) -> OutputPaths:
    """Build default output paths beside the input image."""

    return OutputPaths(
        background_mask=input_path.with_name(f"{input_path.stem}_background_mask.png"),
        icon_mask=input_path.with_name(f"{input_path.stem}_icon_mask.png"),
        removed_foreground_mask=input_path.with_name(f"{input_path.stem}_removed_foreground_mask.png"),
        log=input_path.with_name(f"{input_path.stem}_remove_background.log"),
    )


def component_box_from_stats(stats: np.ndarray, component_idx: int) -> ComponentBox:
    """Return an inclusive bounding box from cv2 connected-component stats."""

    x = int(stats[component_idx, cv2.CC_STAT_LEFT])
    y = int(stats[component_idx, cv2.CC_STAT_TOP])
    width = int(stats[component_idx, cv2.CC_STAT_WIDTH])
    height = int(stats[component_idx, cv2.CC_STAT_HEIGHT])
    return ComponentBox(
        x1=x,
        y1=y,
        x2=x + width - 1,
        y2=y + height - 1,
        width=width,
        height=height,
    )


def load_bgr(path: Path) -> np.ndarray:
    """Load a BGR image from disk."""

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr


def load_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    """Load a black/white mask, returning all-false when the path is absent."""

    if not path.exists():
        return np.zeros(shape, dtype=bool)

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match input shape {shape}: {path}")
    return mask >= 128


def write_mask(path: Path, mask: np.ndarray) -> None:
    """Write a boolean or uint8 mask as black/white PNG."""

    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.where(mask, 255, 0).astype(np.uint8)
    cv2.imwrite(str(path), output)


def write_removed_foreground_mask(path: Path, background_mask: np.ndarray, removed_foreground_mask: np.ndarray) -> None:
    """Write a background mask with removed foreground pixels shown as dark gray."""

    path.parent.mkdir(parents=True, exist_ok=True)
    output = np.where(background_mask, 255, 0).astype(np.uint8)
    output[removed_foreground_mask & background_mask] = REMOVED_FOREGROUND_MASK_VALUE
    cv2.imwrite(str(path), output)


def fill_hud_with_median_color(bgr: np.ndarray, hud_mask: np.ndarray) -> np.ndarray:
    """Replace HUD pixels before blurring so they do not pollute local background estimates."""

    if not np.any(hud_mask):
        return bgr

    valid_pixels = bgr[~hud_mask]
    if valid_pixels.size == 0:
        return bgr

    filled = bgr.copy()
    median_color = np.median(valid_pixels, axis=0).astype(np.uint8)
    filled[hud_mask] = median_color
    return filled


def build_foreground_candidate(bgr: np.ndarray, hud_mask: np.ndarray) -> np.ndarray:
    """Find pixels that stand out from map background texture."""

    background_source = fill_hud_with_median_color(bgr, hud_mask)
    gray = cv2.cvtColor(background_source, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(background_source, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(background_source, cv2.COLOR_BGR2LAB).astype(np.float32)

    blur_kernel = max(31, int(round(min(bgr.shape[:2]) * 0.028)))
    if blur_kernel % 2 == 0:
        blur_kernel += 1

    smooth_gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    smooth_lab = cv2.GaussianBlur(lab, (blur_kernel, blur_kernel), 0)

    gray_delta = np.abs(gray.astype(np.int16) - smooth_gray.astype(np.int16))
    dark_delta = smooth_gray.astype(np.int16) - gray.astype(np.int16)
    color_delta = np.linalg.norm(lab - smooth_lab, axis=2)
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    dark_outline = (dark_delta > 16) & (gray < 165)
    local_color_change = (color_delta > 14.0) & (gray_delta > 5)
    saturated_symbol = (saturation > 34) & (value < 225) & (color_delta > 5)
    very_dark_symbol = gray < 92

    candidate = dark_outline | local_color_change | saturated_symbol | very_dark_symbol
    candidate[hud_mask] = False

    candidate_u8 = candidate.astype(np.uint8) * 255
    candidate_u8 = cv2.medianBlur(candidate_u8, 3)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    candidate_u8 = cv2.morphologyEx(candidate_u8, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    candidate_u8 = fill_compact_symbol_regions(candidate_u8, gray, saturation, hud_mask)
    return candidate_u8 > 0


def fill_compact_symbol_regions(
    candidate: np.ndarray, gray: np.ndarray, saturation: np.ndarray, hud_mask: np.ndarray
) -> np.ndarray:
    """Fill compact icon-like outlines so downstream matching sees icon interiors."""

    height, width = candidate.shape
    output = candidate.copy()
    close_size = max(5, int(round(min(width, height) * 0.006)))
    if close_size % 2 == 0:
        close_size += 1

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size))
    closed = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, close_kernel, iterations=1)
    contours, _hierarchy = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = width * height
    max_rect_area = image_area * 0.009
    max_width = width * 0.09
    max_height = height * 0.09
    min_rect_area = max(16, image_area * 0.000002)

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        rect_area = w * h
        if rect_area < min_rect_area or rect_area > max_rect_area:
            continue
        if w > max_width or h > max_height:
            continue

        longest_side = max(w, h)
        shortest_side = max(1, min(w, h))
        if longest_side / shortest_side > 6.5:
            continue

        roi_hud = hud_mask[y : y + h, x : x + w]
        if np.mean(roi_hud) > 0.05:
            continue

        contour_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = contour - np.array([[[x, y]]], dtype=contour.dtype)
        cv2.drawContours(contour_mask, [shifted], -1, 255, thickness=-1)
        fill_pixels = (contour_mask > 0) & ~roi_hud
        output[y : y + h, x : x + w][fill_pixels] = 255

    return output


def component_rejection_reasons(
    x: int,
    y: int,
    width: int,
    height: int,
    area: int,
    image_width: int,
    image_height: int,
) -> list[str]:
    """Return reasons a candidate component should be rejected."""

    image_area = image_width * image_height
    rect_area = width * height
    density = area / max(1, rect_area)
    longest_side = max(width, height)
    shortest_side = max(1, min(width, height))
    aspect = longest_side / shortest_side

    min_area = max(6, int(image_area * 0.000001))
    max_rect_area = image_area * 0.012
    max_width = image_width * 0.10
    max_height = image_height * 0.11

    reasons: list[str] = []
    if area < min_area or rect_area < 9:
        if area < min_area:
            reasons.append(f"area_below_min({area}<{min_area})")
        if rect_area < 9:
            reasons.append(f"rect_area_below_min({rect_area}<9)")
    if width > max_width or height > max_height or rect_area > max_rect_area:
        if width > max_width:
            reasons.append(f"width_above_max({width}>{max_width:.1f})")
        if height > max_height:
            reasons.append(f"height_above_max({height}>{max_height:.1f})")
        if rect_area > max_rect_area:
            reasons.append(f"rect_area_above_max({rect_area}>{max_rect_area:.1f})")
    if density < 0.035:
        reasons.append(f"density_below_min({density:.4f}<0.035)")
    if aspect > 7.0 and rect_area > image_area * 0.0002:
        reasons.append(f"aspect_above_max({aspect:.2f}>7.0)")

    touches_image_edge = x <= 1 or y <= 1 or x + width >= image_width - 1 or y + height >= image_height - 1
    if touches_image_edge and (aspect > 4.0 or rect_area > image_area * 0.002):
        reasons.append("edge_component")

    return reasons


def should_keep_component(
    x: int,
    y: int,
    width: int,
    height: int,
    area: int,
    image_width: int,
    image_height: int,
) -> bool:
    """Reject background textures by their large, linear, or sparse component shape."""

    return not component_rejection_reasons(x, y, width, height, area, image_width, image_height)


def log_removed_components(
    removed_mask: np.ndarray,
    log: RemovalLog,
    kind: str,
    details: Iterable[str] = (),
) -> None:
    """Log 4-connected clusters in a removed/changed mask."""

    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        removed_mask.astype(np.uint8), 4
    )
    detail_list = list(details)
    for component_idx in range(1, component_count):
        area = int(stats[component_idx, cv2.CC_STAT_AREA])
        log.event(kind, component_box_from_stats(stats, component_idx), area, detail_list)


def flip_small_components(
    mask: np.ndarray,
    target_value: bool,
    replacement_value: bool,
    hud_mask: np.ndarray,
    log: RemovalLog,
    kind: str,
    removed_foreground_mask: np.ndarray,
) -> np.ndarray:
    """Flip small 4-connected blobs matching one mask value outside HUD."""

    output = mask.copy()
    target = (output == target_value) & ~hud_mask
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        target.astype(np.uint8), 4
    )

    for component_idx in range(1, component_count):
        area = int(stats[component_idx, cv2.CC_STAT_AREA])
        if area < SMALL_BLOB_PIXELS:
            component_mask = labels == component_idx
            output[component_mask] = replacement_value
            if target_value and not replacement_value:
                removed_foreground_mask[component_mask] = True
            log.event(
                kind,
                component_box_from_stats(stats, component_idx),
                area,
                [
                    f"threshold={SMALL_BLOB_PIXELS}",
                    f"action={int(target_value)}->{int(replacement_value)}",
                ],
            )

    output[hud_mask] = False
    return output


def cleanup_small_blobs(
    icon_mask: np.ndarray,
    hud_mask: np.ndarray,
    log: RemovalLog,
    removed_foreground_mask: np.ndarray,
) -> np.ndarray:
    """Fill small background holes, then remove small foreground specks."""

    icon_mask = flip_small_components(
        icon_mask,
        target_value=False,
        replacement_value=True,
        hud_mask=hud_mask,
        log=log,
        kind="small_background_cluster_filled",
        removed_foreground_mask=removed_foreground_mask,
    )
    icon_mask = flip_small_components(
        icon_mask,
        target_value=True,
        replacement_value=False,
        hud_mask=hud_mask,
        log=log,
        kind="small_foreground_cluster_removed",
        removed_foreground_mask=removed_foreground_mask,
    )
    return icon_mask


def cleanup_post_core_small_foreground(
    icon_mask: np.ndarray,
    hud_mask: np.ndarray,
    log: RemovalLog,
    removed_foreground_mask: np.ndarray,
) -> np.ndarray:
    """Remove small foreground fragments created by core-distance pruning."""

    return flip_small_components(
        icon_mask,
        target_value=True,
        replacement_value=False,
        hud_mask=hud_mask,
        log=log,
        kind="post_core_small_foreground_cluster_removed",
        removed_foreground_mask=removed_foreground_mask,
    )


def remove_foreground_far_from_core(
    icon_mask: np.ndarray,
    hud_mask: np.ndarray,
    log: RemovalLog,
    removed_foreground_mask: np.ndarray,
) -> np.ndarray:
    """Remove foreground pixels that are not close to a thick foreground core."""

    icon_u8 = icon_mask.astype(np.uint8)
    foreground_distance = cv2.distanceTransform(icon_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    core_mask = icon_mask & (foreground_distance >= CORE_DISTANCE_PIXELS)
    if not np.any(core_mask):
        removed_foreground_mask[icon_mask & ~hud_mask] = True
        log_removed_components(
            icon_mask & ~hud_mask,
            log,
            "core_foreground_cluster_removed",
            [f"reason=no_core_pixels core_distance_pixels={CORE_DISTANCE_PIXELS}"],
        )
        return np.zeros_like(icon_mask, dtype=bool)

    core_u8 = core_mask.astype(np.uint8)
    distance_to_core = cv2.distanceTransform(1 - core_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    pruned = icon_mask & (distance_to_core <= CORE_REACH_PIXELS)
    pruned[hud_mask] = False
    removed = icon_mask & ~pruned & ~hud_mask
    removed_foreground_mask[removed] = True
    log_removed_components(
        removed,
        log,
        "core_foreground_cluster_removed",
        [
            f"core_distance_pixels={CORE_DISTANCE_PIXELS}",
            f"core_reach_pixels={CORE_REACH_PIXELS}",
        ],
    )
    return pruned


def remove_boundary_touching_components(
    icon_mask: np.ndarray,
    hud_mask: np.ndarray,
    log: RemovalLog,
    removed_foreground_mask: np.ndarray,
) -> np.ndarray:
    """Remove final foreground blobs that touch the screenshot edge or HUD boundary."""

    output = icon_mask.copy()
    height, width = icon_mask.shape
    hud_touch_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    hud_touch_mask = cv2.dilate(hud_mask.astype(np.uint8), hud_touch_kernel, iterations=1) > 0
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        output.astype(np.uint8), 4
    )

    for component_idx in range(1, component_count):
        box = component_box_from_stats(stats, component_idx)
        component_mask = labels == component_idx
        touches_edge = box.x1 <= 0 or box.y1 <= 0 or box.x2 >= width - 1 or box.y2 >= height - 1
        touches_hud = bool(np.any(component_mask & hud_touch_mask))
        if not touches_edge and not touches_hud:
            continue

        output[component_mask] = False
        removed_foreground_mask[component_mask] = True
        reasons: list[str] = []
        if touches_edge:
            reasons.append("touches_edge")
        if touches_hud:
            reasons.append("touches_hud")
        log.event(
            "boundary_foreground_cluster_removed",
            box,
            int(stats[component_idx, cv2.CC_STAT_AREA]),
            [f"reasons={','.join(reasons)}"],
        )

    output[hud_mask] = False
    return output


def build_icon_mask(
    bgr: np.ndarray,
    hud_mask: np.ndarray,
    log: RemovalLog,
    removed_foreground_mask: np.ndarray,
    apply_component_rejection: bool,
) -> np.ndarray:
    """Build a mask where likely map icons are white and everything else is black."""

    height, width = bgr.shape[:2]
    candidate = build_foreground_candidate(bgr, hud_mask).astype(np.uint8) * 255
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(candidate, 8)

    icon_mask = np.zeros((height, width), dtype=bool)
    for component_idx in range(1, component_count):
        x, y, w, h, area = (int(value) for value in stats[component_idx])
        reasons = (
            component_rejection_reasons(x, y, w, h, area, width, height)
            if apply_component_rejection
            else []
        )
        if apply_component_rejection and reasons:
            removed_foreground_mask[labels == component_idx] = True
            log.event(
                "initial_candidate_component_rejected",
                component_box_from_stats(stats, component_idx),
                area,
                [f"reasons={','.join(reasons)}"],
            )
            continue
        icon_mask[labels == component_idx] = True

    icon_mask = icon_mask.astype(bool)
    icon_mask[hud_mask] = False
    icon_mask = cleanup_small_blobs(icon_mask, hud_mask, log, removed_foreground_mask)
    icon_mask = remove_foreground_far_from_core(icon_mask, hud_mask, log, removed_foreground_mask)
    icon_mask = cleanup_post_core_small_foreground(icon_mask, hud_mask, log, removed_foreground_mask)
    return remove_boundary_touching_components(icon_mask, hud_mask, log, removed_foreground_mask)


def remove_background(
    input_path: Path,
    hud_mask_path: Path,
    output_paths: OutputPaths,
    apply_component_rejection: bool,
) -> None:
    """Write background and icon masks for one screenshot."""

    bgr = load_bgr(input_path)
    hud_mask = load_mask(hud_mask_path, bgr.shape[:2])
    log = RemovalLog(output_paths.log)
    log.header(input_path, hud_mask_path, bgr.shape[:2], apply_component_rejection)
    removed_foreground_mask = np.zeros(bgr.shape[:2], dtype=bool)
    icon_mask = build_icon_mask(
        bgr,
        hud_mask,
        log,
        removed_foreground_mask,
        apply_component_rejection,
    )
    background_mask = ~icon_mask & ~hud_mask

    write_mask(output_paths.background_mask, background_mask)
    write_mask(output_paths.icon_mask, icon_mask)
    write_removed_foreground_mask(
        output_paths.removed_foreground_mask,
        background_mask,
        removed_foreground_mask,
    )
    log.finish()
    log.write()

    print(f"Wrote {output_paths.background_mask}")
    print(f"Wrote {output_paths.icon_mask}")
    print(f"Wrote {output_paths.removed_foreground_mask}")
    print(f"Wrote {output_paths.log}")
    print(f"Observed HUD mask: {hud_mask_path if hud_mask_path.exists() else 'none found'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remove Foxhole map background texture and write icon/background masks.")
    parser.add_argument("input", type=Path, help="Input screenshot path.")
    parser.add_argument(
        "--hud-mask",
        type=Path,
        help="HUD mask path. Defaults to '<input_stem>_hud_mask.png' beside the input when present.",
    )
    parser.add_argument(
        "--background-output",
        type=Path,
        help="Output path for the background mask. Defaults to '<input_stem>_background_mask.png'.",
    )
    parser.add_argument(
        "--icon-output",
        type=Path,
        help="Output path for the icon mask. Defaults to '<input_stem>_icon_mask.png'.",
    )
    parser.add_argument(
        "--removed-foreground-output",
        type=Path,
        help=(
            "Output path for a debug background mask with removed foreground pixels shown as dark gray. "
            "Defaults to '<input_stem>_removed_foreground_mask.png'."
        ),
    )
    parser.add_argument(
        "--log-output",
        type=Path,
        help="Output path for removal diagnostics. Defaults to '<input_stem>_remove_background.log'.",
    )
    parser.add_argument(
        "--no-component-rejection",
        action="store_true",
        help="Disable the initial connected-component shape filter before small-cluster and core cleanup.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input
    defaults = default_output_paths(input_path)
    output_paths = OutputPaths(
        background_mask=args.background_output or defaults.background_mask,
        icon_mask=args.icon_output or defaults.icon_mask,
        removed_foreground_mask=args.removed_foreground_output or defaults.removed_foreground_mask,
        log=args.log_output or defaults.log,
    )
    hud_mask_path = args.hud_mask or default_hud_mask_path(input_path)
    remove_background(
        input_path,
        hud_mask_path,
        output_paths,
        apply_component_rejection=not args.no_component_rejection,
    )


if __name__ == "__main__":
    main()
