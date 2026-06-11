from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from utils.config import (
    BEAM_WIDTH,
    FILL_MATCH_DISTANCE,
    FILL_STEP_DELTA,
    GRID_STRIDE,
    INPUT_PATH,
    LEFT_COL_WIDTH,
    MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT,
    MARGINAL_BORDER_NOT_TOP_WEIGHT,
    MARGINAL_BORDER_OVER_U_WEIGHT,
    MARGINAL_COVER_WEIGHT,
    MARGINAL_DUPLICATE_WEIGHT,
    MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT,
    MARGINAL_FILL_WEIGHT,
    MARGINAL_ICON_COST,
    MARGINAL_OVER_COVER_WEIGHT,
    MARGINAL_TOP_WEIGHT,
    MARGINAL_U1_WEIGHT,
    MASK_EPS,
    MAX_DEBUG_ROWS,
    MAX_ICONS,
    MIN_PANEL_WIDTH,
    NMS_RADIUS,
    OUTPUT_PATH,
    PROCESSED_MAP_ICON_MANIFEST,
    PROCESSED_MAP_ICON_ROOT,
    SAT,
    STATIC_BORDER_OUTSIDE_BLOB_WEIGHT,
    STATIC_BORDER_OVER_U_WEIGHT,
    STATIC_FILL_OUTSIDE_BLOB_WEIGHT,
    STATIC_FILL_WEIGHT,
    STATIC_TOP_N,
    STATIC_TOP_WEIGHT,
    STATIC_U1_WEIGHT,
    TOP_BLACK_DISTANCE,
    VERIFY_FILL_MISMATCH_WEIGHT,
    VERIFY_ICON_COST,
    VERIFY_T_WEIGHT,
    VERIFY_U_WEIGHT,
)


CANDIDATE_COLUMN_CHOICES = (
    "placed",
    "top",
    "u1",
    "cover",
    "fill",
    "border-empty",
    "fill-empty",
    "over",
    "border-over-u",
    "border-not-top",
)
DEFAULT_CANDIDATE_COLUMNS = ("placed", "top", "u1", "fill", "over", "border-over-u", "border-not-top")

STATIC_REWARD_TERMS = (
    ("STATIC_TOP_WEIGHT", "gain_top"),
    ("STATIC_U1_WEIGHT", "gain_u1"),
    ("STATIC_FILL_WEIGHT", "gain_fill"),
)
STATIC_PENALTY_TERMS = (
    ("STATIC_BORDER_OUTSIDE_BLOB_WEIGHT", "pen_border_empty"),
    ("STATIC_FILL_OUTSIDE_BLOB_WEIGHT", "pen_fill_empty"),
    ("STATIC_BORDER_OVER_U_WEIGHT", "pen_border_over_u"),
)
MARGINAL_REWARD_TERMS = (
    ("MARGINAL_TOP_WEIGHT", "gain_top"),
    ("MARGINAL_U1_WEIGHT", "gain_u1"),
    ("MARGINAL_COVER_WEIGHT", "gain_cover"),
    ("MARGINAL_FILL_WEIGHT", "gain_fill"),
)
MARGINAL_PENALTY_TERMS = (
    ("MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT", "pen_border_empty"),
    ("MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT", "pen_fill_empty"),
    ("MARGINAL_OVER_COVER_WEIGHT", "pen_over"),
    ("MARGINAL_BORDER_OVER_U_WEIGHT", "pen_border_over_u"),
    ("MARGINAL_BORDER_NOT_TOP_WEIGHT", "pen_border_not_top"),
    ("MARGINAL_DUPLICATE_WEIGHT", "dup_pen"),
    ("MARGINAL_ICON_COST", "icon_cost"),
)
STATIC_REWARD_WEIGHTS = {
    "STATIC_TOP_WEIGHT": STATIC_TOP_WEIGHT,
    "STATIC_U1_WEIGHT": STATIC_U1_WEIGHT,
    "STATIC_FILL_WEIGHT": STATIC_FILL_WEIGHT,
}
STATIC_PENALTY_WEIGHTS = {
    "STATIC_BORDER_OUTSIDE_BLOB_WEIGHT": STATIC_BORDER_OUTSIDE_BLOB_WEIGHT,
    "STATIC_FILL_OUTSIDE_BLOB_WEIGHT": STATIC_FILL_OUTSIDE_BLOB_WEIGHT,
    "STATIC_BORDER_OVER_U_WEIGHT": STATIC_BORDER_OVER_U_WEIGHT,
}
MARGINAL_REWARD_WEIGHTS = {
    "MARGINAL_TOP_WEIGHT": MARGINAL_TOP_WEIGHT,
    "MARGINAL_U1_WEIGHT": MARGINAL_U1_WEIGHT,
    "MARGINAL_COVER_WEIGHT": MARGINAL_COVER_WEIGHT,
    "MARGINAL_FILL_WEIGHT": MARGINAL_FILL_WEIGHT,
}
MARGINAL_PENALTY_WEIGHTS = {
    "MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT": MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT,
    "MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT": MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT,
    "MARGINAL_OVER_COVER_WEIGHT": MARGINAL_OVER_COVER_WEIGHT,
    "MARGINAL_BORDER_OVER_U_WEIGHT": MARGINAL_BORDER_OVER_U_WEIGHT,
    "MARGINAL_BORDER_NOT_TOP_WEIGHT": MARGINAL_BORDER_NOT_TOP_WEIGHT,
    "MARGINAL_DUPLICATE_WEIGHT": MARGINAL_DUPLICATE_WEIGHT,
    "MARGINAL_ICON_COST": MARGINAL_ICON_COST,
}


@dataclass
class IconTemplate:
    """! @brief Cropped and scaled source icon with fractional scoring masks.

    @details Stores the RGBA template, debug previews, opacity-weighted
    border/fill/empty masks, and center offsets used for placement.
    """

    name: str
    rgba: np.ndarray  # float32, BGR+A, 0..1
    preview_rgba: np.ndarray  # float32, cropped original-size template for debug display
    scaled_preview_rgba: np.ndarray  # float32, cropped template resized from original crop for debug display
    fill_mask: np.ndarray
    border_mask: np.ndarray
    empty_mask: np.ndarray
    visible_mask: np.ndarray
    high_alpha_mask: np.ndarray
    offset_x: float
    offset_y: float
    fill_bgr: np.ndarray | None = None
    border_bgr: np.ndarray | None = None
    edge_alpha: float | None = None
    has_rgb: bool = True


@dataclass
class Candidate:
    """! @brief One possible placement of an icon template in the observed image.

    @details Contains clipped image bounds, center coordinates, cropped template
    masks for the placement, and its static pre-search score.
    """

    icon_idx: int
    cx: int
    cy: int
    x0: int
    y0: int
    x1: int
    y1: int
    fill_mask: np.ndarray
    border_mask: np.ndarray
    empty_mask: np.ndarray
    visible_mask: np.ndarray
    high_alpha_mask: np.ndarray
    static_score: float
    team: str = "unknown"
    team_bgr: tuple[int, int, int] = (0, 0, 255)
    family: str = "unknown"
    t_map: np.ndarray | None = None
    u_map: np.ndarray | None = None


@dataclass
class Hypothesis:
    """! @brief Partial or complete layered icon explanation.

    @details Tracks picked candidate indices and accumulated fractional evidence
    maps used by beam search scoring. Insertion history records discovery order
    as tuples of candidate index and zero-based layer insertion index.
    """

    picks: list[int]
    insertion_history: list[tuple[int, int]]
    score: float
    fill_count: np.ndarray
    top_pred: np.ndarray
    u1_pred: np.ndarray


@dataclass
class ScoreBreakdown:
    """! @brief Detailed weighted scoring terms for adding one candidate.

    @details Carries scalar gains and penalties plus full-size debug maps that
    visualize where each term came from.
    """

    gain_top: float
    gain_u1: float
    gain_cover: float
    gain_fill: float
    pen_border_empty: float
    pen_fill_empty: float
    pen_over: float
    pen_border_over_u: float
    pen_border_not_top: float
    dup_pen: float
    total: float
    top_map: np.ndarray
    u1_map: np.ndarray
    cover_map: np.ndarray
    fill_map: np.ndarray
    border_empty_map: np.ndarray
    fill_empty_map: np.ndarray
    over_map: np.ndarray
    border_over_u_map: np.ndarray
    border_not_top_map: np.ndarray


def load_observed(path: Path) -> np.ndarray:
    """! @brief Load an observed BGR image as normalized float32 pixels.

    @param path Path to the observed image.
    @return BGR image with channel values in the range [0, 1].
    """

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr.astype(np.float32) / 255.0


def icon_family_from_name(icon_name: str) -> str:
    """Return a normalized icon family name from a processed template stem."""

    name = icon_name
    if len(name) >= 2 and name[1] == "-":
        name = name[2:]
    if name.endswith("-act"):
        name = name[:-4]
    name = name.lower()
    if name.startswith("triang"):
        return "triangle"
    if name.startswith("dot"):
        return "dot"
    if name.startswith("shield"):
        return "shield"
    if name.startswith("diamond"):
        return "diamond"
    if name.startswith("medical"):
        return "medical"
    if name.startswith("square"):
        return "square"
    return name or "unknown"


def weighted_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """! @brief Compute a weighted average with a safe unweighted fallback.

    @param values Array of values to average along axis 0.
    @param weights Per-row weights corresponding to values.
    @return Weighted mean as a float32 array.
    """

    total = float(np.sum(weights))
    if total <= MASK_EPS:
        return np.mean(values, axis=0).astype(np.float32)
    return (np.sum(values * weights[:, None], axis=0) / total).astype(np.float32)


def build_template_masks(rgba: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """! @brief Build fractional border, fill, empty, visible, and high-alpha masks.

    @param rgba Template image in BGR+A channel order with values in [0, 1].
    @return Tuple of fill, border, empty, visible, and high-alpha masks.
    """

    bgr = rgba[:, :, :3]
    alpha = rgba[:, :, 3]
    color_strength = np.linalg.norm(bgr, axis=2)

    fill_samples = (alpha >= 0.45) & (color_strength >= (18.0 / 255.0))
    if np.any(fill_samples):
        fill_bgr = weighted_average(bgr[fill_samples], alpha[fill_samples])
        fill_alpha = float(np.median(alpha[fill_samples]))
    else:
        visible = alpha > 0.05
        fill_bgr = weighted_average(bgr[visible], alpha[visible]) if np.any(visible) else np.zeros(3, dtype=np.float32)
        fill_alpha = float(np.median(alpha[visible])) if np.any(visible) else 1.0

    transparent_rgba = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    border_rgba = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    fill_rgba = np.array([fill_bgr[0], fill_bgr[1], fill_bgr[2], fill_alpha], dtype=np.float32)

    dist_transparent = np.linalg.norm(rgba - transparent_rgba.reshape(1, 1, 4), axis=2)
    dist_border = np.linalg.norm(rgba - border_rgba.reshape(1, 1, 4), axis=2)
    dist_fill = np.linalg.norm(rgba - fill_rgba.reshape(1, 1, 4), axis=2)

    material = np.minimum(dist_border, dist_fill) <= dist_transparent
    border_region = material & (dist_border <= dist_fill)
    fill_region = material & ~border_region

    border = np.where(border_region, alpha, 0.0).astype(np.float32)
    fill = np.where(fill_region, alpha, 0.0).astype(np.float32)
    empty = np.where(~material, 1.0 - alpha, 0.0).astype(np.float32)
    visible = (border + fill) > MASK_EPS
    high_alpha = alpha > 0.75
    return fill, border, empty, visible, high_alpha


def trim_and_scale_rgba(path: Path, scale: float) -> IconTemplate:
    """! @brief Load, trim, scale, and mask an RGBA icon template.

    @param path Path to the source RGBA icon.
    @param scale Uniform scale factor applied after trimming transparent edges.
    @return Prepared IconTemplate for candidate generation and compositing.
    """

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(f"Expected RGBA icon at {path}, got {raw.shape}")

    raw_f = raw.astype(np.float32) / 255.0
    alpha = raw_f[:, :, 3]
    ys, xs = np.where(alpha > 0.01)
    if xs.size == 0:
        raise RuntimeError(f"Icon has no visible alpha: {path}")

    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    trimmed = raw_f[y0:y1, x0:x1]
    preview_rgba = trimmed.copy()
    scaled_preview_rgba = preview_rgba

    orig_cx = raw.shape[1] * 0.5
    orig_cy = raw.shape[0] * 0.5
    offset_x = orig_cx - x0
    offset_y = orig_cy - y0

    if abs(scale - 1.0) > 1e-6:
        nh = max(1, int(round(trimmed.shape[0] * scale)))
        nw = max(1, int(round(trimmed.shape[1] * scale)))
        scaled_preview_rgba = cv2.resize(preview_rgba, (nw, nh), interpolation=cv2.INTER_LINEAR)
        trimmed = cv2.resize(trimmed, (nw, nh), interpolation=cv2.INTER_LINEAR)
        offset_x *= scale
        offset_y *= scale

    fill, border, empty, visible, high_alpha = build_template_masks(trimmed)
    if not np.any(border > MASK_EPS):
        border = trimmed[:, :, 3].astype(np.float32)
    if not np.any(fill > MASK_EPS):
        fill = np.maximum(0.0, trimmed[:, :, 3] - border).astype(np.float32)
    visible = (border + fill) > MASK_EPS

    return IconTemplate(
        name=path.stem,
        rgba=trimmed,
        preview_rgba=preview_rgba,
        scaled_preview_rgba=scaled_preview_rgba,
        fill_mask=fill,
        border_mask=border,
        empty_mask=empty,
        visible_mask=visible,
        high_alpha_mask=high_alpha,
        offset_x=offset_x,
        offset_y=offset_y,
    )


def load_processed_icon_templates(manifest_path: Path = PROCESSED_MAP_ICON_MANIFEST) -> list[IconTemplate]:
    """! @brief Load detector-ready icon templates from the processed icon manifest.

    @param manifest_path Path to the processed map icon manifest.
    @return Prepared IconTemplate list loaded from processed-map-icons.
    """

    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} does not exist; run process_map_icons.py or pass --reprocess-map-icons")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    icons: list[IconTemplate] = []
    for row in manifest.get("icons", []):
        def load_mask(key: str) -> np.ndarray:
            mask_path = base_dir / row[key]
            raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if raw_mask is None:
                raise FileNotFoundError(mask_path)
            return raw_mask.astype(np.float32) / 255.0

        fill = load_mask("fill_mask")
        border = load_mask("border_mask")
        empty = load_mask("empty_mask")
        visible = load_mask("visible_mask") > 0.5
        high_alpha = load_mask("high_alpha_mask") > 0.5

        rgba_filename = row.get("scaled_rgba", row.get("rgba"))
        rgba_path = base_dir / rgba_filename if rgba_filename else None
        raw = cv2.imread(str(rgba_path), cv2.IMREAD_UNCHANGED) if rgba_path is not None and rgba_path.exists() else None
        has_rgb = raw is not None and raw.ndim == 3 and raw.shape[2] == 4
        if has_rgb:
            rgba = raw.astype(np.float32) / 255.0
        else:
            approximation_path = base_dir / row["grey_scale_approximation"]
            approximation_raw = cv2.imread(str(approximation_path), cv2.IMREAD_UNCHANGED)
            if approximation_raw is None:
                raise FileNotFoundError(approximation_path)
            if approximation_raw.ndim != 3 or approximation_raw.shape[2] != 4:
                raise ValueError(f"Expected RGBA grayscale approximation at {approximation_path}, got {approximation_raw.shape}")
            rgba = approximation_raw.astype(np.float32) / 255.0

        preview_filename = row.get("preview_rgba", rgba_filename)
        preview_path = base_dir / preview_filename if preview_filename else None
        preview_raw = cv2.imread(str(preview_path), cv2.IMREAD_UNCHANGED) if preview_path is not None else None
        if preview_raw is not None and preview_raw.ndim == 3 and preview_raw.shape[2] == 4:
            preview_rgba = preview_raw.astype(np.float32) / 255.0
        else:
            preview_rgba = rgba

        icons.append(
            IconTemplate(
                name=row.get("name", rgba_path.stem if rgba_path is not None else "processed-icon"),
                rgba=rgba,
                preview_rgba=preview_rgba,
                scaled_preview_rgba=rgba,
                fill_mask=fill,
                border_mask=border,
                empty_mask=empty,
                visible_mask=visible,
                high_alpha_mask=high_alpha,
                offset_x=float(row["offset_x"]),
                offset_y=float(row["offset_y"]),
                fill_bgr=np.array(row["fill_bgr"], dtype=np.float32) if row.get("fill_bgr") is not None else None,
                border_bgr=np.array(row["border_bgr"], dtype=np.float32) if row.get("border_bgr") is not None else None,
                edge_alpha=float(row["edge_alpha"]) if row.get("edge_alpha") is not None else None,
                has_rgb=has_rgb,
            )
        )
    if not icons:
        raise RuntimeError(f"No icons listed in {manifest_path}")
    return icons


def background_median_bgr(observed: np.ndarray) -> np.ndarray:
    """! @brief Estimate the background color from the observed image border.

    @param observed BGR image with values in [0, 1].
    @return Median BGR color sampled from outer image edges.
    """

    h, w, _ = observed.shape
    border = np.concatenate([observed[0], observed[h - 1], observed[:, 0], observed[:, w - 1]], axis=0)
    return np.median(border, axis=0)


def estimate_icon_fill_border_bgr_and_alpha(icon: IconTemplate) -> tuple[np.ndarray, np.ndarray, float]:
    """! @brief Estimate representative fill, border, and edge-alpha values.

    @param icon Prepared icon template.
    @return Tuple of fill BGR, border BGR, and representative edge alpha.
    """

    if icon.fill_bgr is not None and icon.border_bgr is not None and icon.edge_alpha is not None:
        return icon.fill_bgr, icon.border_bgr, icon.edge_alpha

    rgba = icon.rgba
    alpha = rgba[:, :, 3]
    bgr = rgba[:, :, :3]
    fill_w = icon.fill_mask
    border_w = icon.border_mask
    mask = (fill_w + border_w) > MASK_EPS
    if not np.any(mask):
        raise RuntimeError(f"Icon has no visible fill estimate pixels: {icon.name}")

    if np.sum(border_w) > MASK_EPS:
        border_bgr = weighted_average(bgr.reshape(-1, 3), border_w.reshape(-1))
    else:
        border_bgr = weighted_average(bgr[mask], alpha[mask])
    if np.sum(fill_w) > MASK_EPS:
        fill_bgr = weighted_average(bgr.reshape(-1, 3), fill_w.reshape(-1))
        fill_alpha_values = alpha[fill_w > MASK_EPS]
    else:
        fill_bgr = weighted_average(bgr[mask], alpha[mask])
        fill_alpha_values = alpha[mask]

    edge_alpha = float(np.quantile(fill_alpha_values, 0.2)) if fill_alpha_values.size else 1.0
    edge_alpha = max(0.6, min(1.0, edge_alpha))
    return fill_bgr, border_bgr, edge_alpha


def over_bgr(src_bgr: np.ndarray, src_a: float, dst_bgr: np.ndarray) -> np.ndarray:
    """! @brief Alpha-composite a source BGR color over a destination color.

    @param src_bgr Source BGR color.
    @param src_a Source alpha.
    @param dst_bgr Destination BGR color.
    @return Composite BGR color.
    """

    return src_bgr * src_a + dst_bgr * (1.0 - src_a)


def fill_over_border_evidence(
    observed: np.ndarray,
    icons: list[IconTemplate],
    in_blob: np.ndarray,
    t: np.ndarray,
    dist_black: np.ndarray,
    max_distance: float | None = None,
) -> np.ndarray:
    """Build fill-over-border evidence from the closest team-color expectation."""

    if max_distance is None:
        max_distance = FILL_MATCH_DISTANCE

    best_dist_u = np.full(observed.shape[:2], np.inf, dtype=np.float32)
    for icon in icons:
        fill_bgr, border_bgr, edge_alpha = estimate_icon_fill_border_bgr_and_alpha(icon)
        expected_u = over_bgr(fill_bgr, edge_alpha, border_bgr)
        dist_u = np.linalg.norm(observed - expected_u.reshape(1, 1, 3), axis=2) * 255.0
        best_dist_u = np.minimum(best_dist_u, dist_u.astype(np.float32))

    return (
        (best_dist_u <= max_distance)
        & (best_dist_u < dist_black)
        & in_blob
        & (t <= 0)
    ).astype(np.float32)


def top_border_evidence_from_black_distance(
    dist_black: np.ndarray,
    in_blob: np.ndarray,
    max_distance: float | None = None,
) -> np.ndarray:
    """Build slightly anti-aliased top-border evidence from dark foreground pixels."""

    if max_distance is None:
        max_distance = TOP_BLACK_DISTANCE

    hard_t = ((dist_black <= max_distance) & in_blob).astype(np.float32)
    soft_t = cv2.GaussianBlur(hard_t, (3, 3), 0)
    return np.clip(np.maximum(hard_t, soft_t * 0.50) * in_blob.astype(np.float32), 0.0, 1.0)


def foreground_blob_mask(observed: np.ndarray) -> np.ndarray:
    """! @brief Build a coarse foreground blob mask from background distance.

    @param observed BGR image with values in [0, 1].
    @return Foreground mask as a uint8 image with values 0 or 255.
    """

    bg = background_median_bgr(observed)
    dist = np.linalg.norm(observed - bg.reshape(1, 1, 3), axis=2)
    mask = (dist > (18.0 / 255.0)).astype(np.uint8) * 255
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for label in range(1, num):
        if int(stats[label, cv2.CC_STAT_AREA]) >= 8:
            out[labels == label] = 255
    return out


def build_observation_maps(observed: np.ndarray, icons: list[IconTemplate]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """! @brief Derive observation evidence maps used by candidate scoring.

    @param observed BGR image with values in [0, 1].
    @param icons Prepared icon templates used to estimate colors.
    @return Tuple of top-border, under-fill-border, fill-depth, outside-blob,
    and foreground-visible maps.
    """

    blob = foreground_blob_mask(observed)
    in_blob = blob > 0
    gray_u8 = cv2.cvtColor((observed * 255.0).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.uint8)
    dist_black = np.linalg.norm(observed, axis=2) * 255.0
    t = top_border_evidence_from_black_distance(dist_black, in_blob)
    u = fill_over_border_evidence(observed, icons, in_blob, t, dist_black)
    d = np.zeros_like(gray_u8, dtype=np.float32)

    num, labels, stats, _ = cv2.connectedComponentsWithStats(blob, connectivity=8)
    for label in range(1, num):
        if int(stats[label, cv2.CC_STAT_AREA]) < 8:
            continue
        comp = labels == label
        comp_gray = gray_u8[comp].astype(np.int16)
        if comp_gray.size == 0:
            continue
        min_g = int(comp_gray.min())
        d_raw = np.clip((comp_gray - min_g) / FILL_STEP_DELTA, 0.0, float(SAT))
        d[comp] = np.maximum(d[comp], d_raw.astype(np.float32))

    e = (1.0 - in_blob.astype(np.float32)).astype(np.float32)
    fvis = np.clip(1.0 - t, 0.0, 1.0) * in_blob.astype(np.float32)
    return t, u, d, e, fvis


def placement_for_center(icon: IconTemplate, cx: int, cy: int, w: int, h: int) -> Candidate | None:
    """! @brief Create a clipped candidate placement for an icon center.

    @param icon Prepared icon template.
    @param cx Candidate center x-coordinate.
    @param cy Candidate center y-coordinate.
    @param w Observed image width.
    @param h Observed image height.
    @return Candidate clipped to the observed bounds, or None if fully outside.
    """

    ih, iw = icon.visible_mask.shape
    x0 = int(round(cx - icon.offset_x))
    y0 = int(round(cy - icon.offset_y))
    x1 = x0 + iw
    y1 = y0 + ih

    ix0 = max(0, x0)
    iy0 = max(0, y0)
    ix1 = min(w, x1)
    iy1 = min(h, y1)
    if ix0 >= ix1 or iy0 >= iy1:
        return None

    sx0 = ix0 - x0
    sy0 = iy0 - y0
    sx1 = sx0 + (ix1 - ix0)
    sy1 = sy0 + (iy1 - iy0)

    fill = icon.fill_mask[sy0:sy1, sx0:sx1]
    border = icon.border_mask[sy0:sy1, sx0:sx1]
    empty = icon.empty_mask[sy0:sy1, sx0:sx1]
    visible = icon.visible_mask[sy0:sy1, sx0:sx1]
    high_alpha = icon.high_alpha_mask[sy0:sy1, sx0:sx1]

    return Candidate(
        icon_idx=-1,
        cx=cx,
        cy=cy,
        x0=ix0,
        y0=iy0,
        x1=ix1,
        y1=iy1,
        fill_mask=fill,
        border_mask=border,
        empty_mask=empty,
        visible_mask=visible,
        high_alpha_mask=high_alpha,
        static_score=0.0,
    )


def score_static(c: Candidate, t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> float:
    """! @brief Compute a placement-only score before layered beam search.

    @param c Candidate placement to score.
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Static score for candidate preselection.
    """

    t, u = candidate_evidence_maps(c, t, u)
    sl = np.s_[c.y0:c.y1, c.x0:c.x1]
    t_roi, u_roi, d_roi, e_roi = t[sl], u[sl], d[sl], e[sl]

    border_w = c.border_mask
    fill_w = c.fill_mask

    gain_top = float(np.sum(t_roi * border_w))
    gain_u1 = float(np.sum(u_roi * border_w))
    gain_fill = float(np.sum(np.minimum(d_roi, SAT) / float(SAT) * fill_w))

    pen_border_empty = float(np.sum(e_roi * border_w))
    pen_fill_empty = float(np.sum(e_roi * fill_w))
    pen_border_over_u = float(np.sum(u_roi * border_w))
    top_weight = STATIC_TOP_WEIGHT
    u1_weight = STATIC_U1_WEIGHT
    fill_weight = STATIC_FILL_WEIGHT
    border_empty_weight = STATIC_BORDER_OUTSIDE_BLOB_WEIGHT
    fill_empty_weight = STATIC_FILL_OUTSIDE_BLOB_WEIGHT
    border_over_u_weight = STATIC_BORDER_OVER_U_WEIGHT

    return (
        top_weight * gain_top
        + u1_weight * gain_u1
        + fill_weight * gain_fill
        - border_empty_weight * pen_border_empty
        - fill_empty_weight * pen_fill_empty
        - border_over_u_weight * pen_border_over_u
    )


def candidate_evidence_maps(c: Candidate, t: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the evidence maps selected for a candidate, falling back to global maps."""

    t_map = c.t_map if c.t_map is not None else t
    u_map = c.u_map if c.u_map is not None else u
    return t_map, u_map


def nms_candidates(cands: list[Candidate], radius: int) -> list[Candidate]:
    """! @brief Apply per-icon non-maximum suppression to candidate centers.

    @param cands Candidate list sorted or unsorted by score.
    @param radius Suppression radius in pixels.
    @return Candidates kept after per-icon center suppression.
    """

    kept: list[Candidate] = []
    by_icon: dict[int, list[Candidate]] = {}
    for c in sorted(cands, key=lambda x: x.static_score, reverse=True):
        bucket = by_icon.setdefault(c.icon_idx, [])
        ok = True
        for prev in bucket:
            if (prev.cx - c.cx) ** 2 + (prev.cy - c.cy) ** 2 <= radius * radius:
                ok = False
                break
        if ok:
            bucket.append(c)
            kept.append(c)
    return kept


def generate_candidates(
    icons: list[IconTemplate], observed: np.ndarray, t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray
) -> list[Candidate]:
    """! @brief Generate and statically rank candidate placements for all icons.

    @param icons Prepared icon templates.
    @param observed BGR image with values in [0, 1].
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Score-sorted candidate placements.
    """

    h, w = observed.shape[:2]
    all_cands: list[Candidate] = []
    for icon_idx, icon in enumerate(icons):
        icon_cands: list[Candidate] = []
        for cy in range(0, h, GRID_STRIDE):
            for cx in range(0, w, GRID_STRIDE):
                c = placement_for_center(icon, cx, cy, w, h)
                if c is None:
                    continue
                c.icon_idx = icon_idx
                c.family = icon_family_from_name(icon.name)
                c.static_score = score_static(c, t, u, d, e)
                if c.static_score > 0:
                    icon_cands.append(c)
        icon_cands.sort(key=lambda x: x.static_score, reverse=True)
        icon_cands = nms_candidates(icon_cands[: STATIC_TOP_N * 2], NMS_RADIUS)
        all_cands.extend(icon_cands[:STATIC_TOP_N])
    all_cands.sort(key=lambda x: x.static_score, reverse=True)
    return all_cands


def score_breakdown(c: Candidate, h: Hypothesis, t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> ScoreBreakdown:
    """! @brief Compute marginal score terms for adding a candidate to a hypothesis.

    @param c Candidate being evaluated.
    @param h Current hypothesis.
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Full marginal score breakdown and debug maps.
    """

    t, u = candidate_evidence_maps(c, t, u)
    sl = np.s_[c.y0:c.y1, c.x0:c.x1]
    t_roi, u_roi, d_roi, e_roi = t[sl], u[sl], d[sl], e[sl]
    fill_count = h.fill_count[sl]
    top_pred = h.top_pred[sl]
    u1_pred = h.u1_pred[sl]

    border_w = c.border_mask
    fill_w = c.fill_mask
    exposed_factor = np.clip(1.0 - fill_count, 0.0, 1.0)
    under_one_factor = np.clip(1.0 - np.abs(fill_count - 1.0), 0.0, 1.0)

    top_local = np.zeros_like(t_roi, dtype=np.float32)
    top_local = t_roi * border_w * exposed_factor * np.clip(1.0 - top_pred, 0.0, 1.0)
    gain_top = float(np.sum(top_local))

    u1_local = np.zeros_like(u_roi, dtype=np.float32)
    u1_local = u_roi * border_w * under_one_factor * np.clip(1.0 - u1_pred, 0.0, 1.0)
    gain_u1 = float(np.sum(u1_local))

    cover_local = np.zeros_like(u_roi, dtype=np.float32)
    # Later candidates are inserted below the current hypothesis, so their fill
    # cannot cover or reinterpret borders that are already above them.
    gain_cover = float(np.sum(cover_local))

    need_fill = np.maximum(0.0, np.minimum(d_roi, SAT) - fill_count.astype(np.float32))
    fill_local = np.zeros_like(d_roi, dtype=np.float32)
    fill_local = need_fill / float(SAT) * fill_w
    gain_fill = float(np.sum(fill_local))

    border_empty_local = np.zeros_like(e_roi, dtype=np.float32)
    border_empty_local = e_roi * border_w
    pen_border_empty = float(np.sum(border_empty_local))

    fill_empty_local = np.zeros_like(e_roi, dtype=np.float32)
    fill_empty_local = e_roi * fill_w
    pen_fill_empty = float(np.sum(fill_empty_local))

    overcover = (u_roi > 0.65).astype(np.float32) * np.clip(fill_count, 0.0, 1.0)
    over_local = np.zeros_like(u_roi, dtype=np.float32)
    over_local = fill_w * overcover
    pen_over = float(np.sum(over_local))

    border_over_u_local = np.zeros_like(u_roi, dtype=np.float32)
    border_over_u_local = u_roi * border_w * exposed_factor * np.clip(1.0 - u1_pred, 0.0, 1.0)
    pen_border_over_u = float(np.sum(border_over_u_local))

    border_not_top_local = np.zeros_like(t_roi, dtype=np.float32)
    supported_border = np.clip(t_roi + u_roi, 0.0, 1.0)
    border_not_top_local = border_w * exposed_factor * np.clip(1.0 - supported_border, 0.0, 1.0) * np.clip(1.0 - e_roi, 0.0, 1.0)
    pen_border_not_top = float(np.sum(border_not_top_local))

    dup_pen = 0.0
    for idx in h.picks:
        p = CANDIDATES[idx]
        if same_template_family(p, c):
            dist2 = (p.cx - c.cx) ** 2 + (p.cy - c.cy) ** 2
            radius = duplicate_penalty_radius(p, c)
            if dist2 < (radius * radius):
                dup_pen += 1.0

    top_weight = MARGINAL_TOP_WEIGHT
    u1_weight = MARGINAL_U1_WEIGHT
    cover_weight = MARGINAL_COVER_WEIGHT
    fill_weight = MARGINAL_FILL_WEIGHT
    border_empty_weight = MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT
    fill_empty_weight = MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT
    over_cover_weight = MARGINAL_OVER_COVER_WEIGHT
    border_over_u_weight = MARGINAL_BORDER_OVER_U_WEIGHT
    border_not_top_weight = MARGINAL_BORDER_NOT_TOP_WEIGHT
    duplicate_weight = MARGINAL_DUPLICATE_WEIGHT
    icon_cost = MARGINAL_ICON_COST

    total = (
        top_weight * gain_top
        + u1_weight * gain_u1
        + cover_weight * gain_cover
        + fill_weight * gain_fill
        - border_empty_weight * pen_border_empty
        - fill_empty_weight * pen_fill_empty
        - over_cover_weight * pen_over
        - border_over_u_weight * pen_border_over_u
        - border_not_top_weight * pen_border_not_top
        - duplicate_weight * dup_pen
        - icon_cost
    )

    def full(local: np.ndarray) -> np.ndarray:
        """! @brief Expand a local candidate map to observed-image dimensions.

        @param local Local map in the candidate bounds.
        @return Full-size map with local values placed at the candidate bounds.
        """

        out = np.zeros_like(t, dtype=np.float32)
        out[sl] = local
        return out

    return ScoreBreakdown(
        gain_top=gain_top,
        gain_u1=gain_u1,
        gain_cover=gain_cover,
        gain_fill=gain_fill,
        pen_border_empty=pen_border_empty,
        pen_fill_empty=pen_fill_empty,
        pen_over=pen_over,
        pen_border_over_u=pen_border_over_u,
        pen_border_not_top=pen_border_not_top,
        dup_pen=dup_pen,
        total=total,
        top_map=full(top_local),
        u1_map=full(u1_local),
        cover_map=full(cover_local),
        fill_map=full(fill_local),
        border_empty_map=full(border_empty_local),
        fill_empty_map=full(fill_empty_local),
        over_map=full(over_local),
        border_over_u_map=full(border_over_u_local),
        border_not_top_map=full(border_not_top_local),
    )


def marginal_score(c: Candidate, h: Hypothesis, t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> float:
    """! @brief Return only the marginal total for adding a candidate.

    @param c Candidate being evaluated.
    @param h Current hypothesis.
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Marginal total score.
    """

    return score_breakdown(c, h, t, u, d, e).total


def same_template_family(a: Candidate, b: Candidate) -> bool:
    """Return true for same-shape alternatives such as C-dot/W-dot or C-triang/W-triang."""

    if a.family != "unknown" and b.family != "unknown":
        return a.family == b.family

    a_visible = float(np.sum(a.visible_mask))
    b_visible = float(np.sum(b.visible_mask))
    if a_visible <= MASK_EPS or b_visible <= MASK_EPS:
        return False
    return min(a_visible, b_visible) / max(a_visible, b_visible) >= 0.85


def is_vehicle_family_candidate(candidate: Candidate) -> bool:
    """Classify a template family by visible area; triangles are substantially larger than dots."""

    if candidate.family != "unknown":
        return candidate.family == "triangle"
    return float(np.sum(candidate.visible_mask)) > 900.0


def duplicate_penalty_radius(a: Candidate, b: Candidate) -> int:
    """Use a wider near-duplicate penalty for vehicle-shaped candidates."""

    if is_vehicle_family_candidate(a) and is_vehicle_family_candidate(b):
        return NMS_RADIUS * 2
    return NMS_RADIUS


def replay_hypothesis(picks: list[int], shape: tuple[int, int], t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> Hypothesis:
    """! @brief Rebuild a hypothesis state by replaying candidate picks.

    @param picks Candidate indices to replay in order.
    @param shape Observed image shape as (height, width).
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Reconstructed hypothesis.
    """

    hyp = Hypothesis(
        picks=[],
        insertion_history=[],
        score=0.0,
        fill_count=np.zeros(shape, dtype=np.float32),
        top_pred=np.zeros(shape, dtype=np.float32),
        u1_pred=np.zeros(shape, dtype=np.float32),
    )
    for ci in picks:
        c = CANDIDATES[ci]
        breakdown = score_breakdown(c, hyp, t, u, d, e)
        hyp = apply_candidate(c, hyp, t, u)
        hyp.picks.append(ci)
        hyp.score += breakdown.total
    return hyp


def best_inserted_hypothesis(
    hyp: Hypothesis,
    candidate_idx: int,
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> tuple[float, Hypothesis] | None:
    """! @brief Find the best layer insertion for adding one candidate.

    @param hyp Current hypothesis.
    @param candidate_idx Candidate index to insert.
    @param shape Observed image shape as (height, width).
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Tuple of marginal gain and inserted hypothesis, or None if no gain.
    """

    best_gain = float("-inf")
    best_hyp: Hypothesis | None = None
    best_pos = -1
    for pos in range(len(hyp.picks) + 1):
        picks = hyp.picks.copy()
        picks.insert(pos, candidate_idx)
        h2 = replay_hypothesis(picks, shape, t, u, d, e)
        gain = h2.score - hyp.score
        if gain > best_gain:
            best_gain = gain
            best_hyp = h2
            best_pos = pos

    if best_hyp is None or best_gain <= 0:
        return None
    best_hyp.insertion_history = hyp.insertion_history.copy()
    best_hyp.insertion_history.append((candidate_idx, best_pos))
    return best_gain, best_hyp


def best_rejected_candidate(hyp: Hypothesis, t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> int | None:
    """! @brief Find the highest-scoring candidate not present in a hypothesis.

    @param hyp Completed hypothesis.
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Candidate index for the best rejected candidate, or None.
    """

    rejected: list[tuple[float, int]] = []
    for i, c in enumerate(CANDIDATES[:STATIC_TOP_N]):
        if i in hyp.picks:
            continue
        rejected.append((marginal_score(c, hyp, t, u, d, e), i))
    if not rejected:
        return None
    rejected.sort(key=lambda item: item[0], reverse=True)
    return rejected[0][1]


def apply_candidate(c: Candidate, h: Hypothesis, t: np.ndarray, u: np.ndarray) -> Hypothesis:
    """! @brief Apply a candidate to a hypothesis and update predicted maps.

    @param c Candidate to apply.
    @param h Current hypothesis.
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @return New hypothesis state with candidate effects applied.
    """

    fill_count = h.fill_count.copy()
    top_pred = h.top_pred.copy()
    u1_pred = h.u1_pred.copy()

    sl = np.s_[c.y0:c.y1, c.x0:c.x1]
    border_w = c.border_mask
    fill_w = c.fill_mask

    fc_roi = fill_count[sl]
    tp_roi = top_pred[sl]
    u1_roi = u1_pred[sl]

    layers_above = fc_roi.copy()
    top_add = border_w * np.clip(1.0 - layers_above, 0.0, 1.0)
    u1_add = border_w * np.clip(1.0 - np.abs(layers_above - 1.0), 0.0, 1.0)
    np.maximum(tp_roi, top_add, out=tp_roi)
    np.maximum(u1_roi, u1_add, out=u1_roi)

    fc_roi[:, :] = np.minimum(SAT, fc_roi + fill_w)

    return Hypothesis(
        picks=h.picks.copy(),
        insertion_history=h.insertion_history.copy(),
        score=h.score,
        fill_count=fill_count,
        top_pred=top_pred,
        u1_pred=u1_pred,
    )


def beam_search(cands: list[Candidate], shape: tuple[int, int], t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> list[Hypothesis]:
    """! @brief Search for high-scoring layered icon hypotheses.

    @param cands Candidate placements sorted by static score.
    @param shape Observed image shape as (height, width).
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @return Best hypotheses sorted by accumulated score.
    """

    h, w = shape
    start = Hypothesis(
        picks=[],
        insertion_history=[],
        score=0.0,
        fill_count=np.zeros((h, w), dtype=np.float32),
        top_pred=np.zeros((h, w), dtype=np.float32),
        u1_pred=np.zeros((h, w), dtype=np.float32),
    )
    beam = [start]
    best = [start]

    for _step in range(MAX_ICONS):
        expanded: list[Hypothesis] = []
        best_gain = 0.0
        for hyp in beam:
            for i, c in enumerate(cands[:STATIC_TOP_N]):
                if i in hyp.picks:
                    continue
                inserted = best_inserted_hypothesis(hyp, i, shape, t, u, d, e)
                if inserted is None:
                    continue
                gain, h2 = inserted
                expanded.append(h2)
                if gain > best_gain:
                    best_gain = gain

        if not expanded:
            break

        expanded.sort(key=lambda x: x.score, reverse=True)
        pruned: list[Hypothesis] = []
        signatures: set[tuple[int, ...]] = set()
        for h2 in expanded:
            sig = tuple(sorted(h2.picks))
            if sig in signatures:
                continue
            signatures.add(sig)
            pruned.append(h2)
            if len(pruned) >= BEAM_WIDTH:
                break
        beam = pruned
        best.extend(beam)

    best.sort(key=lambda x: x.score, reverse=True)
    return best[:BEAM_WIDTH]


def composite_icons(
    observed_shape: tuple[int, int], icons: list[IconTemplate], picks: Iterable[int], draw_order: list[int], bg_bgr: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """! @brief Render picked candidates over a background color.

    @param observed_shape Output image shape as (height, width).
    @param icons Prepared icon templates.
    @param picks Candidate indices included in the hypothesis.
    @param draw_order Candidate indices in compositing order.
    @param bg_bgr Background BGR color.
    @return Tuple of rendered BGR image and border-emphasis weight map.
    """

    h, w = observed_shape
    canvas = np.zeros((h, w, 4), dtype=np.float32)
    canvas[:, :, :3] = bg_bgr.reshape(1, 1, 3)
    canvas[:, :, 3] = 1.0
    border_weight = np.zeros((h, w), dtype=np.float32)

    for idx in draw_order:
        c = CANDIDATES[idx]
        icon = icons[c.icon_idx]

        x0, y0, x1, y1 = c.x0, c.y0, c.x1, c.y1
        sw = x1 - x0
        sh = y1 - y0
        src_x0 = int(round(c.cx - icon.offset_x))
        src_y0 = int(round(c.cy - icon.offset_y))
        sx0 = x0 - src_x0
        sy0 = y0 - src_y0
        sx1 = sx0 + sw
        sy1 = sy0 + sh
        src = icon.rgba[sy0:sy1, sx0:sx1]

        dst = canvas[y0:y1, x0:x1]
        src_rgb = src[:, :, :3]
        src_a = src[:, :, 3:4]
        dst[:, :, :3] = src_rgb * src_a + dst[:, :, :3] * (1.0 - src_a)
        dst[:, :, 3:4] = src_a + dst[:, :, 3:4] * (1.0 - src_a)

        border_weight[y0:y1, x0:x1][c.high_alpha_mask] = 1.0

    return canvas[:, :, :3], border_weight


def verify_hypotheses(hyps: list[Hypothesis], observed: np.ndarray, icons: list[IconTemplate], t: np.ndarray, u: np.ndarray, d: np.ndarray) -> tuple[Hypothesis, np.ndarray, np.ndarray]:
    """! @brief Select the best hypothesis by RGB recomposition and evidence gaps.

    @param hyps Candidate hypotheses from beam search.
    @param observed BGR image with values in [0, 1].
    @param icons Prepared icon templates.
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @return Best hypothesis, rendered image, and RGB error map.
    """

    bg = background_median_bgr(observed)
    best_h = hyps[0]
    best_render = observed.copy()
    best_err_map = np.zeros(observed.shape[:2], dtype=np.float32)
    best_score = float("inf")

    for h in hyps[:8]:
        if not h.picks:
            continue
        orders: list[list[int]] = []
        orders.append(h.picks.copy())
        orders.append(list(reversed(h.picks)))
        orders.append(sorted(h.picks, key=lambda i: CANDIDATES[i].cy))

        local_best = float("inf")
        local_img = None
        local_err_map = None
        for order in orders:
            render, border_w = composite_icons(observed.shape[:2], icons, h.picks, order, bg)
            diff = np.linalg.norm(render - observed, axis=2)
            weighted = diff * (1.2 + 1.8 * border_w)
            rgb_err = float(np.mean(weighted))

            unexplained_t = float(np.mean(np.maximum(0.0, t - h.top_pred.astype(np.float32))))
            unexplained_u = float(np.mean(np.maximum(0.0, u - h.u1_pred.astype(np.float32))))
            fill_mismatch = float(np.mean(np.abs(np.minimum(h.fill_count.astype(np.float32), SAT) - np.minimum(d, SAT)) * (1.0 - t)))

            final = (
                rgb_err
                + VERIFY_T_WEIGHT * unexplained_t
                + VERIFY_U_WEIGHT * unexplained_u
                + VERIFY_FILL_MISMATCH_WEIGHT * fill_mismatch
                + VERIFY_ICON_COST * len(h.picks)
            )
            if final < local_best:
                local_best = final
                local_img = render
                local_err_map = diff

        if local_best < best_score and local_img is not None and local_err_map is not None:
            best_score = local_best
            best_h = h
            best_render = local_img
            best_err_map = local_err_map

    return best_h, best_render, best_err_map


def as_panel(img_bgr_f: np.ndarray, label: str) -> np.ndarray:
    """! @brief Convert a normalized BGR image into a labeled debug panel.

    @param img_bgr_f BGR image with values in [0, 1].
    @param label Panel label text.
    @return uint8 BGR panel image.
    """

    img = np.clip(img_bgr_f * 255.0, 0, 255).astype(np.uint8)
    pad = 28
    width = max(img.shape[1], MIN_PANEL_WIDTH)
    panel = np.full((img.shape[0] + pad, width, 3), 245, dtype=np.uint8)
    panel[pad:, : img.shape[1]] = img
    cv2.putText(panel, label, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return panel


def mask_panel(mask: np.ndarray, label: str) -> np.ndarray:
    """! @brief Convert a scalar mask into a labeled grayscale debug panel.

    @param mask Scalar mask as uint8 or normalized float values.
    @param label Panel label text.
    @return uint8 BGR panel image.
    """

    if mask.dtype != np.uint8:
        show = np.clip(mask * 255.0, 0, 255).astype(np.uint8)
    else:
        show = mask
    return as_panel(cv2.cvtColor(show, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0, label)


def annotate_detections(base: np.ndarray, picks: list[int], icons: list[IconTemplate], rejected_pick: int | None = None) -> np.ndarray:
    """! @brief Draw detected and optionally rejected candidate centers.

    @param base Base BGR image with values in [0, 1].
    @param picks Selected candidate indices.
    @param icons Prepared icon templates.
    @param rejected_pick Optional candidate index for the best rejected placement.
    @return Annotated BGR image with values in [0, 1].
    """

    out = (np.clip(base, 0.0, 1.0) * 255.0).astype(np.uint8)
    for i, ci in enumerate(picks, start=1):
        c = CANDIDATES[ci]
        color = (0, 180, 255) if icons[c.icon_idx].name.startswith("C-dot") else (0, 255, 0)
        cv2.circle(out, (c.cx, c.cy), 5, color, 1, cv2.LINE_AA)
        cv2.putText(out, f"{i}:{icons[c.icon_idx].name}", (c.cx + 6, c.cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    if rejected_pick is not None:
        c = CANDIDATES[rejected_pick]
        color = (0, 0, 255)
        cv2.drawMarker(out, (c.cx, c.cy), color, cv2.MARKER_TILTED_CROSS, 11, 1, cv2.LINE_AA)
        cv2.circle(out, (c.cx, c.cy), 6, color, 1, cv2.LINE_AA)
        cv2.putText(out, f"X:{icons[c.icon_idx].name}", (c.cx + 6, c.cy + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_AA)
    return out.astype(np.float32) / 255.0


def pad_panel_width(panel: np.ndarray, width: int) -> np.ndarray:
    """! @brief Right-pad a panel to a requested width.

    @param panel Panel image to pad.
    @param width Target width in pixels.
    @return Original panel or a padded copy.
    """

    if panel.shape[1] >= width:
        return panel
    out = np.full((panel.shape[0], width, panel.shape[2]), 245, dtype=panel.dtype)
    out[:, : panel.shape[1]] = panel
    return out


def pad_panel_height(panel: np.ndarray, height: int) -> np.ndarray:
    """! @brief Bottom-pad a panel to a requested height.

    @param panel Panel image to pad.
    @param height Target height in pixels.
    @return Original panel or a padded copy.
    """

    if panel.shape[0] >= height:
        return panel
    out = np.full((height, panel.shape[1], panel.shape[2]), 245, dtype=panel.dtype)
    out[: panel.shape[0], :] = panel
    return out


def side_by_side_panels(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """! @brief Combine two panels horizontally with matching heights.

    @param left Left panel image.
    @param right Right panel image.
    @return Horizontally stacked panel image.
    """

    height = max(left.shape[0], right.shape[0])
    return np.hstack([pad_panel_height(left, height), pad_panel_height(right, height)])


def gain_panel(mask: np.ndarray, label: str, value: float) -> np.ndarray:
    """! @brief Render a normalized gain map with its scalar value.

    @param mask Gain map to display.
    @param label Panel label prefix.
    @param value Scalar gain value shown in the label.
    @return uint8 BGR panel image.
    """

    if np.max(mask) > 1.0:
        show = np.clip(mask / np.max(mask), 0.0, 1.0)
    else:
        show = np.clip(mask, 0.0, 1.0)
    return mask_panel(show, f"{label}: {value:.1f}")


def penalty_panel(mask: np.ndarray, label: str, value: float) -> np.ndarray:
    """! @brief Render a normalized penalty map with its scalar value.

    @param mask Penalty map to display.
    @param label Panel label prefix.
    @param value Scalar penalty value shown in the label.
    @return uint8 BGR panel image.
    """

    return gain_panel(mask, f"{label} penalty", value)


def parse_candidate_columns(value: str) -> tuple[str, ...]:
    """! @brief Parse and validate a comma-separated candidate debug column list.

    @param value Comma-separated candidate column names.
    @return Ordered tuple of validated column names.
    """

    columns = tuple(part.strip() for part in value.split(",") if part.strip())
    if not columns:
        raise argparse.ArgumentTypeError("at least one candidate column is required")
    invalid = [column for column in columns if column not in CANDIDATE_COLUMN_CHOICES]
    if invalid:
        choices = ", ".join(CANDIDATE_COLUMN_CHOICES)
        raise argparse.ArgumentTypeError(f"unknown candidate column(s): {', '.join(invalid)}; choices: {choices}")
    return columns


def placed_template_panel(
    c: Candidate,
    icons: list[IconTemplate],
    shape: tuple[int, int],
    label: str,
    weighted_score: float,
) -> np.ndarray:
    """! @brief Render a placed template preview for one candidate.

    @param c Candidate placement to preview.
    @param icons Prepared icon templates.
    @param shape Output panel image shape as (height, width).
    @param label Label prefix for the placement panel.
    @param weighted_score Candidate marginal or static weighted score.
    @return uint8 BGR panel image.
    """

    canvas = np.full((*shape, 3), 0.82, dtype=np.float32)
    icon = icons[c.icon_idx]

    src_x0 = int(round(c.cx - icon.offset_x))
    src_y0 = int(round(c.cy - icon.offset_y))
    sx0 = c.x0 - src_x0
    sy0 = c.y0 - src_y0
    sx1 = sx0 + (c.x1 - c.x0)
    sy1 = sy0 + (c.y1 - c.y0)
    src = icon.rgba[sy0:sy1, sx0:sx1]

    dst = canvas[c.y0:c.y1, c.x0:c.x1]
    src_bgr = src[:, :, :3]
    src_a = src[:, :, 3:4]
    dst[:, :, :] = src_bgr * src_a + dst[:, :, :] * (1.0 - src_a)

    img = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    pad_top = 28
    pad_bottom = 24
    width = max(img.shape[1], MIN_PANEL_WIDTH)
    out = np.full((img.shape[0] + pad_top + pad_bottom, width, 3), 245, dtype=np.uint8)
    out[pad_top : pad_top + img.shape[0], : img.shape[1]] = img
    cv2.putText(out, f"{label} placed {icon.name} at ({c.cx}, {c.cy})", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(
        out,
        f"score unscaled {c.static_score:.1f} (scaled {weighted_score:.1f})",
        (4, pad_top + img.shape[0] + 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    y = pad_top + c.cy
    x = c.cx
    cv2.circle(out, (x, y), 4, (0, 180, 255), 1, cv2.LINE_AA)
    cv2.drawMarker(out, (x, y), (0, 180, 255), cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
    return out


def debug_prediction_row(
    c: Candidate,
    icons: list[IconTemplate],
    shape: tuple[int, int],
    breakdown: ScoreBreakdown,
    label: str,
    columns: tuple[str, ...],
) -> np.ndarray:
    """! @brief Build one horizontal row of per-term debug panels.

    @param c Candidate placement being visualized.
    @param icons Prepared icon templates.
    @param shape Debug map shape as (height, width).
    @param breakdown Score breakdown for the candidate.
    @param label Label prefix for row panels.
    @param columns Ordered candidate debug columns to render.
    @return uint8 BGR row image.
    """

    panel_by_column = {
        "placed": lambda: placed_template_panel(c, icons, shape, label, breakdown.total),
        "top": lambda: gain_panel(breakdown.top_map, f"{label} top border gain", breakdown.gain_top),
        "u1": lambda: gain_panel(breakdown.u1_map, f"{label} under-one border gain", breakdown.gain_u1),
        "cover": lambda: gain_panel(breakdown.cover_map, f"{label} fill cover gain", breakdown.gain_cover),
        "fill": lambda: gain_panel(breakdown.fill_map, f"{label} fill-depth gain", breakdown.gain_fill),
        "border-empty": lambda: penalty_panel(breakdown.border_empty_map, f"{label} border outside blob", breakdown.pen_border_empty),
        "fill-empty": lambda: penalty_panel(breakdown.fill_empty_map, f"{label} fill outside blob", breakdown.pen_fill_empty),
        "over": lambda: penalty_panel(breakdown.over_map, f"{label} over-cover", breakdown.pen_over),
        "border-over-u": lambda: penalty_panel(breakdown.border_over_u_map, f"{label} border-over-U", breakdown.pen_border_over_u),
        "border-not-top": lambda: penalty_panel(breakdown.border_not_top_map, f"{label} border not top", breakdown.pen_border_not_top),
    }
    row_panels = [panel_by_column[column]() for column in columns]
    row_h = max(p.shape[0] for p in row_panels)
    padded = []
    for panel in row_panels:
        if panel.shape[0] < row_h:
            out = np.full((row_h, panel.shape[1], 3), 245, dtype=panel.dtype)
            out[: panel.shape[0], :] = panel
            panel = out
        padded.append(panel)
    return np.hstack(padded)


def separator_row(width: int) -> np.ndarray:
    """! @brief Create a horizontal separator for debug output.

    @param width Separator width in pixels.
    @return uint8 BGR separator row.
    """

    out = np.full((14, width, 3), 245, dtype=np.uint8)
    out[8:, :] = 0
    return out


def debug_prediction_rows(
    picks: list[int],
    icons: list[IconTemplate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
    columns: tuple[str, ...],
    show_first_runner_ups: bool,
    show_failing_candidate_row: bool,
) -> np.ndarray | None:
    """! @brief Build debug rows for selected picks and the best rejected candidate.

    @param picks Selected candidate indices.
    @param icons Prepared icon templates.
    @param shape Debug map shape as (height, width).
    @param t Top-border evidence map.
    @param u Under-fill-border evidence map.
    @param d Fill-depth evidence map.
    @param e Outside-blob penalty map.
    @param columns Ordered candidate debug columns to render.
    @param show_first_runner_ups Whether to show runner-up rows for the first choice.
    @param show_failing_candidate_row Whether to show the best rejected candidate row.
    @return Stacked debug rows, or None when there are no picks.
    """

    if not picks:
        return None

    hyp = Hypothesis(
        picks=[],
        insertion_history=[],
        score=0.0,
        fill_count=np.zeros(shape, dtype=np.float32),
        top_pred=np.zeros(shape, dtype=np.float32),
        u1_pred=np.zeros(shape, dtype=np.float32),
    )
    rows: list[np.ndarray] = []

    first_ci = picks[0]
    first_c = CANDIDATES[first_ci]
    first_breakdown = score_breakdown(first_c, hyp, t, u, d, e)
    rows.append(debug_prediction_row(first_c, icons, shape, first_breakdown, "1 choice", columns))

    if show_first_runner_ups:
        runner_pool: list[tuple[float, int, ScoreBreakdown]] = []
        for i, c in enumerate(CANDIDATES[:STATIC_TOP_N]):
            if i == first_ci:
                continue
            breakdown = score_breakdown(c, hyp, t, u, d, e)
            runner_pool.append((breakdown.total, i, breakdown))
        runner_pool.sort(key=lambda item: item[0], reverse=True)
        for runner_idx, (_score, ci, breakdown) in enumerate(runner_pool[:3], start=1):
            rows.append(debug_prediction_row(CANDIDATES[ci], icons, shape, breakdown, f"1 runner-up {runner_idx}", columns))

    hyp = apply_candidate(first_c, hyp, t, u)
    hyp.picks.append(first_ci)
    hyp.score += first_breakdown.total

    for step, ci in enumerate(picks[1:MAX_DEBUG_ROWS], start=2):
        c = CANDIDATES[ci]
        breakdown = score_breakdown(c, hyp, t, u, d, e)
        rows.append(debug_prediction_row(c, icons, shape, breakdown, f"{step} choice", columns))
        hyp = apply_candidate(c, hyp, t, u)
        hyp.picks.append(ci)
        hyp.score += breakdown.total

    if show_failing_candidate_row:
        rejected: list[tuple[float, int, ScoreBreakdown]] = []
        for i, c in enumerate(CANDIDATES[:STATIC_TOP_N]):
            if i in hyp.picks:
                continue
            breakdown = score_breakdown(c, hyp, t, u, d, e)
            rejected.append((breakdown.total, i, breakdown))
        if rejected:
            rejected.sort(key=lambda item: item[0], reverse=True)
            _score, ci, breakdown = rejected[0]
            rows.append(debug_prediction_row(CANDIDATES[ci], icons, shape, breakdown, "best rejected", columns))

    width = max(row.shape[1] for row in rows)
    padded_rows = [pad_panel_width(row, width) for row in rows]
    if len(padded_rows) > 4:
        padded_rows.insert(4, separator_row(width))
    return np.vstack(padded_rows)


def left_icon_column(icons: list[IconTemplate], target_height: int) -> np.ndarray:
    """! @brief Build the left-side icon legend column for the debug stack.

    @param icons Prepared icon templates.
    @param target_height Height to match the main debug stack.
    @return uint8 BGR legend column.
    """

    title_h = 30
    col = np.full((target_height, LEFT_COL_WIDTH, 3), 238, dtype=np.uint8)
    cv2.putText(col, "Icon T/U/E", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)

    y = title_h
    for icon in icons:
        p = icon_teud_panel(icon, icon.name, LEFT_COL_WIDTH - 8)
        ph, pw = p.shape[:2]
        if y + ph >= target_height:
            break
        col[y : y + ph, 4 : 4 + pw] = p
        y += ph + 8
    return col


def icon_teud_panel(icon: IconTemplate, title: str, width: int = LEFT_COL_WIDTH) -> np.ndarray:
    """! @brief Build a template legend panel showing original, T, U, and E masks.

    @param icon Prepared icon template.
    @param title Panel title.
    @param width Panel width in pixels.
    @return uint8 BGR legend panel.
    """

    orig = icon.preview_rgba

    def mask_rgba(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        """! @brief Convert a scalar mask to an opaque grayscale RGBA image.

        @param mask Normalized scalar mask.
        @param size Output size as (width, height).
        @return uint8 RGBA mask image.
        """

        sw = cv2.resize(np.clip(mask, 0.0, 1.0), size, interpolation=cv2.INTER_NEAREST)
        sw = np.clip(sw * 255.0, 0, 255).astype(np.uint8)
        rgba = np.zeros((size[1], size[0], 4), dtype=np.uint8)
        rgba[:, :, :3] = cv2.cvtColor(sw, cv2.COLOR_GRAY2BGR)
        rgba[:, :, 3] = 255
        return rgba

    orig_mask_size = (orig.shape[1], orig.shape[0])

    blocks = [
        ("Original", orig, orig_mask_size),
        ("T", None, orig_mask_size),
        ("U", None, orig_mask_size),
        ("E", None, orig_mask_size),
    ]

    def row_h_for(size: tuple[int, int]) -> int:
        """! @brief Return the row height for a legend block size.

        @param size Block size as (width, height).
        @return Block height in pixels.
        """

        return size[1]

    h = 24 + sum(row_h_for(size) + 4 for _label, _img, size in blocks) + 8
    panel = np.full((h, width, 3), 245, dtype=np.uint8)
    cv2.putText(panel, title, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (20, 20, 20), 1, cv2.LINE_AA)

    y = 24
    for label, img, size in blocks:
        if img is None:
            if label == "T":
                img = mask_rgba(icon.border_mask, size)
            elif label == "U":
                img = mask_rgba(icon.fill_mask, size)
            else:
                img = mask_rgba(icon.empty_mask, size)
        else:
            img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
        if img.shape[2] == 4:
            checker = np.full(img[:, :, :3].shape, 220, dtype=np.uint8)
            checker[::2, ::2] = 190
            checker[1::2, 1::2] = 190
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            shown = (img[:, :, :3].astype(np.float32) * alpha + checker.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)
        else:
            shown = img[:, :, :3]
        panel[y : y + shown.shape[0], 6 : 6 + shown.shape[1]] = shown
        cv2.rectangle(panel, (6, y), (6 + shown.shape[1], y + shown.shape[0]), (50, 50, 50), 1)
        cv2.putText(panel, label, (6 + shown.shape[1] + 8, y + min(16, shown.shape[0] - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1, cv2.LINE_AA)
        y += shown.shape[0] + 4
    return panel


def main() -> None:
    """! @brief Run classification, verification, debug rendering, and reporting.

    @return None.
    """

    parser = argparse.ArgumentParser(description="Detect overlapping Foxhole map icons in a well-behaved input image.")
    parser.add_argument(
        "--reprocess-map-icons",
        action="store_true",
        help="Regenerate processed-map-icons from game-assets before detection",
    )
    parser.add_argument(
        "--candidate-columns",
        type=parse_candidate_columns,
        default=DEFAULT_CANDIDATE_COLUMNS,
        help=(
            "Comma-separated candidate debug columns. Choices: "
            + ", ".join(CANDIDATE_COLUMN_CHOICES)
            + f". Default: {','.join(DEFAULT_CANDIDATE_COLUMNS)}"
        ),
    )
    parser.add_argument(
        "--show-first-runner-ups",
        action="store_true",
        help="Show runner-up candidate rows for the first choice",
    )
    parser.add_argument(
        "--show-failing-candidate-row",
        action="store_true",
        help="Show the best rejected/failing candidate row",
    )
    parser.add_argument(
        "--show-failing-candidate-center",
        action="store_true",
        help="Mark the best rejected/failing candidate center in the detected centers panel",
    )
    args = parser.parse_args()

    if args.reprocess_map_icons:
        from process_map_icons import process_map_icons

        process_map_icons()

    observed = load_observed(INPUT_PATH)
    icons = load_processed_icon_templates()
    if not all(icon.has_rgb for icon in icons):
        print("##################################################################################")
        print("### WARNING: RUN process_map_icons.py FIRST ON GAME ASSETS FOR BETTER ACCURACY ###")
        print("##################################################################################")

    t, u, d, e, _fvis = build_observation_maps(observed, icons)

    global CANDIDATES
    CANDIDATES = generate_candidates(icons, observed, t, u, d, e)
    if not CANDIDATES:
        raise RuntimeError("No candidates produced")

    hyps = beam_search(CANDIDATES, observed.shape[:2], t, u, d, e)
    best_h, best_render, err_map = verify_hypotheses(hyps, observed, icons, t, u, d)

    completed_h = replay_hypothesis(best_h.picks, observed.shape[:2], t, u, d, e)
    rejected_pick = best_rejected_candidate(completed_h, t, u, d, e)
    annotated_rejected_pick = rejected_pick if args.show_failing_candidate_center else None
    annotated = annotate_detections(observed, best_h.picks, icons, annotated_rejected_pick)
    top_pred = best_h.top_pred.astype(np.float32)
    u1_pred = best_h.u1_pred.astype(np.float32)
    incremental_rows = debug_prediction_rows(
        best_h.picks,
        icons,
        observed.shape[:2],
        t,
        u,
        d,
        e,
        args.candidate_columns,
        args.show_first_runner_ups,
        args.show_failing_candidate_row,
    )

    panels = [
        as_panel(observed, "Original (Unedited)"),
        mask_panel(foreground_blob_mask(observed), "Blob/Foreground"),
        mask_panel(t, f"T: Top Border color distance <= {TOP_BLACK_DISTANCE:.0f}"),
        mask_panel(u, f"U: Fill-over-border color distance <= {FILL_MATCH_DISTANCE:.0f}"),
        mask_panel(np.clip(d / SAT, 0.0, 1.0), "D: Capped Fill Evidence"),
    ]
    if incremental_rows is not None:
        panels.append(incremental_rows)
    panels.extend(
        [
            mask_panel(top_pred, "Predicted Top Border"),
            mask_panel(u1_pred, "Predicted Under-1-Fill Border"),
            side_by_side_panels(as_panel(best_render, "Best RGB Recomposition"), as_panel(observed, "Original (Comparison)")),
            mask_panel(np.clip(err_map / np.maximum(1e-6, np.percentile(err_map, 95)), 0.0, 1.0), "RGB Error Heat"),
            as_panel(annotated, "Detected Centers"),
        ]
    )

    stack_width = max(panel.shape[1] for panel in panels)
    stack = np.vstack([pad_panel_width(panel, stack_width) for panel in panels])
    left_col = left_icon_column(icons, stack.shape[0])
    stack = np.hstack([left_col, stack])
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUTPUT_PATH), stack)

    print(f"Wrote: {OUTPUT_PATH}")
    print(f"Detected icons: {len(best_h.picks)}")
    print("Detection/insertion order:")
    for i, (ci, insertion_idx) in enumerate(best_h.insertion_history, start=1):
        c = CANDIDATES[ci]
        print(f"  {i}. inserted at layer index {insertion_idx}: {icons[c.icon_idx].name} at ({c.cx}, {c.cy})")
    print("Final layer order:")
    for i, ci in enumerate(best_h.picks, start=1):
        c = CANDIDATES[ci]
        print(f"  {i}. {icons[c.icon_idx].name} at ({c.cx}, {c.cy})")
    if rejected_pick is not None:
        c = CANDIDATES[rejected_pick]
        breakdown = score_breakdown(c, completed_h, t, u, d, e)
        print("Best rejected candidate:")
        print(f"  {icons[c.icon_idx].name} at ({c.cx}, {c.cy})")
        print(f"  static score: {c.static_score:.3f}")
        print(f"  scaled marginal score: {breakdown.total:.3f}")
        print("  threshold to be accepted: > 0 after per-icon cost")
        print("  weighted score terms:")
        print(f"    + top border: {MARGINAL_TOP_WEIGHT * breakdown.gain_top:.3f} ({MARGINAL_TOP_WEIGHT} * {breakdown.gain_top:.3f})")
        print(f"    + under-one border: {MARGINAL_U1_WEIGHT * breakdown.gain_u1:.3f} ({MARGINAL_U1_WEIGHT} * {breakdown.gain_u1:.3f})")
        print(f"    + fill cover: {MARGINAL_COVER_WEIGHT * breakdown.gain_cover:.3f} ({MARGINAL_COVER_WEIGHT} * {breakdown.gain_cover:.3f})")
        print(f"    + fill depth: {MARGINAL_FILL_WEIGHT * breakdown.gain_fill:.3f} ({MARGINAL_FILL_WEIGHT} * {breakdown.gain_fill:.3f})")
        print(f"    - border outside blob: {MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT * breakdown.pen_border_empty:.3f} ({MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT} * {breakdown.pen_border_empty:.3f})")
        print(f"    - fill outside blob: {MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT * breakdown.pen_fill_empty:.3f} ({MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT} * {breakdown.pen_fill_empty:.3f})")
        print(f"    - over cover: {MARGINAL_OVER_COVER_WEIGHT * breakdown.pen_over:.3f} ({MARGINAL_OVER_COVER_WEIGHT} * {breakdown.pen_over:.3f})")
        print(f"    - border over U: {MARGINAL_BORDER_OVER_U_WEIGHT * breakdown.pen_border_over_u:.3f} ({MARGINAL_BORDER_OVER_U_WEIGHT} * {breakdown.pen_border_over_u:.3f})")
        print(f"    - border not top: {MARGINAL_BORDER_NOT_TOP_WEIGHT * breakdown.pen_border_not_top:.3f} ({MARGINAL_BORDER_NOT_TOP_WEIGHT} * {breakdown.pen_border_not_top:.3f})")
        print(f"    - duplicate: {MARGINAL_DUPLICATE_WEIGHT * breakdown.dup_pen:.3f} ({MARGINAL_DUPLICATE_WEIGHT} * {breakdown.dup_pen:.3f})")
        print(f"    - icon cost: {MARGINAL_ICON_COST:.3f}")


if __name__ == "__main__":
    CANDIDATES: list[Candidate] = []
    main()
