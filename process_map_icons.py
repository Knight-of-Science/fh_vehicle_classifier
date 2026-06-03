from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from utils.config import ICON_SCALE, MAP_ICON_SOURCE_ROOT, MAP_ICON_SPECS, MASK_EPS, PROCESSED_MAP_ICON_MANIFEST, PROCESSED_MAP_ICON_ROOT, ROOT


def load_rgba(path: Path) -> np.ndarray:
    """! @brief Load a BGR+A image as normalized float32 pixels.

    @param path Path to the source icon image.
    @return BGR+A image with values in the range [0, 1].
    """

    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim != 3 or raw.shape[2] != 4:
        raise ValueError(f"Expected RGBA icon at {path}, got {raw.shape}")
    return raw.astype(np.float32) / 255.0


def write_rgba(path: Path, rgba: np.ndarray) -> None:
    """! @brief Write a normalized BGR+A image to disk.

    @param path Destination image path.
    @param rgba BGR+A image with values in the range [0, 1].
    @return None.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.clip(rgba * 255.0, 0, 255).astype(np.uint8))


def write_mask(path: Path, mask: np.ndarray) -> None:
    """! @brief Write a normalized scalar mask to disk.

    @param path Destination image path.
    @param mask Scalar mask with values in the range [0, 1].
    @return None.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.clip(mask * 255.0, 0, 255).astype(np.uint8))


def project_relative_path(path: Path) -> str:
    """! @brief Convert a path to a project-root-relative JSON path.

    @param path Path to serialize.
    @return Path relative to the project root using forward slashes.
    """

    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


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
    return fill, border, empty, visible.astype(np.float32), high_alpha.astype(np.float32)


def estimate_fill_border_bgr_and_alpha(
    rgba: np.ndarray, fill_mask: np.ndarray, border_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """! @brief Estimate representative fill, border, and edge-alpha values.

    @param rgba Template image in BGR+A channel order with values in [0, 1].
    @param fill_mask Fractional fill mask.
    @param border_mask Fractional border mask.
    @return Tuple of fill BGR, border BGR, and representative edge alpha.
    """

    alpha = rgba[:, :, 3]
    bgr = rgba[:, :, :3]
    material = (fill_mask + border_mask) > MASK_EPS
    if not np.any(material):
        raise RuntimeError("Icon has no material pixels")

    if np.sum(border_mask) > MASK_EPS:
        border_bgr = weighted_average(bgr.reshape(-1, 3), border_mask.reshape(-1))
    else:
        border_bgr = weighted_average(bgr[material], alpha[material])
    if np.sum(fill_mask) > MASK_EPS:
        fill_bgr = weighted_average(bgr.reshape(-1, 3), fill_mask.reshape(-1))
        fill_alpha_values = alpha[fill_mask > MASK_EPS]
    else:
        fill_bgr = weighted_average(bgr[material], alpha[material])
        fill_alpha_values = alpha[material]

    edge_alpha = float(np.quantile(fill_alpha_values, 0.2)) if fill_alpha_values.size else 1.0
    edge_alpha = max(0.6, min(1.0, edge_alpha))
    return fill_bgr, border_bgr, edge_alpha


def grey_scale_approximation_rgba(fill: np.ndarray, border: np.ndarray) -> np.ndarray:
    """! @brief Create an RGBA approximation from fill and border masks.

    @param fill Fractional fill mask.
    @param border Fractional border mask.
    @return BGR+A grayscale approximation with values in the range [0, 1].
    """

    rgba = np.zeros((*fill.shape, 4), dtype=np.float32)
    rgba[:, :, :3] = fill[:, :, None] * 0.35
    rgba[:, :, 3] = np.clip(border + fill, 0.0, 1.0)
    return rgba


def trim_and_scale_icon(path: Path, scale: float) -> tuple[np.ndarray, np.ndarray, float, float]:
    """! @brief Trim transparent padding and scale a map icon.

    @param path Source icon path.
    @param scale Uniform scale factor applied after trimming.
    @return Tuple of scaled RGBA, unscaled preview RGBA, x center offset, and y center offset.
    """

    raw_f = load_rgba(path)
    alpha = raw_f[:, :, 3]
    ys, xs = np.where(alpha > 0.01)
    if xs.size == 0:
        raise RuntimeError(f"Icon has no visible alpha: {path}")

    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    trimmed = raw_f[y0:y1, x0:x1]
    preview_rgba = trimmed.copy()

    orig_cx = raw_f.shape[1] * 0.5
    orig_cy = raw_f.shape[0] * 0.5
    offset_x = orig_cx - x0
    offset_y = orig_cy - y0

    if abs(scale - 1.0) > 1e-6:
        nh = max(1, int(round(trimmed.shape[0] * scale)))
        nw = max(1, int(round(trimmed.shape[1] * scale)))
        trimmed = cv2.resize(trimmed, (nw, nh), interpolation=cv2.INTER_LINEAR)
        offset_x *= scale
        offset_y *= scale

    return trimmed, preview_rgba, offset_x, offset_y


def process_map_icons(
    source_root: Path = MAP_ICON_SOURCE_ROOT,
    output_root: Path = PROCESSED_MAP_ICON_ROOT,
    scale: float = ICON_SCALE,
) -> dict[str, Any]:
    """! @brief Process source map icons into detector-ready assets.

    @param source_root Directory containing source game map icons.
    @param output_root Directory where processed map icons and manifest are written.
    @param scale Uniform scale factor applied to processed icons.
    @return Manifest dictionary describing processed icons.
    """

    output_root.mkdir(parents=True, exist_ok=True)
    icons: list[dict[str, Any]] = []
    for label, filename in MAP_ICON_SPECS:
        stem = Path(filename).stem
        for old_output in output_root.glob(f"{stem}*.png"):
            old_output.unlink()
        source_path = source_root / filename
        rgba, preview_rgba, offset_x, offset_y = trim_and_scale_icon(source_path, scale)
        fill, border, empty, visible, high_alpha = build_template_masks(rgba)
        if not np.any(border > MASK_EPS):
            border = rgba[:, :, 3].astype(np.float32)
        if not np.any(fill > MASK_EPS):
            fill = np.maximum(0.0, rgba[:, :, 3] - border).astype(np.float32)
        visible = ((border + fill) > MASK_EPS).astype(np.float32)
        fill_bgr, border_bgr, edge_alpha = estimate_fill_border_bgr_and_alpha(rgba, fill, border)

        scaled_rgba_filename = f"{stem}-scaled-rgba.png"
        preview_filename = f"{Path(filename).stem}-preview.png"
        fill_filename = f"{stem}-fill-mask.png"
        border_filename = f"{stem}-border-mask.png"
        empty_filename = f"{stem}-empty-mask.png"
        visible_filename = f"{stem}-visible-mask.png"
        high_alpha_filename = f"{stem}-high-alpha-mask.png"
        grey_scale_approximation_filename = f"{stem}-grey-scale-approximation.png"
        write_rgba(output_root / scaled_rgba_filename, rgba)
        write_rgba(output_root / preview_filename, preview_rgba)
        write_mask(output_root / fill_filename, fill)
        write_mask(output_root / border_filename, border)
        write_mask(output_root / empty_filename, empty)
        write_mask(output_root / visible_filename, visible)
        write_mask(output_root / high_alpha_filename, high_alpha)
        write_rgba(output_root / grey_scale_approximation_filename, grey_scale_approximation_rgba(fill, border))
        icons.append(
            {
                "label": label,
                "name": stem,
                "source": project_relative_path(source_path),
                "scaled_rgba": scaled_rgba_filename,
                "grey_scale_approximation": grey_scale_approximation_filename,
                "preview_rgba": preview_filename,
                "fill_mask": fill_filename,
                "border_mask": border_filename,
                "empty_mask": empty_filename,
                "visible_mask": visible_filename,
                "high_alpha_mask": high_alpha_filename,
                "fill_bgr": fill_bgr.tolist(),
                "border_bgr": border_bgr.tolist(),
                "edge_alpha": edge_alpha,
                "offset_x": offset_x,
                "offset_y": offset_y,
            }
        )

    manifest = {
        "scale": scale,
        "source_root": project_relative_path(source_root),
        "icons": icons,
    }
    manifest_path = output_root / PROCESSED_MAP_ICON_MANIFEST.name
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    """! @brief Process configured map icons and write the manifest.

    @return None.
    """

    manifest = process_map_icons()
    print(f"Wrote: {PROCESSED_MAP_ICON_ROOT}")
    print(f"Processed icons: {len(manifest['icons'])}")


if __name__ == "__main__":
    main()
