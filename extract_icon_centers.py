from __future__ import annotations

import argparse
import os
import json
import atexit
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

import detect_overlapping_map_icons as detector
from utils.config import FILL_MATCH_DISTANCE, ROOT, SAT, TOP_BLACK_DISTANCE


DEFAULT_INPUT_PATH = ROOT / "full_input" / "test_1" / "test_1_raw.png"
MAX_BLOB_CROP_PIXELS = 120_000
MAX_CANDIDATES_PER_BLOB = 32
MAX_BLOB_BEAM_WIDTH = 8
MIN_TOP_ICON_BORDER_COVERAGE = 0.40
WORKER_BASE_BGR: np.ndarray | None = None
WORKER_ICONS: list[detector.IconTemplate] | None = None
WORKER_PADDING: int | None = None
LAST_GROWTH_ATTEMPTS: dict[tuple[int, ...], dict[str, Any]] = {}


class TerminalLogTee:
    """Write terminal output to both the original stream and the run log."""

    def __init__(self, terminal: TextIO, log_file: TextIO) -> None:
        self.terminal = terminal
        self.log_file = log_file
        self.encoding = getattr(terminal, "encoding", "utf-8")

    def write(self, data: str) -> int:
        self.terminal.write(data)
        if not self.log_file.closed:
            self.log_file.write(data)
        return len(data)

    def flush(self) -> None:
        self.terminal.flush()
        if not self.log_file.closed:
            self.log_file.flush()

    def isatty(self) -> bool:
        return self.terminal.isatty()


@dataclass(frozen=True)
class Blob:
    """One 4-connected foreground component from an icon mask."""

    blob_id: int
    x: int
    y: int
    w: int
    h: int
    area: int
    mask: np.ndarray  # Local mask within the blob bounding box.

    @property
    def x1(self) -> int:
        return self.x + self.w

    @property
    def y1(self) -> int:
        return self.y + self.h


@dataclass(frozen=True)
class Crop:
    """A padded crop around a blob."""

    x: int
    y: int
    observed: np.ndarray
    mask: np.ndarray


def default_icon_mask_path(input_path: Path) -> Path:
    """Build the default sibling icon-mask path for an input image."""

    return input_path.with_name(f"{input_path.stem}_icon_mask.png")


def default_hud_mask_path(input_path: Path) -> Path:
    """Build the default sibling HUD-mask path for an input image."""

    return input_path.with_name(f"{input_path.stem}_hud_mask.png")


INVALID_OUTPUT_LABEL_CHARS = set('<>:"/\\|?*')


def normalize_output_label(label: str | None) -> str | None:
    """Validate a user-provided filename label."""

    if label is None:
        return None
    label = label.strip()
    if not label:
        return None
    invalid = sorted({char for char in label if char in INVALID_OUTPUT_LABEL_CHARS})
    if invalid:
        raise ValueError(f"Output label contains invalid filename character(s): {''.join(invalid)}")
    return label


def label_fragment(output_label: str | None) -> str:
    """Return the filename fragment for an optional output label."""

    return f"_{output_label}" if output_label else ""


def default_output_json_path(input_path: Path, output_label: str | None = None) -> Path:
    """Build the default JSON output path."""

    return input_path.with_name(f"{input_path.stem}{label_fragment(output_label)}_icon_centers.json")


def default_diagnose_output_json_path(input_path: Path, blob_id: int, output_label: str | None = None) -> Path:
    """Build the default per-blob diagnose JSON output path."""

    return input_path.with_name(f"{input_path.stem}_blob_{blob_id}{label_fragment(output_label)}_icon_centers.json")


def default_output_image_path(input_path: Path) -> Path:
    """Build the default annotated image output path."""

    return input_path.with_name(f"{input_path.stem}_icon_detected.png")


def default_debug_stack_path(input_path: Path, blob_id: int) -> Path:
    """Build the default per-blob diagnostic stack path."""

    return input_path.with_name(f"{input_path.stem}_blob_{blob_id}_debug_stack.png")


def default_main_log_path(input_path: Path, output_label: str | None = None) -> Path:
    """Build the default full-run log path."""

    return input_path.with_name(f"{input_path.stem}{label_fragment(output_label)}_extract_icon_centers.log")


def default_diagnose_log_path(input_path: Path, blob_id: int, output_label: str | None = None) -> Path:
    """Build the default per-blob diagnose log path."""

    return input_path.with_name(f"{input_path.stem}_blob_{blob_id}{label_fragment(output_label)}_diagnose.log")


def setup_terminal_log(log_path: Path) -> None:
    """Duplicate terminal output to a log file, overwriting that file for this run."""

    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    sys.stdout = TerminalLogTee(sys.stdout, log_file)
    sys.stderr = TerminalLogTee(sys.stderr, log_file)
    atexit.register(log_file.close)
    print(f"Logging to: {log_path}", flush=True)


def load_observed_u8(path: Path) -> np.ndarray:
    """Load an input BGR image as uint8."""

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return bgr


def load_icon_mask(path: Path | None, shape: tuple[int, int]) -> tuple[np.ndarray, str | None]:
    """Load a black/white icon mask or fall back to a full-image foreground mask."""

    if path is None or not path.exists():
        return np.ones(shape, dtype=bool), None

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match input shape {shape}: {path}")
    return mask >= 128, str(path)


def load_optional_mask(path: Path | None, shape: tuple[int, int]) -> tuple[np.ndarray, str | None]:
    """Load an optional black/white mask, returning all-false when absent."""

    if path is None or not path.exists():
        return np.zeros(shape, dtype=bool), None

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match input shape {shape}: {path}")
    return mask >= 128, str(path)


def label_blobs(icon_mask: np.ndarray, blob_id: int | None = None) -> list[Blob]:
    """Label 4-connected foreground blobs from an icon mask."""

    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        icon_mask.astype(np.uint8), 4
    )

    blobs: list[Blob] = []
    for label in range(1, component_count):
        if blob_id is not None and label != blob_id:
            continue
        x, y, w, h, area = (int(value) for value in stats[label])
        mask = labels[y : y + h, x : x + w] == label
        blobs.append(Blob(label, x, y, w, h, area, mask))
    return blobs


def crop_blob(observed: np.ndarray, blob: Blob, padding: int) -> Crop:
    """Create a padded crop while keeping only the current blob in the local mask."""

    height, width = observed.shape[:2]
    x0 = max(0, blob.x - padding)
    y0 = max(0, blob.y - padding)
    x1 = min(width, blob.x1 + padding)
    y1 = min(height, blob.y1 + padding)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    mask_y0 = blob.y - y0
    mask_x0 = blob.x - x0
    mask[mask_y0 : mask_y0 + blob.h, mask_x0 : mask_x0 + blob.w] = blob.mask
    return Crop(
        x=x0,
        y=y0,
        observed=observed[y0:y1, x0:x1],
        mask=mask,
    )


def max_template_padding(icons: list[detector.IconTemplate]) -> int:
    """Return enough crop padding for clipped template placement around a blob."""

    max_side = 0
    for icon in icons:
        h, w = icon.visible_mask.shape
        max_side = max(max_side, h, w)
    return max_side + 8


def build_masked_observation_maps(
    observed: np.ndarray,
    blob_mask: np.ndarray,
    icons: list[detector.IconTemplate],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build detector evidence maps from an explicit foreground blob mask."""

    in_blob = blob_mask.astype(bool)
    gray_u8 = cv2.cvtColor((observed * 255.0).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    dist_black = np.linalg.norm(observed, axis=2) * 255.0
    t = detector.top_border_evidence_from_black_distance(dist_black, in_blob)
    u = detector.fill_over_border_evidence(observed, icons, in_blob, t, dist_black)
    d = np.zeros_like(gray_u8, dtype=np.float32)

    blob_u8 = in_blob.astype(np.uint8)
    component_count, labels, stats, _centroids = cv2.connectedComponentsWithStats(blob_u8, 4)
    for label in range(1, component_count):
        if int(stats[label, cv2.CC_STAT_AREA]) < 1:
            continue
        comp = labels == label
        comp_gray = gray_u8[comp].astype(np.int16)
        if comp_gray.size == 0:
            continue
        min_g = int(comp_gray.min())
        d_raw = np.clip((comp_gray - min_g) / detector.FILL_STEP_DELTA, 0.0, float(SAT))
        d[comp] = np.maximum(d[comp], d_raw.astype(np.float32))

    e = (1.0 - in_blob.astype(np.float32)).astype(np.float32)
    fvis = np.clip(1.0 - t, 0.0, 1.0) * in_blob.astype(np.float32)
    return t, u, d, e, fvis


def build_center_search_mask(blob_mask: np.ndarray) -> np.ndarray:
    """Allow candidate centers only in or very near the current blob."""

    radius = max(4, detector.NMS_RADIUS)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(blob_mask.astype(np.uint8) * 255, kernel, iterations=1) > 0


def generate_candidates_in_mask(
    icons: list[detector.IconTemplate],
    observed: np.ndarray,
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
    center_mask: np.ndarray,
) -> list[detector.Candidate]:
    """Generate candidates whose centers are inside a current-blob search mask."""

    height, width = observed.shape[:2]
    all_candidates: list[detector.Candidate] = []
    for icon_idx, icon in enumerate(icons):
        icon_candidates: list[detector.Candidate] = []
        for cy in range(0, height, detector.GRID_STRIDE):
            for cx in range(0, width, detector.GRID_STRIDE):
                if not center_mask[cy, cx]:
                    continue
                candidate = detector.placement_for_center(icon, cx, cy, width, height)
                if candidate is None:
                    continue
                candidate.icon_idx = icon_idx
                candidate.static_score = detector.score_static(candidate, t, u, d, e)
                if candidate.static_score > 0:
                    icon_candidates.append(candidate)
        icon_candidates.sort(key=lambda item: item.static_score, reverse=True)
        icon_candidates = detector.nms_candidates(icon_candidates[: detector.STATIC_TOP_N * 2], detector.NMS_RADIUS)
        all_candidates.extend(icon_candidates[: detector.STATIC_TOP_N])
    all_candidates.sort(key=lambda item: item.static_score, reverse=True)
    return all_candidates


def top_border_coverage(candidate: detector.Candidate, t: np.ndarray) -> float:
    """Return how much of a candidate border is supported by top-border evidence."""

    border_total = float(np.sum(candidate.border_mask))
    if border_total <= detector.MASK_EPS:
        return 0.0

    sl = np.s_[candidate.y0 : candidate.y1, candidate.x0 : candidate.x1]
    supported = float(np.sum(t[sl] * candidate.border_mask))
    return supported / border_total


def hypothesis_has_supported_top(hypothesis: detector.Hypothesis, t: np.ndarray) -> bool:
    """Require the current top layer to have a mostly visible border."""

    if not hypothesis.picks:
        return True
    top_candidate = detector.CANDIDATES[hypothesis.picks[0]]
    return top_border_coverage(top_candidate, t) >= MIN_TOP_ICON_BORDER_COVERAGE


def hypothesis_has_exact_family_duplicate(hypothesis: detector.Hypothesis) -> bool:
    """Reject same-shape template alternatives at the exact same center."""

    picks = hypothesis.picks
    for left_index, left_pick in enumerate(picks):
        left = detector.CANDIDATES[left_pick]
        for right_pick in picks[left_index + 1 :]:
            right = detector.CANDIDATES[right_pick]
            if not detector.same_template_family(left, right):
                continue
            if left.cx == right.cx and left.cy == right.cy:
                return True
    return False


def evaluate_candidate_insertion_attempt(
    hypothesis: detector.Hypothesis,
    candidate_idx: int,
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> dict[str, Any] | None:
    """Evaluate the best insertion position for one next candidate."""

    best_gain = float("-inf")
    best_hypothesis: detector.Hypothesis | None = None
    best_insertion_index = -1
    best_breakdown: detector.ScoreBreakdown | None = None
    candidate = detector.CANDIDATES[candidate_idx]

    for insertion_index in range(len(hypothesis.picks) + 1):
        picks = hypothesis.picks.copy()
        picks.insert(insertion_index, candidate_idx)
        inserted_hypothesis = detector.replay_hypothesis(picks, shape, t, u, d, e)
        gain = inserted_hypothesis.score - hypothesis.score
        if gain > best_gain:
            prefix_hypothesis = detector.replay_hypothesis(
                hypothesis.picks[:insertion_index],
                shape,
                t,
                u,
                d,
                e,
            )
            best_gain = gain
            best_hypothesis = inserted_hypothesis
            best_insertion_index = insertion_index
            best_breakdown = detector.score_breakdown(candidate, prefix_hypothesis, t, u, d, e)

    if best_hypothesis is None or best_breakdown is None:
        return None

    top_ok = hypothesis_has_supported_top(best_hypothesis, t)
    duplicate = hypothesis_has_exact_family_duplicate(best_hypothesis)
    if duplicate:
        reason = "exact_same_family_duplicate"
    elif not top_ok:
        reason = "top_border_gate"
    elif best_gain <= 0:
        reason = "non_positive_gain"
    else:
        reason = "would_extend_hypothesis"

    return {
        "candidate_idx": candidate_idx,
        "candidate": candidate,
        "insertion_index": best_insertion_index,
        "net_gain": best_gain,
        "reason": reason,
        "top_ok": top_ok,
        "duplicate": duplicate,
        "breakdown": best_breakdown,
        "valid_for_growth": top_ok and not duplicate and best_gain > 0,
        "hypothesis": best_hypothesis,
    }


def prefer_growth_attempt(current: dict[str, Any] | None, challenger: dict[str, Any]) -> dict[str, Any]:
    """Pick the attempt the growth search would prefer to try next."""

    if current is None:
        return challenger
    challenger_legal = bool(challenger["top_ok"]) and not bool(challenger["duplicate"])
    current_legal = bool(current["top_ok"]) and not bool(current["duplicate"])
    if challenger_legal != current_legal:
        return challenger if challenger_legal else current
    if float(challenger["net_gain"]) > float(current["net_gain"]):
        return challenger
    return current


def beam_search_with_top_border_gate(
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> list[detector.Hypothesis]:
    """Run beam search while rejecting hypotheses with weak top-icon border support."""

    global LAST_GROWTH_ATTEMPTS
    LAST_GROWTH_ATTEMPTS = {}
    height, width = shape
    start = detector.Hypothesis(
        picks=[],
        insertion_history=[],
        score=0.0,
        fill_count=np.zeros((height, width), dtype=np.float32),
        top_pred=np.zeros((height, width), dtype=np.float32),
        u1_pred=np.zeros((height, width), dtype=np.float32),
    )
    beam = [start]
    best = [start]

    for _step in range(detector.MAX_ICONS):
        expanded: list[detector.Hypothesis] = []
        best_gain = 0.0
        for hypothesis in beam:
            best_attempt_for_hypothesis: dict[str, Any] | None = None
            for candidate_idx, _candidate in enumerate(candidates[: detector.STATIC_TOP_N]):
                if candidate_idx in hypothesis.picks:
                    continue
                attempt = evaluate_candidate_insertion_attempt(hypothesis, candidate_idx, shape, t, u, d, e)
                if attempt is None:
                    continue
                best_attempt_for_hypothesis = prefer_growth_attempt(best_attempt_for_hypothesis, attempt)
                gain = float(attempt["net_gain"])
                next_hypothesis = attempt["hypothesis"]
                if not attempt["top_ok"]:
                    continue
                if attempt["duplicate"]:
                    continue
                if gain <= 0:
                    continue
                next_hypothesis.insertion_history = hypothesis.insertion_history.copy()
                next_hypothesis.insertion_history.append((candidate_idx, int(attempt["insertion_index"])))
                expanded.append(next_hypothesis)
                if gain > best_gain:
                    best_gain = gain
            if best_attempt_for_hypothesis is not None:
                LAST_GROWTH_ATTEMPTS[tuple(hypothesis.picks)] = best_attempt_for_hypothesis

        if not expanded:
            break

        expanded.sort(key=lambda item: item.score, reverse=True)
        pruned: list[detector.Hypothesis] = []
        signatures: set[tuple[int, ...]] = set()
        for next_hypothesis in expanded:
            signature = tuple(sorted(next_hypothesis.picks))
            if signature in signatures:
                continue
            signatures.add(signature)
            pruned.append(next_hypothesis)
            if len(pruned) >= detector.BEAM_WIDTH:
                break
        beam = pruned
        best.extend(beam)

    best.sort(key=lambda item: item.score, reverse=True)
    return best[: detector.BEAM_WIDTH]


def run_blob_beam_search(
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> list[detector.Hypothesis]:
    """Run the capped blob beam search with the top-border coverage gate."""

    old_beam_width = detector.BEAM_WIDTH
    detector.BEAM_WIDTH = min(detector.BEAM_WIDTH, MAX_BLOB_BEAM_WIDTH)
    try:
        return beam_search_with_top_border_gate(candidates, shape, t, u, d, e)
    finally:
        detector.BEAM_WIDTH = old_beam_width


def observed_for_verification(observed: np.ndarray, blob_mask: np.ndarray) -> np.ndarray:
    """Neutralize non-blob pixels before RGB verification."""

    if np.all(blob_mask):
        return observed

    verify = observed.copy()
    outside = ~blob_mask
    if np.any(outside):
        bg = np.median(observed[outside], axis=0).astype(np.float32)
    else:
        bg = detector.background_median_bgr(observed)
    verify[outside] = bg
    return verify


def icon_kind(icon_name: str) -> str:
    """Convert a processed template name into the output class name."""

    if icon_name.startswith(("C-dot", "W-dot")):
        return "infantry"
    if icon_name.startswith(("C-triang", "W-triang")):
        return "vehicle"
    return "unknown"


def team_corrected_template_name(icon_name: str, team: str) -> str:
    """Return the same template family with the sampled team prefix."""

    prefix_by_team = {
        "colonial": "C",
        "warden": "W",
    }
    prefix = prefix_by_team.get(team)
    if prefix is None or len(icon_name) < 2 or icon_name[1] != "-":
        return icon_name
    return f"{prefix}{icon_name[1:]}"


def classify_team_from_bgr(bgr: np.ndarray) -> tuple[str, tuple[int, int, int]]:
    """Classify team color from sampled BGR pixels."""

    if bgr.size == 0:
        return "unknown", (0, 0, 255)

    sample_u8 = np.clip(bgr.reshape(-1, 1, 3), 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(sample_u8, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    valid = (hsv[:, 1] >= 22) & (hsv[:, 2] >= 35)
    if np.any(valid):
        bgr = bgr[valid]

    mean_bgr = np.mean(bgr, axis=0)
    b, g, r = (float(value) for value in mean_bgr)
    tint = tuple(int(value) for value in np.clip(mean_bgr, 0, 255))

    if b > g + 10 and b > r + 18:
        return "warden", tint
    if g >= b - 6 and g >= r - 2:
        return "colonial", tint
    return "unknown", tint


def detect_team_for_candidate(
    observed_u8: np.ndarray,
    blob_mask: np.ndarray,
    candidate: detector.Candidate,
) -> tuple[str, tuple[int, int, int]]:
    """Infer team from pixels under a candidate's fill/visible masks."""

    sl = np.s_[candidate.y0 : candidate.y1, candidate.x0 : candidate.x1]
    roi = observed_u8[sl]
    blob_roi = blob_mask[sl]
    fill_pixels = (candidate.fill_mask > 0.08) & blob_roi
    if np.count_nonzero(fill_pixels) < 8:
        fill_pixels = (candidate.visible_mask > 0) & blob_roi
    if np.count_nonzero(fill_pixels) == 0:
        return "unknown", (0, 0, 255)
    return classify_team_from_bgr(roi[fill_pixels].astype(np.float32))


def detect_blob(blob: Blob, crop: Crop, icons: list[detector.IconTemplate]) -> dict[str, Any]:
    """Run the overlapping-icon detector on one isolated blob crop."""

    crop_pixels = int(crop.observed.shape[0] * crop.observed.shape[1])
    if crop_pixels > MAX_BLOB_CROP_PIXELS:
        return {
            "blob_id": blob.blob_id,
            "bbox": {"x": blob.x, "y": blob.y, "w": blob.w, "h": blob.h},
            "area": blob.area,
            "crop": {"x": crop.x, "y": crop.y, "w": int(crop.observed.shape[1]), "h": int(crop.observed.shape[0])},
            "candidate_count": 0,
            "searched_candidate_count": 0,
            "score": 0.0,
            "status": "skipped_large_crop",
            "detections": [],
        }

    observed = crop.observed.astype(np.float32) / 255.0
    t, u, d, e, _fvis = build_masked_observation_maps(observed, crop.mask, icons)

    center_search_mask = build_center_search_mask(crop.mask)
    candidates = generate_candidates_in_mask(icons, observed, t, u, d, e, center_search_mask)
    searched_candidates = candidates[:MAX_CANDIDATES_PER_BLOB]
    detector.CANDIDATES = searched_candidates
    result: dict[str, Any] = {
        "blob_id": blob.blob_id,
        "bbox": {"x": blob.x, "y": blob.y, "w": blob.w, "h": blob.h},
        "area": blob.area,
        "crop": {"x": crop.x, "y": crop.y, "w": int(crop.observed.shape[1]), "h": int(crop.observed.shape[0])},
        "candidate_count": len(candidates),
        "searched_candidate_count": len(searched_candidates),
        "score": 0.0,
        "detections": [],
    }
    if not searched_candidates:
        result["status"] = "no_candidates"
        return result

    hypotheses = run_blob_beam_search(searched_candidates, observed.shape[:2], t, u, d, e)
    if not hypotheses or not hypotheses[0].picks:
        result["status"] = "no_detections"
        return result

    best_hypothesis = hypotheses[0]

    result["score"] = float(best_hypothesis.score)
    result["status"] = "detected" if best_hypothesis.picks else "no_detections"
    for order, candidate_idx in enumerate(best_hypothesis.picks, start=1):
        candidate = searched_candidates[candidate_idx]
        icon_name = icons[candidate.icon_idx].name
        team, team_bgr = detect_team_for_candidate(crop.observed, crop.mask, candidate)
        result["detections"].append(
            {
                "order": order,
                "kind": icon_kind(icon_name),
                "template": icon_name,
                "team": team,
                "team_bgr": list(team_bgr),
                "x": int(candidate.cx + crop.x),
                "y": int(candidate.cy + crop.y),
                "local_x": int(candidate.cx),
                "local_y": int(candidate.cy),
                "static_score": float(candidate.static_score),
            }
        )
    return result


def score_formula_template(
    label: str,
    reward_terms: tuple[tuple[str, str], ...],
    penalty_terms: tuple[tuple[str, str], ...],
) -> str:
    """Return a symbolic formula string from ordered scoring term specs."""

    reward_parts = [f"({weight_name} * {value_name})" for weight_name, value_name in reward_terms]
    penalty_parts = [
        weight_name if value_name == "icon_cost" else f"({weight_name} * {value_name})"
        for weight_name, value_name in penalty_terms
    ]
    return f"{label} = {' + '.join(reward_parts)} - {' - '.join(penalty_parts)}"


def plugged_score_formula(
    reward_terms: tuple[tuple[str, str], ...],
    reward_weights: dict[str, float],
    penalty_terms: tuple[tuple[str, str], ...],
    penalty_weights: dict[str, float],
    values: dict[str, float],
) -> str:
    """Return a formula string with weights and measured values plugged in."""

    reward_parts = [
        f"({reward_weights[weight_name]:.3f} * {values[value_name]:.3f})"
        for weight_name, value_name in reward_terms
    ]
    penalty_parts = [
        f"{penalty_weights[weight_name]:.3f}"
        if value_name == "icon_cost"
        else f"({penalty_weights[weight_name]:.3f} * {values[value_name]:.3f})"
        for weight_name, value_name in penalty_terms
    ]
    return f"{' + '.join(reward_parts)} - {' - '.join(penalty_parts)}"


def static_score_formula(candidate: detector.Candidate, t: np.ndarray, u: np.ndarray, d: np.ndarray, e: np.ndarray) -> str:
    """Return the expanded static score formula for a search candidate."""

    sl = np.s_[candidate.y0 : candidate.y1, candidate.x0 : candidate.x1]
    t_roi, u_roi, d_roi, e_roi = t[sl], u[sl], d[sl], e[sl]
    border_w = candidate.border_mask
    fill_w = candidate.fill_mask
    gain_top = float(np.sum(t_roi * border_w))
    gain_u1 = float(np.sum(u_roi * border_w))
    gain_fill = float(np.sum(np.minimum(d_roi, SAT) / float(SAT) * fill_w))
    pen_border_empty = float(np.sum(e_roi * border_w))
    pen_fill_empty = float(np.sum(e_roi * fill_w))
    pen_border_over_u = float(np.sum(u_roi * border_w))
    values = {
        "gain_top": gain_top,
        "gain_u1": gain_u1,
        "gain_fill": gain_fill,
        "pen_border_empty": pen_border_empty,
        "pen_fill_empty": pen_fill_empty,
        "pen_border_over_u": pen_border_over_u,
    }
    return plugged_score_formula(
        detector.STATIC_REWARD_TERMS,
        detector.STATIC_REWARD_WEIGHTS,
        detector.STATIC_PENALTY_TERMS,
        detector.STATIC_PENALTY_WEIGHTS,
        values,
    )


def marginal_score_formula(breakdown: detector.ScoreBreakdown) -> str:
    """Return the expanded marginal score formula for one hypothesis pick."""

    values = {
        "gain_top": breakdown.gain_top,
        "gain_u1": breakdown.gain_u1,
        "gain_cover": breakdown.gain_cover,
        "gain_fill": breakdown.gain_fill,
        "pen_border_empty": breakdown.pen_border_empty,
        "pen_fill_empty": breakdown.pen_fill_empty,
        "pen_over": breakdown.pen_over,
        "pen_border_over_u": breakdown.pen_border_over_u,
        "pen_border_not_top": breakdown.pen_border_not_top,
        "dup_pen": breakdown.dup_pen,
        "icon_cost": 1.0,
    }
    return plugged_score_formula(
        detector.MARGINAL_REWARD_TERMS,
        detector.MARGINAL_REWARD_WEIGHTS,
        detector.MARGINAL_PENALTY_TERMS,
        detector.MARGINAL_PENALTY_WEIGHTS,
        values,
    )


def best_final_next_candidate_attempt(
    hypothesis: detector.Hypothesis,
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> dict[str, Any] | None:
    """Find the final best next candidate insertion after a completed hypothesis."""

    attempts: list[dict[str, Any]] = []
    picked = set(hypothesis.picks)
    for candidate_idx, candidate in enumerate(candidates):
        if candidate_idx in picked:
            continue
        for insertion_index in range(len(hypothesis.picks) + 1):
            picks = hypothesis.picks.copy()
            picks.insert(insertion_index, candidate_idx)
            inserted_hypothesis = detector.replay_hypothesis(picks, shape, t, u, d, e)
            net_gain = inserted_hypothesis.score - hypothesis.score
            top_ok = hypothesis_has_supported_top(inserted_hypothesis, t)
            duplicate = hypothesis_has_exact_family_duplicate(inserted_hypothesis)
            if duplicate:
                reason = "exact_same_family_duplicate"
            elif not top_ok:
                reason = "top_border_gate"
            elif net_gain <= 0:
                reason = "non_positive_gain"
            else:
                reason = "would_extend_hypothesis"

            prefix_hypothesis = detector.replay_hypothesis(
                hypothesis.picks[:insertion_index],
                shape,
                t,
                u,
                d,
                e,
            )
            breakdown = detector.score_breakdown(candidate, prefix_hypothesis, t, u, d, e)
            attempts.append(
                {
                    "candidate_idx": candidate_idx,
                    "candidate": candidate,
                    "insertion_index": insertion_index,
                    "net_gain": net_gain,
                    "reason": reason,
                    "top_ok": top_ok,
                    "duplicate": duplicate,
                    "breakdown": breakdown,
                    "valid_for_growth": top_ok and not duplicate and net_gain > 0,
                }
            )

    if not attempts:
        return None
    # Match the growth search: invalid gate/duplicate attempts cannot be the
    # next choice, so prefer the strongest insertion that would be legal.
    pool = [attempt for attempt in attempts if not attempt["duplicate"] and attempt["top_ok"]]
    if not pool:
        pool = attempts
    return max(pool, key=lambda attempt: float(attempt["net_gain"]))


def print_final_next_candidate_attempt(
    attempt: dict[str, Any],
    crop: Crop,
    icons: list[detector.IconTemplate],
    t: np.ndarray,
    verbose: bool,
) -> None:
    """Print diagnostic score data for the final next candidate insertion."""

    candidate = attempt["candidate"]
    candidate_idx = int(attempt["candidate_idx"])
    breakdown = attempt["breakdown"]
    icon_name = icons[candidate.icon_idx].name
    team, team_bgr = detect_team_for_candidate(crop.observed, crop.mask, candidate)
    corrected_template = team_corrected_template_name(icon_name, team)
    print(
        f"final_next_candidate: candidate {candidate_idx} {icon_name} "
        f"corrected_template={corrected_template} kind={icon_kind(icon_name)} "
        f"team={team} team_bgr={list(team_bgr)} "
        f"global=({candidate.cx + crop.x},{candidate.cy + crop.y}) "
        f"inserted_at={attempt['insertion_index']} reason={attempt['reason']} "
        f"net_gain={attempt['net_gain']:.3f} marginal={breakdown.total:.3f} "
        f"top_border_coverage={top_border_coverage(candidate, t):.3f}",
        flush=True,
    )
    print(
        f"final_next_candidate score_data: top={breakdown.gain_top:.3f} u1={breakdown.gain_u1:.3f} "
        f"cover={breakdown.gain_cover:.3f} fill={breakdown.gain_fill:.3f} "
        f"pen_border_out={breakdown.pen_border_empty:.3f} pen_fill_out={breakdown.pen_fill_empty:.3f} "
        f"pen_over={breakdown.pen_over:.3f} pen_border_over_u={breakdown.pen_border_over_u:.3f} "
        f"pen_border_not_top={breakdown.pen_border_not_top:.3f} dup={breakdown.dup_pen:.3f}",
        flush=True,
    )
    if verbose:
        print(
            f"final_next_candidate candidate {candidate_idx} marginal {breakdown.total:.3f} = {marginal_score_formula(breakdown)}",
            flush=True,
        )


def print_candidate_phase_line(
    candidate_idx: int,
    candidate: detector.Candidate,
    crop: Crop,
    icons: list[detector.IconTemplate],
    t: np.ndarray,
    max_verbose: bool,
    is_final_next_candidate: bool,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> None:
    """Print one static candidate row, optionally marking the final rejected next candidate."""

    icon_name = icons[candidate.icon_idx].name
    suffix = ""
    if is_final_next_candidate:
        team, team_bgr = detect_team_for_candidate(crop.observed, crop.mask, candidate)
        corrected_template = team_corrected_template_name(icon_name, team)
        suffix = (
            f" candidate_phase=final_next_candidate corrected_template={corrected_template} "
            f"team={team} team_bgr={list(team_bgr)}"
        )
    print(
        f"candidate {candidate_idx}: {icon_name} global=({candidate.cx + crop.x},{candidate.cy + crop.y}) "
        f"local=({candidate.cx},{candidate.cy}) static={candidate.static_score:.3f} "
        f"top_border_coverage={top_border_coverage(candidate, t):.3f}{suffix}",
        flush=True,
    )
    if max_verbose:
        print(
            f"candidate {candidate_idx} static {candidate.static_score:.3f} = {static_score_formula(candidate, t, u, d, e)}",
            flush=True,
        )


def diagnose_blob(
    blob: Blob,
    crop: Crop,
    icons: list[detector.IconTemplate],
    verbose: bool = False,
    max_verbose: bool = False,
    show_failed_candidate: bool = False,
) -> dict[str, Any]:
    """Print detailed score diagnostics for one blob."""

    result = detect_blob(blob, crop, icons)
    print(json.dumps(result, indent=2), flush=True)

    observed = crop.observed.astype(np.float32) / 255.0
    t, u, d, e, _fvis = build_masked_observation_maps(observed, crop.mask, icons)
    center_search_mask = build_center_search_mask(crop.mask)
    candidates = generate_candidates_in_mask(icons, observed, t, u, d, e, center_search_mask)
    searched_candidates = candidates[:MAX_CANDIDATES_PER_BLOB]
    detector.CANDIDATES = searched_candidates
    print(f"candidate_count={len(candidates)} searched_candidate_count={len(searched_candidates)}", flush=True)
    if max_verbose:
        print(
            score_formula_template(
                "Static score",
                detector.STATIC_REWARD_TERMS,
                detector.STATIC_PENALTY_TERMS,
            ),
            flush=True,
        )
    if verbose:
        print(
            score_formula_template(
                "Final score",
                detector.MARGINAL_REWARD_TERMS,
                detector.MARGINAL_PENALTY_TERMS,
            ),
            flush=True,
        )

    if not searched_candidates:
        return result

    hypotheses = run_blob_beam_search(searched_candidates, observed.shape[:2], t, u, d, e)
    best_hypothesis = hypotheses[0] if hypotheses else None
    final_next_attempt = (
        LAST_GROWTH_ATTEMPTS.get(tuple(best_hypothesis.picks))
        if show_failed_candidate and best_hypothesis is not None
        else None
    )
    final_next_candidate_idx = int(final_next_attempt["candidate_idx"]) if final_next_attempt is not None else None
    listed_candidate_indices = list(range(min(12, len(searched_candidates))))
    for i in listed_candidate_indices:
        print_candidate_phase_line(
            i,
            searched_candidates[i],
            crop,
            icons,
            t,
            max_verbose,
            i == final_next_candidate_idx,
            u,
            d,
            e,
        )
    if final_next_candidate_idx is not None and final_next_candidate_idx not in listed_candidate_indices:
        print_candidate_phase_line(
            final_next_candidate_idx,
            searched_candidates[final_next_candidate_idx],
            crop,
            icons,
            t,
            max_verbose,
            True,
            u,
            d,
            e,
        )

    if not hypotheses:
        return result

    print(f"best_score={best_hypothesis.score:.3f} picks={best_hypothesis.picks}", flush=True)
    if best_hypothesis.insertion_history:
        print("insertion_history:", flush=True)
        for discovery_order, (candidate_idx, insertion_index) in enumerate(best_hypothesis.insertion_history, start=1):
            candidate = searched_candidates[candidate_idx]
            print(
                f"  discovery {discovery_order}: candidate {candidate_idx} "
                f"{icons[candidate.icon_idx].name} global=({candidate.cx + crop.x},{candidate.cy + crop.y}) "
                f"inserted_at={insertion_index}",
                flush=True,
            )

    hyp = detector.Hypothesis(
        picks=[],
        insertion_history=[],
        score=0.0,
        fill_count=np.zeros(observed.shape[:2], dtype=np.float32),
        top_pred=np.zeros(observed.shape[:2], dtype=np.float32),
        u1_pred=np.zeros(observed.shape[:2], dtype=np.float32),
    )
    for step, candidate_idx in enumerate(best_hypothesis.picks, start=1):
        candidate = searched_candidates[candidate_idx]
        breakdown = detector.score_breakdown(candidate, hyp, t, u, d, e)
        print(
            f"pick {step}: {icons[candidate.icon_idx].name} global=({candidate.cx + crop.x},{candidate.cy + crop.y}) "
            f"total={breakdown.total:.3f} "
            f"top_border_coverage={top_border_coverage(candidate, t):.3f} "
            f"top={breakdown.gain_top:.3f} u1={breakdown.gain_u1:.3f} cover={breakdown.gain_cover:.3f} fill={breakdown.gain_fill:.3f} "
            f"pen_border_out={breakdown.pen_border_empty:.3f} pen_fill_out={breakdown.pen_fill_empty:.3f} "
            f"pen_over={breakdown.pen_over:.3f} pen_border_over_u={breakdown.pen_border_over_u:.3f} "
            f"pen_border_not_top={breakdown.pen_border_not_top:.3f} dup={breakdown.dup_pen:.3f}",
            flush=True,
        )
        if verbose:
            print(
                f"pick {step} candidate {candidate_idx} marginal {breakdown.total:.3f} = {marginal_score_formula(breakdown)}",
                flush=True,
            )
        hyp = detector.apply_candidate(candidate, hyp, t, u)
        hyp.picks.append(candidate_idx)
        hyp.score += breakdown.total

    if show_failed_candidate:
        if final_next_attempt is None:
            print("final_next_candidate: none", flush=True)
        else:
            print_final_next_candidate_attempt(final_next_attempt, crop, icons, t, verbose)

    print(
        f"evidence pixels: blob={int(np.count_nonzero(crop.mask))} "
        f"T={float(np.sum(t)):.3f} U={float(np.sum(u)):.3f} Dsum={float(np.sum(d)):.3f} E={float(np.sum(e)):.3f}",
        flush=True,
    )
    return result


def write_blob_debug_stack(
    path: Path,
    blob: Blob,
    crop: Crop,
    icons: list[detector.IconTemplate],
) -> None:
    """Write a detect_overlapping_map_icons-style debug stack for one blob."""

    observed = crop.observed.astype(np.float32) / 255.0
    t, u, d, e, _fvis = build_masked_observation_maps(observed, crop.mask, icons)
    center_search_mask = build_center_search_mask(crop.mask)
    candidates = generate_candidates_in_mask(icons, observed, t, u, d, e, center_search_mask)
    searched_candidates = candidates[:MAX_CANDIDATES_PER_BLOB]
    detector.CANDIDATES = searched_candidates

    panels = [
        detector.as_panel(observed, f"Blob {blob.blob_id} Original Crop"),
        detector.mask_panel((crop.mask.astype(np.uint8) * 255), f"Blob {blob.blob_id} Foreground Mask"),
        detector.mask_panel(t, f"T: Top Border color distance <= {TOP_BLACK_DISTANCE:.0f}"),
        detector.mask_panel(u, f"U: Fill-over-border color distance <= {FILL_MATCH_DISTANCE:.0f}"),
        detector.mask_panel(np.clip(d / SAT, 0.0, 1.0), "D: Capped Fill Evidence"),
    ]

    if searched_candidates:
        hypotheses = run_blob_beam_search(searched_candidates, observed.shape[:2], t, u, d, e)

        if hypotheses:
            best_hypothesis = hypotheses[0]
            comparison_observed = observed_for_verification(observed, crop.mask)
            bg = detector.background_median_bgr(observed)
            best_render, _border_weight = detector.composite_icons(
                observed.shape[:2],
                icons,
                best_hypothesis.picks,
                best_hypothesis.picks,
                bg,
            )
            err_map = np.linalg.norm(best_render - observed, axis=2)
            incremental_rows = detector.debug_prediction_rows(
                best_hypothesis.picks,
                icons,
                observed.shape[:2],
                t,
                u,
                d,
                e,
                detector.DEFAULT_CANDIDATE_COLUMNS,
                show_first_runner_ups=False,
                show_failing_candidate_row=True,
            )
            if incremental_rows is not None:
                panels.append(incremental_rows)

            panels.extend(
                [
                    detector.mask_panel(best_hypothesis.top_pred.astype(np.float32), "Predicted Top Border"),
                    detector.mask_panel(best_hypothesis.u1_pred.astype(np.float32), "Predicted Under-1-Fill Border"),
                    detector.side_by_side_panels(
                        detector.as_panel(best_render, "Best RGB Recomposition"),
                        detector.as_panel(comparison_observed, "Blob Original (Comparison)"),
                    ),
                    detector.mask_panel(
                        np.clip(err_map / np.maximum(1e-6, np.percentile(err_map, 95)), 0.0, 1.0),
                        "RGB Error Heat",
                    ),
                    detector.as_panel(detector.annotate_detections(observed, best_hypothesis.picks, icons), "Detected Centers"),
                ]
            )

    stack_width = max(panel.shape[1] for panel in panels)
    stack = np.vstack([detector.pad_panel_width(panel, stack_width) for panel in panels])
    left_col = detector.left_icon_column(icons, stack.shape[0])
    stack = np.hstack([left_col, stack])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), stack)
    print(f"Wrote debug stack: {path}", flush=True)


def init_worker(base_bgr: np.ndarray, icons: list[detector.IconTemplate], padding: int) -> None:
    """Initialize per-process immutable detection context."""

    global WORKER_BASE_BGR, WORKER_ICONS, WORKER_PADDING
    WORKER_BASE_BGR = base_bgr
    WORKER_ICONS = icons
    WORKER_PADDING = padding


def process_blob_worker(blob: Blob) -> dict[str, Any]:
    """Process one blob in a worker process."""

    if WORKER_BASE_BGR is None or WORKER_ICONS is None or WORKER_PADDING is None:
        raise RuntimeError("Worker context was not initialized")
    crop = crop_blob(WORKER_BASE_BGR, blob, WORKER_PADDING)
    return detect_blob(blob, crop, WORKER_ICONS)


def overlay_mask(base: np.ndarray, mask: np.ndarray, color: tuple[int, int, int], alpha: float) -> np.ndarray:
    """Alpha-overlay one mask onto a BGR image."""

    out = base.copy()
    if not np.any(mask):
        return out
    color_array = np.array(color, dtype=np.float32)
    out_f = out.astype(np.float32)
    out_f[mask] = out_f[mask] * (1.0 - alpha) + color_array * alpha
    return np.clip(out_f, 0, 255).astype(np.uint8)


def draw_template_border(
    out: np.ndarray,
    icons_by_name: dict[str, detector.IconTemplate],
    detection: dict[str, Any],
    alpha: float = 1.0,
) -> None:
    """Draw a detected icon's template border mask tinted to its team color."""

    icon = icons_by_name.get(detection["template"])
    if icon is None:
        return

    cx = int(detection["x"])
    cy = int(detection["y"])
    src_x0 = int(round(cx - icon.offset_x))
    src_y0 = int(round(cy - icon.offset_y))
    src_x1 = src_x0 + icon.border_mask.shape[1]
    src_y1 = src_y0 + icon.border_mask.shape[0]

    image_h, image_w = out.shape[:2]
    x0 = max(0, src_x0)
    y0 = max(0, src_y0)
    x1 = min(image_w, src_x1)
    y1 = min(image_h, src_y1)
    if x0 >= x1 or y0 >= y1:
        return

    sx0 = x0 - src_x0
    sy0 = y0 - src_y0
    sx1 = sx0 + (x1 - x0)
    sy1 = sy0 + (y1 - y0)
    border_alpha = np.clip(icon.border_mask[sy0:sy1, sx0:sx1].astype(np.float32) * alpha, 0.0, 1.0)
    if not np.any(border_alpha > 0):
        return

    color_by_team = {
        "colonial": (0, 255, 0),
        "warden": (255, 0, 0),
    }
    color = np.array(color_by_team.get(detection.get("team"), (0, 0, 255)), dtype=np.float32)
    roi = out[y0:y1, x0:x1].astype(np.float32)
    roi[:, :, :] = roi * (1.0 - border_alpha[:, :, None]) + color.reshape(1, 1, 3) * border_alpha[:, :, None]
    out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def blob_label(blob: dict[str, Any]) -> str:
    """Build a compact blob label with detected Colonial/Warden counts."""

    if not blob["detections"]:
        return f"B{blob['blob_id']}"

    green_triangles = 0
    green_dots = 0
    blue_triangles = 0
    blue_dots = 0
    for detection in blob["detections"]:
        team = detection.get("team")
        kind = detection.get("kind")
        if team == "colonial" and kind == "vehicle":
            green_triangles += 1
        elif team == "colonial" and kind == "infantry":
            green_dots += 1
        elif team == "warden" and kind == "vehicle":
            blue_triangles += 1
        elif team == "warden" and kind == "infantry":
            blue_dots += 1

    parts = [f"B{blob['blob_id']}"]
    if green_triangles:
        parts.append(f"CV{green_triangles}")
    if green_dots:
        parts.append(f"C{green_dots}")
    if blue_triangles:
        parts.append(f"WV{blue_triangles}")
    if blue_dots:
        parts.append(f"W{blue_dots}")
    return " ".join(parts)


def blob_label_color(blob: dict[str, Any]) -> tuple[int, int, int]:
    """Use team color for labels when every detection belongs to one team."""

    teams = {detection.get("team") for detection in blob["detections"] if detection.get("team") in {"colonial", "warden"}}
    if teams == {"colonial"}:
        return (0, 255, 0)
    if teams == {"warden"}:
        return (255, 0, 0)
    return (0, 255, 255)


def draw_annotations(
    base_bgr: np.ndarray,
    blobs: list[dict[str, Any]],
    icons: list[detector.IconTemplate],
    blob_mask: np.ndarray,
    hud_mask: np.ndarray,
) -> np.ndarray:
    """Overlay masks, blob labels, and detected template borders."""

    clean_blob_mask = blob_mask & ~hud_mask
    background_mask = ~clean_blob_mask & ~hud_mask
    out = overlay_mask(base_bgr, background_mask, (0, 0, 0), 0.45)
    out = overlay_mask(out, hud_mask, (0, 0, 0), 0.70)
    icons_by_name = {icon.name: icon for icon in icons}
    for blob in blobs:
        bbox = blob["bbox"]
        label_origin = (int(bbox["x"]), max(12, int(bbox["y"]) - 4))
        cv2.putText(
            out,
            blob_label(blob),
            label_origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            blob_label_color(blob),
            1,
            cv2.LINE_AA,
        )
        for detection in blob["detections"]:
            draw_template_border(out, icons_by_name, detection)
    return out


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON with stable indentation."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract infantry and vehicle icon centers from a screenshot and optional icon mask.")
    parser.add_argument(
        "input",
        type=Path,
        nargs="?",
        default=DEFAULT_INPUT_PATH,
        help=f"Input screenshot path. Defaults to {DEFAULT_INPUT_PATH}.",
    )
    parser.add_argument(
        "--icon-mask",
        type=Path,
        help="Icon mask path. Defaults to '<input_stem>_icon_mask.png' when present; otherwise the whole image is one foreground blob.",
    )
    parser.add_argument(
        "--hud-mask",
        type=Path,
        help="HUD mask path. Defaults to '<input_stem>_hud_mask.png' when present.",
    )
    parser.add_argument("--blob-id", type=int, help="Only run detection on one 4-connected blob label.")
    parser.add_argument("--diagnose", action="store_true", help="Print detailed diagnostics for one --blob-id.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="With --diagnose, print expanded score formulas with all numbers plugged in.",
    )
    parser.add_argument(
        "--max-verbose",
        action="store_true",
        help="With --diagnose, also print expanded static score formulas for listed search candidates. Implies --verbose.",
    )
    parser.add_argument(
        "--show-failed-candidate-score",
        action="store_true",
        help="With --diagnose, print score data for the best candidate that failed to extend the final hypothesis.",
    )
    parser.add_argument(
        "--debug-stack",
        nargs="?",
        const=True,
        default=False,
        help="With --diagnose, optionally pass a custom per-blob debug stack PNG path.",
    )
    parser.add_argument(
        "--no-debug-stack",
        action="store_true",
        help="With --diagnose, skip writing the default per-blob debug stack.",
    )
    default_workers = max(1, min(6, (os.cpu_count() or 2) - 2))
    parser.add_argument(
        "--workers",
        type=int,
        default=default_workers,
        help=f"Worker processes for per-blob detection. Defaults to {default_workers}; use 1 for serial debugging.",
    )
    parser.add_argument(
        "--output-label",
        "--output-tag",
        dest="output_label",
        help="Insert this string into default log and icon_centers JSON filenames, e.g. 'control' or 'modified'.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help=(
            "Output JSON path. Defaults to '<input_stem>[_label]_icon_centers.json' for full runs "
            "and '<input_stem>_blob_<blob_id>[_label]_icon_centers.json' for diagnose runs."
        ),
    )
    parser.add_argument("--output-image", type=Path, help="Output annotated image path. Defaults to '<input_stem>_icon_detected.png'.")
    parser.add_argument(
        "--reprocess-map-icons",
        action="store_true",
        help="Regenerate processed-map-icons from game-assets before detection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input
    output_label = normalize_output_label(args.output_label)
    icon_mask_path = args.icon_mask if args.icon_mask is not None else default_icon_mask_path(input_path)
    hud_mask_path = args.hud_mask if args.hud_mask is not None else default_hud_mask_path(input_path)
    if args.output_json is not None:
        output_json_path = args.output_json
    elif args.diagnose and args.blob_id is not None:
        output_json_path = default_diagnose_output_json_path(input_path, args.blob_id, output_label)
    else:
        output_json_path = default_output_json_path(input_path, output_label)
    output_image_path = args.output_image or default_output_image_path(input_path)

    log_path = (
        default_diagnose_log_path(input_path, args.blob_id, output_label)
        if args.diagnose and args.blob_id is not None
        else default_main_log_path(input_path, output_label)
    )
    setup_terminal_log(log_path)

    if args.reprocess_map_icons:
        from process_map_icons import process_map_icons

        process_map_icons()
    if args.max_verbose:
        args.verbose = True

    base_bgr = load_observed_u8(input_path)
    icon_mask, used_mask_path = load_icon_mask(icon_mask_path, base_bgr.shape[:2])
    hud_mask, used_hud_mask_path = load_optional_mask(hud_mask_path, base_bgr.shape[:2])
    icon_mask &= ~hud_mask
    icons = detector.load_processed_icon_templates()
    padding = max_template_padding(icons)
    blobs = label_blobs(icon_mask, args.blob_id)

    if args.diagnose:
        if args.blob_id is None:
            raise ValueError("--diagnose requires --blob-id")
        if not blobs:
            raise ValueError(f"Blob {args.blob_id} was not found")
        blob = blobs[0]
        print(f"Diagnosing blob {blob.blob_id}: bbox=({blob.x},{blob.y},{blob.w},{blob.h}) area={blob.area}", flush=True)
        crop = crop_blob(base_bgr, blob, padding)
        result = diagnose_blob(
            blob,
            crop,
            icons,
            verbose=args.verbose,
            max_verbose=args.max_verbose,
            show_failed_candidate=args.show_failed_candidate_score,
        )
        payload = {
            "input": str(input_path),
            "icon_mask": used_mask_path,
            "hud_mask": used_hud_mask_path,
            "connectivity": 4,
            "diagnose": True,
            "blob_id_filter": args.blob_id,
            "output_label": output_label,
            "blob_count": 1,
            "detection_count": len(result["detections"]),
            "detections": result["detections"],
            "blobs": [result],
        }
        write_json(output_json_path, payload)
        print(f"Wrote: {output_json_path}", flush=True)
        if not args.no_debug_stack:
            debug_stack_path = (
                default_debug_stack_path(input_path, blob.blob_id)
                if args.debug_stack is False or args.debug_stack is True
                else Path(args.debug_stack)
            )
            write_blob_debug_stack(debug_stack_path, blob, crop, icons)
        return

    blob_results: list[dict[str, Any]]
    worker_count = max(1, int(args.workers))
    if worker_count == 1 or len(blobs) <= 1:
        blob_results = []
        for index, blob in enumerate(blobs, start=1):
            print(
                f"Blob {blob.blob_id} ({index}/{len(blobs)}): bbox=({blob.x},{blob.y},{blob.w},{blob.h}) area={blob.area}",
                flush=True,
            )
            crop = crop_blob(base_bgr, blob, padding)
            result = detect_blob(blob, crop, icons)
            blob_results.append(result)
            print(f"  {result['status']}: {len(result['detections'])} detections", flush=True)
    else:
        print(f"Processing {len(blobs)} blobs with {worker_count} workers", flush=True)
        blob_results = []
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=init_worker,
            initargs=(base_bgr, icons, padding),
        ) as executor:
            future_to_blob = {executor.submit(process_blob_worker, blob): blob for blob in blobs}
            for completed, future in enumerate(as_completed(future_to_blob), start=1):
                blob = future_to_blob[future]
                result = future.result()
                blob_results.append(result)
                print(
                    f"Blob {blob.blob_id} ({completed}/{len(blobs)}): {result['status']}: {len(result['detections'])} detections",
                    flush=True,
                )
        blob_results.sort(key=lambda item: int(item["blob_id"]))

    all_detections: list[dict[str, Any]] = []
    for result in blob_results:
        all_detections.extend(result["detections"])

    payload = {
        "input": str(input_path),
        "icon_mask": used_mask_path,
        "hud_mask": used_hud_mask_path,
        "connectivity": 4,
        "blob_id_filter": args.blob_id,
        "output_label": output_label,
        "workers": worker_count,
        "blob_count": len(blob_results),
        "detection_count": len(all_detections),
        "detections": all_detections,
        "blobs": blob_results,
    }
    write_json(output_json_path, payload)

    annotated = draw_annotations(base_bgr, blob_results, icons, icon_mask, hud_mask)
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_image_path), annotated)

    print(f"Wrote: {output_json_path}")
    print(f"Wrote: {output_image_path}")
    print(f"Detected centers: {len(all_detections)}")


if __name__ == "__main__":
    detector.CANDIDATES = []
    main()
