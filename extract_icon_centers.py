from __future__ import annotations

import argparse
import os
import json
import atexit
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

import detect_overlapping_map_icons as detector
from utils.config import (
    COLONIAL_FILL_MATCH_DISTANCE,
    COLONIAL_TOP_BLACK_DISTANCE,
    FILL_MATCH_DISTANCE,
    ROOT,
    SAT,
    TOP_BLACK_DISTANCE,
    WARDEN_FILL_MATCH_DISTANCE,
    WARDEN_TOP_BLACK_DISTANCE,
)


DEFAULT_INPUT_PATH = ROOT / "full_input" / "test_1" / "test_1_raw.png"
MAX_BLOB_CROP_PIXELS = 120_000
MAX_CANDIDATES_PER_BLOB = 32
MAX_BLOB_BEAM_WIDTH = 8
MIN_TOP_ICON_BORDER_COVERAGE = 0.40
MIN_TOP_BORDER_GATE_COVERAGE = 0.28
ORANGE_ICON_FAMILIES = {"shield", "diamond", "medical"}
TOP_BORDER_LABEL_BY_FAMILY = {
    "triangle": "Triangle",
    "dot": "Dot",
    "square": "Square",
    "shield": "Shield",
    "diamond": "Diamond",
    "medical": "Medical",
}
WORKER_BASE_BGR: np.ndarray | None = None
WORKER_ICONS: list[detector.IconTemplate] | None = None
WORKER_PADDING: int | None = None
WORKER_PROFILING = False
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


@dataclass(frozen=True)
class ObservationMaps:
    """Evidence maps for candidate scoring and debug display."""

    t: np.ndarray
    u: np.ndarray
    d: np.ndarray
    e: np.ndarray
    fvis: np.ndarray
    t_by_team: dict[str, np.ndarray]
    u_by_team: dict[str, np.ndarray]
    top_gate_by_key: dict[str, np.ndarray]


def default_icon_mask_path(input_path: Path) -> Path:
    """Build the default sibling icon-mask path for an input image."""

    return input_path.with_name(f"{input_path.stem}_icon_mask.png")


def default_hud_mask_path(input_path: Path) -> Path:
    """Build the default sibling HUD-mask path for an input image."""

    return input_path.with_name(f"{input_path.stem}_hud_mask.png")


def default_removed_foreground_mask_path(input_path: Path) -> Path:
    """Build the default sibling removed-foreground debug-mask path."""

    return input_path.with_name(f"{input_path.stem}_removed_foreground_mask.png")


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


def rounded_seconds(seconds: float) -> float:
    """Round elapsed seconds for compact, stable JSON profiling output."""

    return round(float(seconds), 6)


def add_profile_timing(profile: dict[str, Any] | None, key: str, seconds: float) -> None:
    """Accumulate a timing value in a profiling dictionary when profiling is enabled."""

    if profile is None:
        return
    profile[key] = rounded_seconds(float(profile.get(key, 0.0)) + seconds)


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


def load_removed_foreground_mask(path: Path | None, shape: tuple[int, int]) -> tuple[np.ndarray, str | None]:
    """Load a remove_background debug mask where gray pixels mark removed foreground."""

    if path is None or not path.exists():
        return np.zeros(shape, dtype=bool), None

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.shape != shape:
        raise ValueError(f"Mask shape {mask.shape} does not match input shape {shape}: {path}")
    return ((mask > 0) & (mask < 255)), str(path)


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


def template_team_from_name(icon_name: str) -> str:
    """Infer a template's authored team from its filename prefix."""

    if icon_name.startswith("W-"):
        return "warden"
    if icon_name.startswith("C-"):
        return "colonial"
    if icon_name.startswith("O-"):
        return "orange"
    return "unknown"


def icon_family(icon_name: str) -> str:
    """Return the normalized icon family for a processed template name."""

    return detector.icon_family_from_name(icon_name)


def icon_family_label(family: str) -> str:
    """Return the user-facing family label used in top-border gate names."""

    return TOP_BORDER_LABEL_BY_FAMILY.get(family, family.capitalize())


def top_border_gate_key(family: str, team: str) -> str:
    """Return the pre-sweep top-border gate name for one family/team state."""

    prefix = "Orange" if team == "orange" else "Normal"
    return f"{prefix}_{icon_family_label(family)}"


def icon_allows_orange(icon_name: str) -> bool:
    """Return whether a template family may appear with the orange warning tint."""

    return icon_family(icon_name) in ORANGE_ICON_FAMILIES


def orange_color_evidence(observed: np.ndarray, in_blob: np.ndarray) -> np.ndarray:
    """Build soft evidence for orange damage-warning border/fill pixels."""

    observed_u8 = np.clip(observed * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(observed_u8, cv2.COLOR_BGR2HSV)
    bgr = observed_u8.astype(np.int16)
    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    value = hsv[:, :, 2]
    orange_hue = (hue >= 3) & (hue <= 35)
    orange_rgb = (r >= g + 8) & (g >= b + 6) & (r >= b + 28)
    hard = orange_hue & orange_rgb & (sat >= 24) & (value >= 35) & in_blob
    hard_f = hard.astype(np.float32)
    soft = cv2.GaussianBlur(hard_f, (3, 3), 0)
    return np.clip(np.maximum(hard_f, soft * 0.50) * in_blob.astype(np.float32), 0.0, 1.0)


def build_masked_observation_maps(
    observed: np.ndarray,
    blob_mask: np.ndarray,
    icons: list[detector.IconTemplate],
) -> ObservationMaps:
    """Build detector evidence maps from an explicit foreground blob mask."""

    in_blob = blob_mask.astype(bool)
    gray_u8 = cv2.cvtColor((observed * 255.0).astype(np.uint8), cv2.COLOR_BGR2GRAY)
    dist_black = np.linalg.norm(observed, axis=2) * 255.0
    colonial_icons = [icon for icon in icons if template_team_from_name(icon.name) == "colonial"]
    warden_icons = [icon for icon in icons if template_team_from_name(icon.name) == "warden"]
    t_normal = detector.top_border_evidence_from_black_distance(
        dist_black,
        in_blob,
        WARDEN_TOP_BLACK_DISTANCE,
    )
    t_orange = orange_color_evidence(observed, in_blob)
    u_colonial = detector.fill_over_border_evidence(
        observed,
        colonial_icons or icons,
        in_blob,
        t_normal,
        dist_black,
        COLONIAL_FILL_MATCH_DISTANCE,
    )
    u_warden = detector.fill_over_border_evidence(
        observed,
        warden_icons or icons,
        in_blob,
        t_normal,
        dist_black,
        WARDEN_FILL_MATCH_DISTANCE,
    )
    u_orange = np.zeros_like(t_orange, dtype=np.float32)
    t = np.maximum(t_normal, t_orange)
    u = np.maximum(np.maximum(u_colonial, u_warden), u_orange)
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
    return ObservationMaps(
        t=t,
        u=u,
        d=d,
        e=e,
        fvis=fvis,
        t_by_team={
            "colonial": t_normal,
            "warden": t_normal,
            "orange": t_orange,
            "normal": t_normal,
            "unknown": t,
        },
        u_by_team={
            "colonial": u_colonial,
            "warden": u_warden,
            "orange": u_orange,
            "normal": np.maximum(u_colonial, u_warden),
            "unknown": u,
        },
        top_gate_by_key={
            "normal": t_normal,
            "orange": t_orange,
        },
    )


def build_center_search_mask(blob_mask: np.ndarray) -> np.ndarray:
    """Allow candidate centers only in or very near the current blob."""

    radius = max(4, detector.NMS_RADIUS)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    return cv2.dilate(blob_mask.astype(np.uint8) * 255, kernel, iterations=1) > 0


def generate_candidates_in_mask(
    icons: list[detector.IconTemplate],
    observed: np.ndarray,
    maps: ObservationMaps,
    center_mask: np.ndarray,
    possible_top_keys: dict[str, float] | None = None,
    profiling: dict[str, Any] | None = None,
) -> list[detector.Candidate]:
    """Generate candidates whose centers are inside a current-blob search mask."""

    height, width = observed.shape[:2]
    observed_u8 = np.clip(observed * 255.0, 0, 255).astype(np.uint8)
    blob_mask = maps.e <= 0.0
    all_candidates: list[detector.Candidate] = []
    icon_profiles: list[dict[str, Any]] | None = None
    if profiling is not None:
        icon_profiles = []
        profiling["candidate_icons"] = icon_profiles
    for icon_idx, icon in enumerate(icons):
        family = icon_family(icon.name)
        normal_top_key = top_border_gate_key(family, "normal")
        orange_top_key = top_border_gate_key(family, "orange")
        icon_profile: dict[str, Any] | None = None
        icon_start = time.perf_counter()
        if icon_profiles is not None:
            icon_profile = {
                "icon": icon.name,
                "family": family,
                "normal_top_key": normal_top_key,
                "orange_top_key": orange_top_key if family in ORANGE_ICON_FAMILIES else None,
                "normal_gate_coverage": (
                    round(float(possible_top_keys.get(normal_top_key, 0.0)), 4)
                    if possible_top_keys is not None
                    else None
                ),
                "orange_gate_coverage": (
                    round(float(possible_top_keys.get(orange_top_key, 0.0)), 4)
                    if possible_top_keys is not None and family in ORANGE_ICON_FAMILIES
                    else None
                ),
                "skipped": False,
                "centers_checked": 0,
                "placements": 0,
                "positive_candidates": 0,
                "candidates_after_nms": 0,
                "candidates_kept": 0,
                "team_counts": {},
            }
        if possible_top_keys is not None:
            has_normal_top = normal_top_key in possible_top_keys
            has_orange_top = family in ORANGE_ICON_FAMILIES and orange_top_key in possible_top_keys
            if not has_normal_top and not has_orange_top:
                if icon_profile is not None:
                    icon_profile["skipped"] = True
                    icon_profile["skip_reason"] = "top_border_gate"
                    icon_profile["seconds"] = rounded_seconds(time.perf_counter() - icon_start)
                    icon_profiles.append(icon_profile)
                continue
        icon_candidates: list[detector.Candidate] = []
        scan_start = time.perf_counter()
        for cy in range(0, height, detector.GRID_STRIDE):
            for cx in range(0, width, detector.GRID_STRIDE):
                if not center_mask[cy, cx]:
                    continue
                if icon_profile is not None:
                    icon_profile["centers_checked"] += 1
                candidate = detector.placement_for_center(icon, cx, cy, width, height)
                if candidate is None:
                    continue
                if icon_profile is not None:
                    icon_profile["placements"] += 1
                candidate.icon_idx = icon_idx
                candidate.family = family
                team, team_bgr = detect_team_for_candidate(observed_u8, blob_mask, candidate)
                if team == "orange":
                    if family not in ORANGE_ICON_FAMILIES:
                        continue
                    if possible_top_keys is not None and orange_top_key not in possible_top_keys:
                        continue
                elif possible_top_keys is not None and normal_top_key not in possible_top_keys:
                    continue
                if team == "unknown":
                    team = template_team_from_name(icon.name)
                candidate.team = team
                candidate.team_bgr = team_bgr
                candidate.t_map = maps.t_by_team.get(team, maps.t)
                candidate.u_map = maps.u_by_team.get(team, maps.u)
                candidate.static_score = detector.score_static(candidate, maps.t, maps.u, maps.d, maps.e)
                if candidate.static_score > 0:
                    icon_candidates.append(candidate)
                    if icon_profile is not None:
                        icon_profile["positive_candidates"] += 1
                        team_counts = icon_profile["team_counts"]
                        team_counts[team] = int(team_counts.get(team, 0)) + 1
        scan_seconds = time.perf_counter() - scan_start
        rank_start = time.perf_counter()
        icon_candidates.sort(key=lambda item: item.static_score, reverse=True)
        icon_candidates = detector.nms_candidates(icon_candidates[: detector.STATIC_TOP_N * 2], detector.NMS_RADIUS)
        after_nms_count = len(icon_candidates)
        all_candidates.extend(icon_candidates[: detector.STATIC_TOP_N])
        rank_seconds = time.perf_counter() - rank_start
        if icon_profile is not None:
            icon_profile["candidates_after_nms"] = after_nms_count
            icon_profile["candidates_kept"] = min(after_nms_count, detector.STATIC_TOP_N)
            icon_profile["scan_seconds"] = rounded_seconds(scan_seconds)
            icon_profile["rank_nms_seconds"] = rounded_seconds(rank_seconds)
            icon_profile["seconds"] = rounded_seconds(time.perf_counter() - icon_start)
            icon_profiles.append(icon_profile)
    final_rank_start = time.perf_counter()
    all_candidates.sort(key=lambda item: item.static_score, reverse=True)
    add_profile_timing(profiling, "candidate_final_sort_seconds", time.perf_counter() - final_rank_start)
    return all_candidates


def top_border_coverage(candidate: detector.Candidate, t: np.ndarray) -> float:
    """Return how much of a candidate border is supported by top-border evidence."""

    border_total = float(np.sum(candidate.border_mask))
    if border_total <= detector.MASK_EPS:
        return 0.0

    t, _u = detector.candidate_evidence_maps(candidate, t, t)
    sl = np.s_[candidate.y0 : candidate.y1, candidate.x0 : candidate.x1]
    supported = float(np.sum(t[sl] * candidate.border_mask))
    return supported / border_total


def best_top_gate_coverage(
    icon: detector.IconTemplate,
    top_map: np.ndarray,
    center_mask: np.ndarray,
) -> float:
    """Return the best top-border support for a template family in a blob crop."""

    height, width = top_map.shape
    best = 0.0
    for cy in range(0, height, detector.GRID_STRIDE):
        for cx in range(0, width, detector.GRID_STRIDE):
            if not center_mask[cy, cx]:
                continue
            candidate = detector.placement_for_center(icon, cx, cy, width, height)
            if candidate is None:
                continue
            coverage = top_border_coverage(candidate, top_map)
            if coverage > best:
                best = coverage
                if best >= MIN_TOP_BORDER_GATE_COVERAGE:
                    return best
    return best


def possible_top_border_keys(
    icons: list[detector.IconTemplate],
    maps: ObservationMaps,
    center_mask: np.ndarray,
) -> dict[str, float]:
    """Compute the top-border family/team states worth scanning in a blob crop."""

    representative_by_family: dict[str, detector.IconTemplate] = {}
    for icon in icons:
        family = icon_family(icon.name)
        representative_by_family.setdefault(family, icon)

    possible: dict[str, float] = {}
    normal_top_map = maps.top_gate_by_key["normal"]
    orange_top_map = maps.top_gate_by_key["orange"]
    for family, icon in representative_by_family.items():
        if family not in TOP_BORDER_LABEL_BY_FAMILY:
            continue
        normal_key = top_border_gate_key(family, "normal")
        normal_coverage = best_top_gate_coverage(icon, normal_top_map, center_mask)
        if normal_coverage >= MIN_TOP_BORDER_GATE_COVERAGE:
            possible[normal_key] = float(normal_coverage)
        if family in ORANGE_ICON_FAMILIES:
            orange_key = top_border_gate_key(family, "orange")
            orange_coverage = best_top_gate_coverage(icon, orange_top_map, center_mask)
            if orange_coverage >= MIN_TOP_BORDER_GATE_COVERAGE:
                possible[orange_key] = float(orange_coverage)
    return possible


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

    family = icon_family(icon_name)
    if family == "dot":
        return "infantry"
    if family == "triangle":
        return "vehicle"
    if family in {"shield", "diamond", "medical", "square"}:
        return family
    return "unknown"


def team_corrected_template_name(icon_name: str, team: str) -> str:
    """Return the same template family with the sampled team prefix."""

    prefix_by_team = {
        "colonial": "C",
        "warden": "W",
        "orange": "O",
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

    if r >= g + 8 and g >= b + 6 and r >= b + 28:
        return "orange", tint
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


def detect_blob(
    blob: Blob,
    crop: Crop,
    icons: list[detector.IconTemplate],
    profiling: bool = False,
) -> dict[str, Any]:
    """Run the overlapping-icon detector on one isolated blob crop."""

    profile: dict[str, Any] | None = None
    blob_start = time.perf_counter()
    if profiling:
        profile = {
            "blob_id": blob.blob_id,
            "area": blob.area,
            "crop_pixels": int(crop.observed.shape[0] * crop.observed.shape[1]),
        }

    def finish(result: dict[str, Any]) -> dict[str, Any]:
        if profile is not None:
            profile["candidate_count"] = int(result.get("candidate_count", 0))
            profile["searched_candidate_count"] = int(result.get("searched_candidate_count", 0))
            profile["detection_count"] = len(result.get("detections", []))
            profile["status"] = result.get("status")
            profile["total_seconds"] = rounded_seconds(time.perf_counter() - blob_start)
            result["profile"] = profile
        return result

    crop_pixels = int(crop.observed.shape[0] * crop.observed.shape[1])
    if crop_pixels > MAX_BLOB_CROP_PIXELS:
        return finish({
            "blob_id": blob.blob_id,
            "bbox": {"x": blob.x, "y": blob.y, "w": blob.w, "h": blob.h},
            "area": blob.area,
            "crop": {"x": crop.x, "y": crop.y, "w": int(crop.observed.shape[1]), "h": int(crop.observed.shape[0])},
            "candidate_count": 0,
            "searched_candidate_count": 0,
            "score": 0.0,
            "status": "skipped_large_crop",
            "detections": [],
        })

    phase_start = time.perf_counter()
    observed = crop.observed.astype(np.float32) / 255.0
    add_profile_timing(profile, "input_prepare_seconds", time.perf_counter() - phase_start)

    phase_start = time.perf_counter()
    maps = build_masked_observation_maps(observed, crop.mask, icons)
    add_profile_timing(profile, "build_maps_seconds", time.perf_counter() - phase_start)
    t, u, d, e = maps.t, maps.u, maps.d, maps.e

    phase_start = time.perf_counter()
    center_search_mask = build_center_search_mask(crop.mask)
    add_profile_timing(profile, "center_mask_seconds", time.perf_counter() - phase_start)

    phase_start = time.perf_counter()
    top_keys = possible_top_border_keys(icons, maps, center_search_mask)
    add_profile_timing(profile, "top_gate_seconds", time.perf_counter() - phase_start)

    phase_start = time.perf_counter()
    candidates = generate_candidates_in_mask(icons, observed, maps, center_search_mask, top_keys, profile)
    add_profile_timing(profile, "candidate_generation_seconds", time.perf_counter() - phase_start)

    phase_start = time.perf_counter()
    searched_candidates = candidates[:MAX_CANDIDATES_PER_BLOB]
    detector.CANDIDATES = searched_candidates
    result: dict[str, Any] = {
        "blob_id": blob.blob_id,
        "bbox": {"x": blob.x, "y": blob.y, "w": blob.w, "h": blob.h},
        "area": blob.area,
        "crop": {"x": crop.x, "y": crop.y, "w": int(crop.observed.shape[1]), "h": int(crop.observed.shape[0])},
        "candidate_count": len(candidates),
        "searched_candidate_count": len(searched_candidates),
        "top_border_keys": sorted(top_keys),
        "top_border_key_coverage": {key: round(value, 4) for key, value in sorted(top_keys.items())},
        "score": 0.0,
        "detections": [],
    }
    add_profile_timing(profile, "result_setup_seconds", time.perf_counter() - phase_start)
    if not searched_candidates:
        result["status"] = "no_candidates"
        return finish(result)

    phase_start = time.perf_counter()
    hypotheses = run_blob_beam_search(searched_candidates, observed.shape[:2], t, u, d, e)
    add_profile_timing(profile, "beam_search_seconds", time.perf_counter() - phase_start)
    if not hypotheses or not hypotheses[0].picks:
        result["status"] = "no_detections"
        return finish(result)

    best_hypothesis = hypotheses[0]

    phase_start = time.perf_counter()
    result["score"] = float(best_hypothesis.score)
    result["status"] = "detected" if best_hypothesis.picks else "no_detections"
    for order, candidate_idx in enumerate(best_hypothesis.picks, start=1):
        candidate = searched_candidates[candidate_idx]
        icon_name = icons[candidate.icon_idx].name
        family = icon_family(icon_name)
        team, team_bgr = detect_team_for_candidate(crop.observed, crop.mask, candidate)
        if team == "orange" and family not in ORANGE_ICON_FAMILIES:
            team = "unknown"
        result["detections"].append(
            {
                "order": order,
                "kind": icon_kind(icon_name),
                "family": family,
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
    add_profile_timing(profile, "detection_output_seconds", time.perf_counter() - phase_start)
    return finish(result)


def no_detection_blob_result(blob: Blob) -> dict[str, Any]:
    """Build a blob record without running template matching."""

    return {
        "blob_id": blob.blob_id,
        "bbox": {"x": blob.x, "y": blob.y, "w": blob.w, "h": blob.h},
        "area": blob.area,
        "candidate_count": 0,
        "searched_candidate_count": 0,
        "score": 0.0,
        "status": "not_run",
        "detections": [],
    }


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

    t, u = detector.candidate_evidence_maps(candidate, t, u)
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


def final_next_replacement_attempt(
    hypothesis: detector.Hypothesis,
    attempt: dict[str, Any],
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> dict[str, Any] | None:
    """Score a failed next candidate as a replacement for the preceding pick."""

    insertion_index = int(attempt["insertion_index"])
    if insertion_index <= 0 or not hypothesis.picks:
        return None

    replace_pick_index = min(insertion_index - 1, len(hypothesis.picks) - 1)
    candidate_idx = int(attempt["candidate_idx"])
    candidate = candidates[candidate_idx]
    replaced_candidate_idx = int(hypothesis.picks[replace_pick_index])
    replaced_candidate = candidates[replaced_candidate_idx]
    prefix_hypothesis = detector.replay_hypothesis(
        hypothesis.picks[:replace_pick_index],
        shape,
        t,
        u,
        d,
        e,
    )
    candidate_breakdown = detector.score_breakdown(candidate, prefix_hypothesis, t, u, d, e)
    replaced_breakdown = detector.score_breakdown(replaced_candidate, prefix_hypothesis, t, u, d, e)

    replacement_picks = hypothesis.picks.copy()
    replacement_picks[replace_pick_index] = candidate_idx
    replacement_hypothesis = detector.replay_hypothesis(replacement_picks, shape, t, u, d, e)

    return {
        "replace_pick_index": replace_pick_index,
        "replace_order": replace_pick_index + 1,
        "replaced_candidate_idx": replaced_candidate_idx,
        "replaced_candidate": replaced_candidate,
        "breakdown": candidate_breakdown,
        "replaced_breakdown": replaced_breakdown,
        "slot_delta": candidate_breakdown.total - replaced_breakdown.total,
        "stack_delta": replacement_hypothesis.score - hypothesis.score,
        "replacement_score": replacement_hypothesis.score,
        "top_ok": hypothesis_has_supported_top(replacement_hypothesis, t),
        "duplicate": hypothesis_has_exact_family_duplicate(replacement_hypothesis),
        "hypothesis": replacement_hypothesis,
    }


def best_append_continuation_attempt(
    prefix_picks: list[int],
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> dict[str, Any] | None:
    """Find the best next candidate when a replacement prefix is held fixed."""

    if not prefix_picks:
        return None

    prefix_hypothesis = detector.replay_hypothesis(prefix_picks, shape, t, u, d, e)
    attempts: list[dict[str, Any]] = []
    picked = set(prefix_picks)
    for candidate_idx, candidate in enumerate(candidates):
        if candidate_idx in picked:
            continue
        breakdown = detector.score_breakdown(candidate, prefix_hypothesis, t, u, d, e)
        next_picks = prefix_picks + [candidate_idx]
        next_hypothesis = detector.replay_hypothesis(next_picks, shape, t, u, d, e)
        top_ok = hypothesis_has_supported_top(next_hypothesis, t)
        duplicate = hypothesis_has_exact_family_duplicate(next_hypothesis)
        if duplicate:
            reason = "exact_same_family_duplicate"
        elif not top_ok:
            reason = "top_border_gate"
        elif breakdown.total <= 0:
            reason = "non_positive_gain"
        else:
            reason = "would_extend_hypothesis"
        attempts.append(
            {
                "candidate_idx": candidate_idx,
                "candidate": candidate,
                "breakdown": breakdown,
                "reason": reason,
                "top_ok": top_ok,
                "duplicate": duplicate,
                "valid_for_growth": top_ok and not duplicate and breakdown.total > 0,
                "hypothesis": next_hypothesis,
            }
        )

    if not attempts:
        return None
    pool = [attempt for attempt in attempts if not attempt["duplicate"] and attempt["top_ok"]]
    if not pool:
        pool = attempts
    return max(pool, key=lambda attempt: float(attempt["breakdown"].total))


def final_next_slot_race_attempts(
    hypothesis: detector.Hypothesis,
    attempt: dict[str, Any],
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> list[dict[str, Any]]:
    """Score the final failed candidate against every accepted pick slot."""

    candidate_idx = int(attempt["candidate_idx"])
    candidate = candidates[candidate_idx]
    races: list[dict[str, Any]] = []
    for replace_pick_index, replaced_candidate_idx in enumerate(hypothesis.picks):
        replaced_candidate_idx = int(replaced_candidate_idx)
        replaced_candidate = candidates[replaced_candidate_idx]
        prefix_picks = hypothesis.picks[:replace_pick_index]
        prefix_hypothesis = detector.replay_hypothesis(prefix_picks, shape, t, u, d, e)
        candidate_breakdown = detector.score_breakdown(candidate, prefix_hypothesis, t, u, d, e)
        replaced_breakdown = detector.score_breakdown(replaced_candidate, prefix_hypothesis, t, u, d, e)
        replacement_prefix = prefix_picks + [candidate_idx]
        replacement_hypothesis = detector.replay_hypothesis(replacement_prefix, shape, t, u, d, e)
        continuation_attempt = best_append_continuation_attempt(replacement_prefix, candidates, shape, t, u, d, e)
        races.append(
            {
                "replace_pick_index": replace_pick_index,
                "replace_order": replace_pick_index + 1,
                "candidate_idx": candidate_idx,
                "candidate": candidate,
                "replaced_candidate_idx": replaced_candidate_idx,
                "replaced_candidate": replaced_candidate,
                "breakdown": candidate_breakdown,
                "replaced_breakdown": replaced_breakdown,
                "slot_delta": candidate_breakdown.total - replaced_breakdown.total,
                "replacement_prefix": replacement_prefix,
                "replacement_score": replacement_hypothesis.score,
                "replacement_top_ok": hypothesis_has_supported_top(replacement_hypothesis, t),
                "replacement_duplicate": hypothesis_has_exact_family_duplicate(replacement_hypothesis),
                "continuation": continuation_attempt,
            }
        )
    return races


def format_candidate_reference(
    candidate_idx: int,
    candidate: detector.Candidate,
    crop: Crop,
    icons: list[detector.IconTemplate],
) -> str:
    """Return a compact candidate id, template, and global center string."""

    return (
        f"candidate {candidate_idx} {icons[candidate.icon_idx].name} "
        f"global=({candidate.cx + crop.x},{candidate.cy + crop.y})"
    )


def score_terms_summary(breakdown: detector.ScoreBreakdown) -> str:
    """Return the most useful score terms for one compact race row."""

    return (
        f"top={breakdown.gain_top:.3f} u1={breakdown.gain_u1:.3f} fill={breakdown.gain_fill:.3f} "
        f"pen_over={breakdown.pen_over:.3f} pen_border_over_u={breakdown.pen_border_over_u:.3f} "
        f"pen_border_not_top={breakdown.pen_border_not_top:.3f} dup={breakdown.dup_pen:.3f}"
    )


def print_final_next_candidate_attempt(
    attempt: dict[str, Any],
    replacement_attempt: dict[str, Any] | None,
    crop: Crop,
    icons: list[detector.IconTemplate],
    t: np.ndarray,
    verbose: bool,
) -> None:
    """Print diagnostic score data for the final next candidate."""

    candidate = attempt["candidate"]
    candidate_idx = int(attempt["candidate_idx"])
    growth_breakdown = attempt["breakdown"]
    breakdown = replacement_attempt["breakdown"] if replacement_attempt is not None else growth_breakdown
    icon_name = icons[candidate.icon_idx].name
    team, team_bgr = detect_team_for_candidate(crop.observed, crop.mask, candidate)
    corrected_template = team_corrected_template_name(icon_name, team)
    replacement_summary = "replacement=none"
    if replacement_attempt is not None:
        replaced_candidate = replacement_attempt["replaced_candidate"]
        replaced_icon_name = icons[replaced_candidate.icon_idx].name
        replacement_summary = (
            f"replaces_pick={replacement_attempt['replace_order']} "
            f"replaced_candidate={replacement_attempt['replaced_candidate_idx']} {replaced_icon_name} "
            f"replacement_delta={replacement_attempt['slot_delta']:.3f} "
            f"stack_delta={replacement_attempt['stack_delta']:.3f} "
            f"replacement_score={replacement_attempt['replacement_score']:.3f} "
            f"replacement_top_ok={replacement_attempt['top_ok']} "
            f"replacement_duplicate={replacement_attempt['duplicate']}"
        )
    print(
        f"final_next_candidate: candidate {candidate_idx} {icon_name} "
        f"corrected_template={corrected_template} kind={icon_kind(icon_name)} "
        f"team={team} team_bgr={list(team_bgr)} "
        f"global=({candidate.cx + crop.x},{candidate.cy + crop.y}) "
        f"inserted_at={attempt['insertion_index']} reason={attempt['reason']} "
        f"growth_net_gain={attempt['net_gain']:.3f} growth_marginal={growth_breakdown.total:.3f} "
        f"marginal={breakdown.total:.3f} {replacement_summary} "
        f"top_border_coverage={top_border_coverage(candidate, t):.3f}",
        flush=True,
    )
    score_label = "replacement_score_data" if replacement_attempt is not None else "insertion_score_data"
    print(
        f"final_next_candidate {score_label}: top={breakdown.gain_top:.3f} u1={breakdown.gain_u1:.3f} "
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
        if replacement_attempt is not None:
            replaced_candidate_idx = int(replacement_attempt["replaced_candidate_idx"])
            replaced_breakdown = replacement_attempt["replaced_breakdown"]
            print(
                f"final_next_candidate replaced candidate {replaced_candidate_idx} marginal "
                f"{replaced_breakdown.total:.3f} = {marginal_score_formula(replaced_breakdown)}",
                flush=True,
            )


def print_final_next_slot_races(
    races: list[dict[str, Any]],
    crop: Crop,
    icons: list[detector.IconTemplate],
    verbose: bool,
) -> None:
    """Print failed-candidate replacement races for each accepted pick slot."""

    if not races:
        print("failed_candidate_slot_races: none", flush=True)
        return

    candidate_idx = int(races[0]["candidate_idx"])
    candidate = races[0]["candidate"]
    print(
        f"failed_candidate_slot_races: {format_candidate_reference(candidate_idx, candidate, crop, icons)}",
        flush=True,
    )
    for race in races:
        replaced_candidate_idx = int(race["replaced_candidate_idx"])
        replaced_candidate = race["replaced_candidate"]
        breakdown = race["breakdown"]
        replaced_breakdown = race["replaced_breakdown"]
        print(
            f"  replace pick {race['replace_order']}: failed marginal={breakdown.total:.3f} "
            f"vs accepted {format_candidate_reference(replaced_candidate_idx, replaced_candidate, crop, icons)} "
            f"marginal={replaced_breakdown.total:.3f} delta={race['slot_delta']:.3f} "
            f"replacement_score={race['replacement_score']:.3f} "
            f"replacement_top_ok={race['replacement_top_ok']} replacement_duplicate={race['replacement_duplicate']} "
            f"failed_terms=({score_terms_summary(breakdown)}) "
            f"accepted_terms=({score_terms_summary(replaced_breakdown)})",
            flush=True,
        )
        continuation = race["continuation"]
        if continuation is None:
            print("    best_continuation: none", flush=True)
        else:
            continuation_idx = int(continuation["candidate_idx"])
            continuation_candidate = continuation["candidate"]
            continuation_breakdown = continuation["breakdown"]
            print(
                f"    best_continuation: {format_candidate_reference(continuation_idx, continuation_candidate, crop, icons)} "
                f"marginal={continuation_breakdown.total:.3f} reason={continuation['reason']} "
                f"stack_score={continuation['hypothesis'].score:.3f} "
                f"terms=({score_terms_summary(continuation_breakdown)})",
                flush=True,
            )
        if verbose:
            print(
                f"    failed formula = {marginal_score_formula(breakdown)}",
                flush=True,
            )
            print(
                f"    accepted formula = {marginal_score_formula(replaced_breakdown)}",
                flush=True,
            )
            if continuation is not None:
                print(
                    f"    continuation formula = {marginal_score_formula(continuation['breakdown'])}",
                    flush=True,
                )


def accepted_insertion_race_attempts(
    hypothesis: detector.Hypothesis,
    candidates: list[detector.Candidate],
    shape: tuple[int, int],
    t: np.ndarray,
    u: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
) -> list[dict[str, Any]]:
    """Reconstruct accepted discoveries and score every possible insertion slot."""

    races: list[dict[str, Any]] = []
    current_picks: list[int] = []
    current_hypothesis = detector.replay_hypothesis(current_picks, shape, t, u, d, e)
    for discovery_order, (candidate_idx, chosen_insertion_index) in enumerate(hypothesis.insertion_history, start=1):
        candidate_idx = int(candidate_idx)
        chosen_insertion_index = int(chosen_insertion_index)
        candidate = candidates[candidate_idx]
        attempts: list[dict[str, Any]] = []
        for insertion_index in range(len(current_picks) + 1):
            picks = current_picks.copy()
            picks.insert(insertion_index, candidate_idx)
            inserted_hypothesis = detector.replay_hypothesis(picks, shape, t, u, d, e)
            prefix_hypothesis = detector.replay_hypothesis(current_picks[:insertion_index], shape, t, u, d, e)
            breakdown = detector.score_breakdown(candidate, prefix_hypothesis, t, u, d, e)
            suffix_delta = inserted_hypothesis.score - current_hypothesis.score - breakdown.total
            suffix_rescores: list[dict[str, Any]] = []
            for prior_position in range(insertion_index, len(current_picks)):
                suffix_candidate_idx = int(current_picks[prior_position])
                suffix_candidate = candidates[suffix_candidate_idx]
                before_prefix = current_picks[:prior_position]
                after_prefix = picks[: prior_position + 1]
                before_hypothesis = detector.replay_hypothesis(before_prefix, shape, t, u, d, e)
                after_hypothesis = detector.replay_hypothesis(after_prefix, shape, t, u, d, e)
                before_breakdown = detector.score_breakdown(suffix_candidate, before_hypothesis, t, u, d, e)
                after_breakdown = detector.score_breakdown(suffix_candidate, after_hypothesis, t, u, d, e)
                suffix_rescores.append(
                    {
                        "candidate_idx": suffix_candidate_idx,
                        "candidate": suffix_candidate,
                        "before_position": prior_position,
                        "after_position": prior_position + 1,
                        "before_breakdown": before_breakdown,
                        "after_breakdown": after_breakdown,
                        "delta": after_breakdown.total - before_breakdown.total,
                    }
                )
            top_ok = hypothesis_has_supported_top(inserted_hypothesis, t)
            duplicate = hypothesis_has_exact_family_duplicate(inserted_hypothesis)
            if duplicate:
                reason = "exact_same_family_duplicate"
            elif not top_ok:
                reason = "top_border_gate"
            elif inserted_hypothesis.score - current_hypothesis.score <= 0:
                reason = "non_positive_gain"
            else:
                reason = "would_extend_hypothesis"
            attempts.append(
                {
                    "insertion_index": insertion_index,
                    "candidate_idx": candidate_idx,
                    "candidate": candidate,
                    "picks": picks,
                    "breakdown": breakdown,
                    "score": inserted_hypothesis.score,
                    "net_gain": inserted_hypothesis.score - current_hypothesis.score,
                    "suffix_delta": suffix_delta,
                    "suffix_rescores": suffix_rescores,
                    "top_ok": top_ok,
                    "duplicate": duplicate,
                    "reason": reason,
                    "chosen": insertion_index == chosen_insertion_index,
                }
            )
        races.append(
            {
                "discovery_order": discovery_order,
                "candidate_idx": candidate_idx,
                "candidate": candidate,
                "prior_picks": current_picks.copy(),
                "prior_score": current_hypothesis.score,
                "chosen_insertion_index": chosen_insertion_index,
                "attempts": attempts,
            }
        )
        current_picks.insert(chosen_insertion_index, candidate_idx)
        current_hypothesis = detector.replay_hypothesis(current_picks, shape, t, u, d, e)
    return races


def print_accepted_insertion_races(
    races: list[dict[str, Any]],
    crop: Crop,
    icons: list[detector.IconTemplate],
    verbose: bool,
    show_suffix_rescore: bool,
) -> None:
    """Print insertion alternatives for candidates accepted into the final hypothesis."""

    if not races:
        print("accepted_insertion_races: none", flush=True)
        return

    print("accepted_insertion_races:", flush=True)
    for race in races:
        candidate_idx = int(race["candidate_idx"])
        candidate = race["candidate"]
        print(
            f"  discovery {race['discovery_order']}: {format_candidate_reference(candidate_idx, candidate, crop, icons)} "
            f"prior_picks={race['prior_picks']} prior_score={race['prior_score']:.3f} "
            f"chosen_inserted_at={race['chosen_insertion_index']}",
            flush=True,
        )
        for attempt in race["attempts"]:
            marker = " chosen" if attempt["chosen"] else ""
            breakdown = attempt["breakdown"]
            print(
                f"    insert_at={attempt['insertion_index']}{marker}: picks={attempt['picks']} "
                f"score={attempt['score']:.3f} net_gain={attempt['net_gain']:.3f} "
                f"candidate_marginal={breakdown.total:.3f} suffix_delta={attempt['suffix_delta']:.3f} "
                f"reason={attempt['reason']} top_ok={attempt['top_ok']} duplicate={attempt['duplicate']} "
                f"terms=({score_terms_summary(breakdown)})",
                flush=True,
            )
            if verbose:
                print(
                    f"      candidate formula = {marginal_score_formula(breakdown)}",
                    flush=True,
                )
            if show_suffix_rescore and attempt["suffix_rescores"]:
                print("      suffix_rescore:", flush=True)
                for rescore in attempt["suffix_rescores"]:
                    suffix_candidate_idx = int(rescore["candidate_idx"])
                    suffix_candidate = rescore["candidate"]
                    before_breakdown = rescore["before_breakdown"]
                    after_breakdown = rescore["after_breakdown"]
                    print(
                        f"        {format_candidate_reference(suffix_candidate_idx, suffix_candidate, crop, icons)} "
                        f"before_pos={rescore['before_position']} after_pos={rescore['after_position']} "
                        f"before={before_breakdown.total:.3f} after={after_breakdown.total:.3f} "
                        f"delta={rescore['delta']:.3f} "
                        f"before_terms=({score_terms_summary(before_breakdown)}) "
                        f"after_terms=({score_terms_summary(after_breakdown)})",
                        flush=True,
                    )
                    if verbose:
                        print(
                            f"          before formula = {marginal_score_formula(before_breakdown)}",
                            flush=True,
                        )
                        print(
                            f"          after formula = {marginal_score_formula(after_breakdown)}",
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
    show_failed_candidate_slot_races: bool = False,
    show_insertion_races: bool = False,
    show_insertion_suffix_rescore: bool = False,
) -> dict[str, Any]:
    """Print detailed score diagnostics for one blob."""

    result = detect_blob(blob, crop, icons)
    print(json.dumps(result, indent=2), flush=True)

    observed = crop.observed.astype(np.float32) / 255.0
    maps = build_masked_observation_maps(observed, crop.mask, icons)
    t, u, d, e = maps.t, maps.u, maps.d, maps.e
    center_search_mask = build_center_search_mask(crop.mask)
    top_keys = possible_top_border_keys(icons, maps, center_search_mask)
    candidates = generate_candidates_in_mask(icons, observed, maps, center_search_mask, top_keys)
    searched_candidates = candidates[:MAX_CANDIDATES_PER_BLOB]
    detector.CANDIDATES = searched_candidates
    if top_keys:
        top_key_text = ", ".join(f"{key}={value:.3f}" for key, value in sorted(top_keys.items()))
    else:
        top_key_text = "none"
    print(f"top_border_gate: {top_key_text}", flush=True)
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
    needs_failed_candidate = show_failed_candidate or show_failed_candidate_slot_races
    final_next_attempt = (
        LAST_GROWTH_ATTEMPTS.get(tuple(best_hypothesis.picks))
        if needs_failed_candidate and best_hypothesis is not None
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

    if show_insertion_races:
        insertion_races = accepted_insertion_race_attempts(
            best_hypothesis,
            searched_candidates,
            observed.shape[:2],
            t,
            u,
            d,
            e,
        )
        print_accepted_insertion_races(insertion_races, crop, icons, verbose, show_insertion_suffix_rescore)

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
            replacement_attempt = final_next_replacement_attempt(
                best_hypothesis,
                final_next_attempt,
                searched_candidates,
                observed.shape[:2],
                t,
                u,
                d,
                e,
            )
            print_final_next_candidate_attempt(final_next_attempt, replacement_attempt, crop, icons, t, verbose)

    if show_failed_candidate_slot_races:
        if final_next_attempt is None:
            print("failed_candidate_slot_races: none", flush=True)
        else:
            slot_races = final_next_slot_race_attempts(
                best_hypothesis,
                final_next_attempt,
                searched_candidates,
                observed.shape[:2],
                t,
                u,
                d,
                e,
            )
            print_final_next_slot_races(slot_races, crop, icons, verbose)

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
    maps = build_masked_observation_maps(observed, crop.mask, icons)
    t, u, d, e = maps.t, maps.u, maps.d, maps.e
    center_search_mask = build_center_search_mask(crop.mask)
    top_keys = possible_top_border_keys(icons, maps, center_search_mask)
    candidates = generate_candidates_in_mask(icons, observed, maps, center_search_mask, top_keys)
    searched_candidates = candidates[:MAX_CANDIDATES_PER_BLOB]
    detector.CANDIDATES = searched_candidates

    panels = [
        detector.as_panel(observed, f"Blob {blob.blob_id} Original Crop"),
        detector.mask_panel((crop.mask.astype(np.uint8) * 255), f"Blob {blob.blob_id} Foreground Mask"),
        detector.mask_panel(t, f"T: Top evidence union (normal<={WARDEN_TOP_BLACK_DISTANCE:.0f}, orange color)"),
        detector.mask_panel(u, f"U: Team-selected under-fill union (C<={COLONIAL_FILL_MATCH_DISTANCE:.0f}, W<={WARDEN_FILL_MATCH_DISTANCE:.0f})"),
        detector.mask_panel(np.clip(d / SAT, 0.0, 1.0), "D: Capped Fill Evidence"),
    ]

    if searched_candidates:
        hypotheses = run_blob_beam_search(searched_candidates, observed.shape[:2], t, u, d, e)

        if hypotheses:
            best_hypothesis = hypotheses[0]
            comparison_observed = observed_for_verification(observed, crop.mask)
            bg = detector.background_median_bgr(observed)
            alpha_draw_order = list(reversed(best_hypothesis.picks))
            best_render, _border_weight = detector.composite_icons(
                observed.shape[:2],
                icons,
                best_hypothesis.picks,
                alpha_draw_order,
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


def init_worker(base_bgr: np.ndarray, icons: list[detector.IconTemplate], padding: int, profiling: bool = False) -> None:
    """Initialize per-process immutable detection context."""

    global WORKER_BASE_BGR, WORKER_ICONS, WORKER_PADDING, WORKER_PROFILING
    WORKER_BASE_BGR = base_bgr
    WORKER_ICONS = icons
    WORKER_PADDING = padding
    WORKER_PROFILING = profiling


def process_blob_worker(blob: Blob) -> dict[str, Any]:
    """Process one blob in a worker process."""

    if WORKER_BASE_BGR is None or WORKER_ICONS is None or WORKER_PADDING is None:
        raise RuntimeError("Worker context was not initialized")
    crop_start = time.perf_counter()
    crop = crop_blob(WORKER_BASE_BGR, blob, WORKER_PADDING)
    crop_seconds = time.perf_counter() - crop_start
    result = detect_blob(blob, crop, WORKER_ICONS, profiling=WORKER_PROFILING)
    if WORKER_PROFILING:
        profile = result.setdefault("profile", {})
        profile["crop_seconds"] = rounded_seconds(crop_seconds)
        profile["total_with_crop_seconds"] = rounded_seconds(
            float(profile.get("total_seconds", 0.0)) + crop_seconds
        )
    return result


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
        "orange": (0, 165, 255),
    }
    color = np.array(color_by_team.get(detection.get("team"), (0, 0, 255)), dtype=np.float32)
    roi = out[y0:y1, x0:x1].astype(np.float32)
    roi[:, :, :] = roi * (1.0 - border_alpha[:, :, None]) + color.reshape(1, 1, 3) * border_alpha[:, :, None]
    out[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(np.uint8)


def blob_label(blob: dict[str, Any]) -> str:
    """Build a compact blob label with detected team/family counts."""

    if not blob["detections"]:
        return f"B{blob['blob_id']}"

    counts: dict[tuple[str, str], int] = {}
    for detection in blob["detections"]:
        team = detection.get("team")
        family = detection.get("family") or icon_family(str(detection.get("template", "")))
        counts[(str(team), str(family))] = counts.get((str(team), str(family)), 0) + 1

    parts = [f"B{blob['blob_id']}"]
    label_order = [
        ("colonial", "triangle", "CV"),
        ("colonial", "dot", "C"),
        ("colonial", "shield", "CS"),
        ("colonial", "diamond", "CD"),
        ("colonial", "medical", "CM"),
        ("colonial", "square", "CSq"),
        ("warden", "triangle", "WV"),
        ("warden", "dot", "W"),
        ("warden", "shield", "WS"),
        ("warden", "diamond", "WD"),
        ("warden", "medical", "WM"),
        ("warden", "square", "WSq"),
        ("orange", "shield", "OS"),
        ("orange", "diamond", "OD"),
        ("orange", "medical", "OM"),
    ]
    for team, family, prefix in label_order:
        count = counts.get((team, family), 0)
        if count:
            parts.append(f"{prefix}{count}")
    return " ".join(parts)


def blob_label_color(blob: dict[str, Any]) -> tuple[int, int, int]:
    """Use team color for labels when every detection belongs to one team."""

    teams = {
        detection.get("team")
        for detection in blob["detections"]
        if detection.get("team") in {"colonial", "warden", "orange"}
    }
    if teams == {"colonial"}:
        return (0, 255, 0)
    if teams == {"warden"}:
        return (255, 0, 0)
    if teams == {"orange"}:
        return (0, 165, 255)
    return (0, 255, 255)


def draw_annotations(
    base_bgr: np.ndarray,
    blobs: list[dict[str, Any]],
    icons: list[detector.IconTemplate],
    blob_mask: np.ndarray,
    hud_mask: np.ndarray,
    removed_foreground_mask: np.ndarray,
) -> np.ndarray:
    """Overlay masks, blob labels, and detected template borders."""

    clean_blob_mask = blob_mask & ~hud_mask
    background_mask = ~clean_blob_mask & ~hud_mask
    out = overlay_mask(base_bgr, background_mask, (0, 0, 0), 0.45)
    out = overlay_mask(out, removed_foreground_mask & background_mask, (0, 0, 0), 0.35)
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


PROFILE_PHASE_KEYS = (
    "crop_seconds",
    "input_prepare_seconds",
    "build_maps_seconds",
    "center_mask_seconds",
    "top_gate_seconds",
    "candidate_generation_seconds",
    "candidate_final_sort_seconds",
    "beam_search_seconds",
    "detection_output_seconds",
    "result_setup_seconds",
)


def build_profiling_summary(
    blob_results: list[dict[str, Any]],
    icon_count: int,
    worker_count: int,
    detection_wall_seconds: float,
    status_logging_seconds: float,
    render_seconds: float,
    write_image_seconds: float,
) -> dict[str, Any]:
    """Build aggregate timing and candidate-count diagnostics from per-blob profiles."""

    profiles = [result.get("profile") for result in blob_results if result.get("profile")]
    phase_totals = {key: 0.0 for key in PROFILE_PHASE_KEYS}
    icon_totals: dict[str, dict[str, Any]] = {}
    top_blobs: list[dict[str, Any]] = []
    for result, profile in zip([r for r in blob_results if r.get("profile")], profiles):
        for key in PROFILE_PHASE_KEYS:
            phase_totals[key] += float(profile.get(key, 0.0))
        total_seconds = float(profile.get("total_with_crop_seconds", profile.get("total_seconds", 0.0)))
        top_phase = max(
            PROFILE_PHASE_KEYS,
            key=lambda phase: float(profile.get(phase, 0.0)),
        )
        top_blobs.append(
            {
                "blob_id": int(result["blob_id"]),
                "status": result.get("status"),
                "area": int(result.get("area", 0)),
                "crop_pixels": int(profile.get("crop_pixels", 0)),
                "candidate_count": int(result.get("candidate_count", 0)),
                "searched_candidate_count": int(result.get("searched_candidate_count", 0)),
                "detection_count": len(result.get("detections", [])),
                "total_seconds": rounded_seconds(total_seconds),
                "top_phase": top_phase,
                "top_phase_seconds": rounded_seconds(float(profile.get(top_phase, 0.0))),
                "phases": {
                    key: rounded_seconds(float(profile.get(key, 0.0)))
                    for key in PROFILE_PHASE_KEYS
                    if float(profile.get(key, 0.0)) > 0.0
                },
            }
        )
        for icon_profile in profile.get("candidate_icons", []):
            icon_name = str(icon_profile.get("icon"))
            aggregate = icon_totals.setdefault(
                icon_name,
                {
                    "icon": icon_name,
                    "family": icon_profile.get("family"),
                    "seconds": 0.0,
                    "scan_seconds": 0.0,
                    "rank_nms_seconds": 0.0,
                    "positive_candidates": 0,
                    "candidates_after_nms": 0,
                    "candidates_kept": 0,
                    "centers_checked": 0,
                    "placements": 0,
                    "scanned_blobs": 0,
                    "skipped_blobs": 0,
                },
            )
            aggregate["seconds"] += float(icon_profile.get("seconds", 0.0))
            aggregate["scan_seconds"] += float(icon_profile.get("scan_seconds", 0.0))
            aggregate["rank_nms_seconds"] += float(icon_profile.get("rank_nms_seconds", 0.0))
            aggregate["positive_candidates"] += int(icon_profile.get("positive_candidates", 0))
            aggregate["candidates_after_nms"] += int(icon_profile.get("candidates_after_nms", 0))
            aggregate["candidates_kept"] += int(icon_profile.get("candidates_kept", 0))
            aggregate["centers_checked"] += int(icon_profile.get("centers_checked", 0))
            aggregate["placements"] += int(icon_profile.get("placements", 0))
            if icon_profile.get("skipped"):
                aggregate["skipped_blobs"] += 1
            else:
                aggregate["scanned_blobs"] += 1

    for aggregate in icon_totals.values():
        for key in ("seconds", "scan_seconds", "rank_nms_seconds"):
            aggregate[key] = rounded_seconds(float(aggregate[key]))

    top_blobs.sort(key=lambda item: float(item["total_seconds"]), reverse=True)
    phase_totals = {
        key: rounded_seconds(value)
        for key, value in sorted(phase_totals.items(), key=lambda item: item[1], reverse=True)
        if value > 0.0
    }
    icon_summary = sorted(icon_totals.values(), key=lambda item: float(item["seconds"]), reverse=True)
    return {
        "enabled": True,
        "icon_count": icon_count,
        "worker_count": worker_count,
        "profiled_blob_count": len(profiles),
        "detection_wall_seconds": rounded_seconds(detection_wall_seconds),
        "status_logging_seconds": rounded_seconds(status_logging_seconds),
        "render_seconds": rounded_seconds(render_seconds),
        "write_image_seconds": rounded_seconds(write_image_seconds),
        "phase_totals_worker_seconds": phase_totals,
        "top_blob_offenders": top_blobs[:10],
        "icon_candidate_generation": icon_summary,
    }


def print_profiling_summary(summary: dict[str, Any]) -> None:
    """Print a compact profiling summary to the terminal/log."""

    print("Profiling summary:", flush=True)
    print(
        f"  wall={summary['detection_wall_seconds']:.3f}s "
        f"status_logging={summary['status_logging_seconds']:.3f}s "
        f"render={summary['render_seconds']:.3f}s "
        f"write_image={summary['write_image_seconds']:.3f}s",
        flush=True,
    )
    print("  phase totals, summed worker seconds:", flush=True)
    for phase, seconds in summary["phase_totals_worker_seconds"].items():
        print(f"    {phase}: {seconds:.3f}s", flush=True)
    print("  slowest blobs:", flush=True)
    for item in summary["top_blob_offenders"][:10]:
        print(
            f"    B{item['blob_id']}: {item['total_seconds']:.3f}s "
            f"phase={item['top_phase']}:{item['top_phase_seconds']:.3f}s "
            f"candidates={item['candidate_count']} searched={item['searched_candidate_count']} "
            f"detections={item['detection_count']} area={item['area']} status={item['status']}",
            flush=True,
        )
    print("  candidate generation by icon:", flush=True)
    for item in summary["icon_candidate_generation"][:12]:
        print(
            f"    {item['icon']}: {item['seconds']:.3f}s "
            f"scanned_blobs={item['scanned_blobs']} skipped_blobs={item['skipped_blobs']} "
            f"positive={item['positive_candidates']} kept={item['candidates_kept']}",
            flush=True,
        )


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
    parser.add_argument(
        "--removed-foreground-mask",
        type=Path,
        help=(
            "Removed-foreground debug mask path. Defaults to '<input_stem>_removed_foreground_mask.png' "
            "when present; gray pixels are darkened in the annotated output image."
        ),
    )
    parser.add_argument(
        "--no-detection",
        action="store_true",
        help="Only render the mask/blob/HUD debug overlay; skip template matching.",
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
        "--show-failed-candidate-slot-races",
        action="store_true",
        help=(
            "With --diagnose, print replacement races between the final failed candidate and each accepted pick, "
            "plus the best next continuation after each replacement."
        ),
    )
    parser.add_argument(
        "--show-insertion-races",
        action="store_true",
        help=(
            "With --diagnose, print every possible insertion slot for each accepted discovery, including total "
            "net gain after suffix picks are rescored."
        ),
    )
    parser.add_argument(
        "--show-insertion-suffix-rescore",
        action="store_true",
        help=(
            "With --diagnose, include before/after marginal score terms for suffix picks damaged or helped by "
            "each insertion-race alternative. Implies --show-insertion-races."
        ),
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
        "--profiling",
        action="store_true",
        help="Record per-blob and per-phase timing data and print a profiling summary.",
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
    removed_foreground_mask_path = (
        args.removed_foreground_mask
        if args.removed_foreground_mask is not None
        else default_removed_foreground_mask_path(input_path)
    )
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

    if args.no_detection and args.diagnose:
        raise ValueError("--no-detection cannot be combined with --diagnose")

    if args.reprocess_map_icons and not args.no_detection:
        from process_map_icons import process_map_icons

        process_map_icons()
    if args.max_verbose:
        args.verbose = True
    if args.show_failed_candidate_slot_races:
        args.show_failed_candidate_score = True
    if args.show_insertion_suffix_rescore:
        args.show_insertion_races = True

    base_bgr = load_observed_u8(input_path)
    icon_mask, used_mask_path = load_icon_mask(icon_mask_path, base_bgr.shape[:2])
    hud_mask, used_hud_mask_path = load_optional_mask(hud_mask_path, base_bgr.shape[:2])
    removed_foreground_mask, used_removed_foreground_mask_path = load_removed_foreground_mask(
        removed_foreground_mask_path,
        base_bgr.shape[:2],
    )
    icon_mask &= ~hud_mask
    removed_foreground_mask &= ~hud_mask & ~icon_mask
    blobs = label_blobs(icon_mask, args.blob_id)

    if args.no_detection:
        blob_results = [no_detection_blob_result(blob) for blob in blobs]
        payload = {
            "input": str(input_path),
            "icon_mask": used_mask_path,
            "hud_mask": used_hud_mask_path,
            "removed_foreground_mask": used_removed_foreground_mask_path,
            "connectivity": 4,
            "blob_id_filter": args.blob_id,
            "output_label": output_label,
            "no_detection": True,
            "workers": 0,
            "blob_count": len(blob_results),
            "detection_count": 0,
            "detections": [],
            "blobs": blob_results,
        }
        write_json(output_json_path, payload)

        annotated = draw_annotations(base_bgr, blob_results, [], icon_mask, hud_mask, removed_foreground_mask)
        output_image_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_image_path), annotated)

        print(f"Wrote: {output_json_path}")
        print(f"Wrote: {output_image_path}")
        print(f"Rendered blobs without detection: {len(blob_results)}")
        return

    icons = detector.load_processed_icon_templates()
    padding = max_template_padding(icons)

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
            show_failed_candidate_slot_races=args.show_failed_candidate_slot_races,
            show_insertion_races=args.show_insertion_races,
            show_insertion_suffix_rescore=args.show_insertion_suffix_rescore,
        )
        payload = {
            "input": str(input_path),
            "icon_mask": used_mask_path,
            "hud_mask": used_hud_mask_path,
            "removed_foreground_mask": used_removed_foreground_mask_path,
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
    scheduled_blobs = sorted(blobs, key=lambda item: item.area, reverse=True)
    detection_start = time.perf_counter()
    status_logging_seconds = 0.0
    if worker_count == 1 or len(scheduled_blobs) <= 1:
        blob_results = []
        for index, blob in enumerate(scheduled_blobs, start=1):
            log_start = time.perf_counter()
            print(
                f"Blob {blob.blob_id} ({index}/{len(scheduled_blobs)}): bbox=({blob.x},{blob.y},{blob.w},{blob.h}) area={blob.area}",
                flush=True,
            )
            status_logging_seconds += time.perf_counter() - log_start
            crop_start = time.perf_counter()
            crop = crop_blob(base_bgr, blob, padding)
            crop_seconds = time.perf_counter() - crop_start
            result = detect_blob(blob, crop, icons, profiling=args.profiling)
            if args.profiling:
                profile = result.setdefault("profile", {})
                profile["crop_seconds"] = rounded_seconds(crop_seconds)
                profile["total_with_crop_seconds"] = rounded_seconds(
                    float(profile.get("total_seconds", 0.0)) + crop_seconds
                )
            blob_results.append(result)
            log_start = time.perf_counter()
            print(f"  {result['status']}: {len(result['detections'])} detections", flush=True)
            status_logging_seconds += time.perf_counter() - log_start
    else:
        log_start = time.perf_counter()
        print(f"Processing {len(scheduled_blobs)} blobs with {worker_count} workers", flush=True)
        status_logging_seconds += time.perf_counter() - log_start
        blob_results = []
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=init_worker,
            initargs=(base_bgr, icons, padding, args.profiling),
        ) as executor:
            future_to_blob = {executor.submit(process_blob_worker, blob): blob for blob in scheduled_blobs}
            for completed, future in enumerate(as_completed(future_to_blob), start=1):
                blob = future_to_blob[future]
                result = future.result()
                blob_results.append(result)
                log_start = time.perf_counter()
                print(
                    f"Blob {blob.blob_id} ({completed}/{len(scheduled_blobs)}): {result['status']}: {len(result['detections'])} detections",
                    flush=True,
                )
                status_logging_seconds += time.perf_counter() - log_start
    blob_results.sort(key=lambda item: int(item["blob_id"]))
    detection_wall_seconds = time.perf_counter() - detection_start

    all_detections: list[dict[str, Any]] = []
    for result in blob_results:
        all_detections.extend(result["detections"])

    render_start = time.perf_counter()
    annotated = draw_annotations(base_bgr, blob_results, icons, icon_mask, hud_mask, removed_foreground_mask)
    render_seconds = time.perf_counter() - render_start
    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    write_image_start = time.perf_counter()
    cv2.imwrite(str(output_image_path), annotated)
    write_image_seconds = time.perf_counter() - write_image_start

    payload = {
        "input": str(input_path),
        "icon_mask": used_mask_path,
        "hud_mask": used_hud_mask_path,
        "removed_foreground_mask": used_removed_foreground_mask_path,
        "connectivity": 4,
        "blob_id_filter": args.blob_id,
        "output_label": output_label,
        "workers": worker_count,
        "blob_count": len(blob_results),
        "detection_count": len(all_detections),
        "detections": all_detections,
        "blobs": blob_results,
    }
    profiling_summary: dict[str, Any] | None = None
    if args.profiling:
        profiling_summary = build_profiling_summary(
            blob_results,
            icon_count=len(icons),
            worker_count=worker_count,
            detection_wall_seconds=detection_wall_seconds,
            status_logging_seconds=status_logging_seconds,
            render_seconds=render_seconds,
            write_image_seconds=write_image_seconds,
        )
        payload["profiling"] = profiling_summary
    write_json_start = time.perf_counter()
    write_json(output_json_path, payload)
    write_json_seconds = time.perf_counter() - write_json_start
    if profiling_summary is not None:
        print_profiling_summary(profiling_summary)
        print(f"  write_json={write_json_seconds:.3f}s", flush=True)

    print(f"Wrote: {output_json_path}")
    print(f"Wrote: {output_image_path}")
    print(f"Detected centers: {len(all_detections)}")


if __name__ == "__main__":
    detector.CANDIDATES = []
    main()
