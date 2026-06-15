from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent
KNOWN_ICONS_ROOT = ROOT / "known_icons"
BACKGROUNDS_ROOT = ROOT / "backgrounds"
SEAT_MAP_ROOT = REPO_ROOT / "extracted-seat-maps"
OUTPUT_ROOT = ROOT / "sample_outputs"

DEFAULT_WIDTH = 3840
DEFAULT_HEIGHT = 2160
ICON_SCALE = 1.10
BACKGROUND_SCALE = 20.0
SCREEN_PIXELS_PER_METER = 56.32
SEATMAP_UNITS_PER_METER = 500.0
SEATMAP_PIXELS_PER_UNIT = SCREEN_PIXELS_PER_METER / SEATMAP_UNITS_PER_METER
CREW_ICON_LOCAL_OFFSET_PX = (3.7335, -2.9735)
SEATMAP_DEBUG_OFFSET_Y = 50.0
VEHICLE_DEBUG_ARROW_LENGTH = 36.0
FULL_SIZE_VEHICLE_COUNT_RANGE = (10, 20)
MIN_ICON_CENTER_DISTANCE = 4.0
ALPHA_CROP_THRESHOLD = 0
DOT_ICON_WEIGHT = 6.0
TRIANGLE_ICON_WEIGHT = 3.0
DEFAULT_ICON_WEIGHT = 1.0
DRIVER_OCCUPANCY_PROBABILITY = 0.80
WEAPON_OCCUPANCY_PROBABILITY = 0.60
PASSENGER_OCCUPANCY_PROBABILITY = 0.20
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@dataclass(frozen=True)
class IconAsset:
    label: str
    team: str
    path: Path
    image_bgra: np.ndarray
    full_scaled_width: int
    full_scaled_height: int
    crop_left: int
    crop_top: int
    anchor_x: float
    anchor_y: float

    @property
    def width(self) -> int:
        return int(self.image_bgra.shape[1])

    @property
    def height(self) -> int:
        return int(self.image_bgra.shape[0])


@dataclass
class PlannedIcon:
    label: str
    team: str
    icon_file: str
    source_path: str
    center_x: float
    center_y: float
    width: int
    height: int
    full_scaled_width: int
    full_scaled_height: int
    crop_left: int
    crop_top: int
    anchor_x: float
    anchor_y: float
    cluster_id: int
    cluster_dominant_team: str
    draw_order: int = 0
    metadata: dict[str, object] | None = None


@dataclass(frozen=True)
class SeatMapSeat:
    component: str
    seat_index: int
    role: str
    is_gunner: bool
    side: str | None
    direction: str | None
    trigger: str | None
    exit: str | None
    x_cm: float
    y_cm: float
    z_cm: float | None


@dataclass(frozen=True)
class SeatMap:
    target: str
    display_name: str
    code_name: str | None
    category: str
    path: Path
    seats: tuple[SeatMapSeat, ...]


def icon_label_from_path(path: Path) -> str:
    label = path.stem
    if label.endswith("-act"):
        label = label[: -len("-act")]
    return label


def read_bgra(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    if image.ndim != 3:
        raise ValueError(f"Expected a color image: {path}")
    if image.shape[2] == 4:
        return image
    if image.shape[2] == 3:
        alpha = np.full(image.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([image, alpha], axis=2)
    raise ValueError(f"Expected 3 or 4 image channels: {path}")


def scale_icon(image_bgra: np.ndarray, scale: float) -> np.ndarray:
    height, width = image_bgra.shape[:2]
    scaled_width = max(1, int(round(width * scale)))
    scaled_height = max(1, int(round(height * scale)))
    return cv2.resize(
        image_bgra,
        (scaled_width, scaled_height),
        interpolation=cv2.INTER_LINEAR,
    )


def crop_transparent_padding(image_bgra: np.ndarray) -> tuple[np.ndarray, int, int]:
    alpha = image_bgra[:, :, 3]
    ys, xs = np.where(alpha > ALPHA_CROP_THRESHOLD)
    if xs.size == 0 or ys.size == 0:
        return image_bgra, 0, 0
    left = int(xs.min())
    right = int(xs.max()) + 1
    top = int(ys.min())
    bottom = int(ys.max()) + 1
    return image_bgra[top:bottom, left:right].copy(), left, top


def load_icon_assets(icon_root: Path, scale: float) -> list[IconAsset]:
    assets: list[IconAsset] = []
    for path in sorted(icon_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = icon_label_from_path(path)
        if not (label.startswith("C-") or label.startswith("W-")):
            continue

        scaled = scale_icon(read_bgra(path), scale)
        full_scaled_height, full_scaled_width = scaled.shape[:2]
        cropped, crop_left, crop_top = crop_transparent_padding(scaled)
        anchor_x = full_scaled_width / 2.0 - crop_left
        anchor_y = full_scaled_height / 2.0 - crop_top
        assets.append(
            IconAsset(
                label=label,
                team=label[0],
                path=path,
                image_bgra=cropped,
                full_scaled_width=full_scaled_width,
                full_scaled_height=full_scaled_height,
                crop_left=crop_left,
                crop_top=crop_top,
                anchor_x=anchor_x,
                anchor_y=anchor_y,
            )
        )
    if not assets:
        raise ValueError(f"No supported icon images found under {icon_root}")
    return assets


def load_background_paths(background_root: Path) -> list[Path]:
    paths = [
        path
        for path in sorted(background_root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    if not paths:
        raise ValueError(f"No background images found under {background_root}")
    return paths


def path_for_json(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def optional_string(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


def numeric_or_none(value: object) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    return None


def load_seat_maps(seatmap_root: Path) -> list[SeatMap]:
    seat_maps: list[SeatMap] = []
    for path in sorted(seatmap_root.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        seats: list[SeatMapSeat] = []
        for raw_seat in payload.get("seats", []):
            if not isinstance(raw_seat, dict):
                continue
            location = raw_seat.get("relative_location", {})
            if not isinstance(location, dict):
                continue
            x_cm = numeric_or_none(location.get("x"))
            y_cm = numeric_or_none(location.get("y"))
            if x_cm is None or y_cm is None:
                continue
            seats.append(
                SeatMapSeat(
                    component=str(raw_seat.get("component", "")),
                    seat_index=int(raw_seat.get("seat_index", len(seats) + 1)),
                    role=str(raw_seat.get("role", "")),
                    is_gunner=bool(raw_seat.get("is_gunner", False)),
                    side=optional_string(raw_seat.get("side")),
                    direction=optional_string(raw_seat.get("direction")),
                    trigger=optional_string(raw_seat.get("trigger")),
                    exit=optional_string(raw_seat.get("exit")),
                    x_cm=x_cm,
                    y_cm=y_cm,
                    z_cm=numeric_or_none(location.get("z")),
                )
            )
        if not seats:
            continue
        seat_maps.append(
            SeatMap(
                target=str(payload.get("target", path.stem)),
                display_name=str(payload.get("display_name", path.stem)),
                code_name=optional_string(payload.get("code_name")),
                category=path.parent.name,
                path=path,
                seats=tuple(sorted(seats, key=lambda seat: (seat.seat_index, seat.component))),
            )
        )
    if not seat_maps:
        raise ValueError(f"No seatmap JSON files with seats found under {seatmap_root}")
    return seat_maps


def is_driver_seat(seat: SeatMapSeat) -> bool:
    role = seat.role.lower()
    component = seat.component.lower()
    return role == "driver" or component.startswith("driverseat")


def is_weapon_seat(seat: SeatMapSeat) -> bool:
    if seat.is_gunner:
        return True
    searchable = " ".join(
        value.lower()
        for value in (seat.role, seat.component, seat.trigger or "", seat.exit or "")
        if value
    )
    return any(token in searchable for token in ("gunner", "weapon", "armament"))


def seat_occupancy_probability(seat: SeatMapSeat) -> float:
    if is_driver_seat(seat):
        return DRIVER_OCCUPANCY_PROBABILITY
    if is_weapon_seat(seat):
        return WEAPON_OCCUPANCY_PROBABILITY
    return PASSENGER_OCCUPANCY_PROBABILITY


def choose_occupied_seats(seat_map: SeatMap, rng: random.Random) -> set[int]:
    occupied: set[int] = set()
    for seat in seat_map.seats:
        if rng.random() < seat_occupancy_probability(seat):
            occupied.add(seat.seat_index)
    return occupied


def icon_choice_weight(icon: IconAsset) -> float:
    icon_type = icon.label.split("-", 1)[1].lower()
    if icon_type == "dot":
        return DOT_ICON_WEIGHT
    if icon_type == "triang":
        return TRIANGLE_ICON_WEIGHT
    return DEFAULT_ICON_WEIGHT


def bgra_to_bgr(image_bgra: np.ndarray) -> np.ndarray:
    bgr = image_bgra[:, :, :3].astype(np.float32)
    alpha = image_bgra[:, :, 3:4].astype(np.float32) / 255.0
    opaque = alpha[:, :, 0] > 0.5
    if np.any(opaque):
        matte = bgr[opaque].mean(axis=0)
    else:
        matte = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    composited = bgr * alpha + matte.reshape(1, 1, 3) * (1.0 - alpha)
    return np.clip(composited, 0, 255).astype(np.uint8)


def centered_hex_x_bounds_at_y(y: float, width: int, height: int) -> tuple[float, float]:
    """Return the horizontal bounds of the centered point-left/right hexagon."""
    l_side = width / 2.0
    h_tri = height / 2.0
    center_x = width / 2.0
    center_y = height / 2.0
    dy = abs(y - center_y)
    if dy > h_tri:
        return math.inf, -math.inf
    half_width = l_side - dy * (l_side / (2.0 * h_tri))
    return center_x - half_width, center_x + half_width


def choose_hex_safe_crop_origin(
    background_width: int,
    background_height: int,
    crop_width: int,
    crop_height: int,
    rng: random.Random,
) -> tuple[int, int]:
    if crop_width > background_width or crop_height > background_height:
        raise ValueError(
            "The requested output is too large for one 20x-scaled region hex: "
            f"source crop {crop_width}x{crop_height}, background {background_width}x{background_height}"
        )

    valid_rows: list[tuple[int, int, int]] = []
    for y in range(0, background_height - crop_height + 1):
        top_y = float(y)
        bottom_y = float(y + crop_height - 1)
        top_min_x, top_max_x = centered_hex_x_bounds_at_y(top_y, background_width, background_height)
        bottom_min_x, bottom_max_x = centered_hex_x_bounds_at_y(bottom_y, background_width, background_height)

        min_left = max(0, math.ceil(max(top_min_x, bottom_min_x)))
        max_left = min(
            background_width - crop_width,
            math.floor(min(top_max_x, bottom_max_x) - (crop_width - 1)),
        )
        if min_left <= max_left:
            valid_rows.append((y, min_left, max_left))

    if not valid_rows:
        raise ValueError(
            "The requested output cannot fit inside the centered region hex: "
            f"source crop {crop_width}x{crop_height}, background {background_width}x{background_height}"
        )

    y, min_x, max_x = rng.choice(valid_rows)
    return rng.randint(min_x, max_x), y


def centered_hex_vertices(width: int, height: int) -> list[dict[str, float]]:
    l_side = width / 2.0
    h_tri = height / 2.0
    center_x = width / 2.0
    center_y = height / 2.0
    return [
        {"x": center_x - l_side, "y": center_y},
        {"x": center_x - l_side / 2.0, "y": center_y - h_tri},
        {"x": center_x + l_side / 2.0, "y": center_y - h_tri},
        {"x": center_x + l_side, "y": center_y},
        {"x": center_x + l_side / 2.0, "y": center_y + h_tri},
        {"x": center_x - l_side / 2.0, "y": center_y + h_tri},
    ]


def random_scaled_background_crop(
    background_bgr: np.ndarray,
    width: int,
    height: int,
    scale: float,
    rng: random.Random,
) -> tuple[np.ndarray, dict]:
    """Return a crop from a virtually scaled background without materializing it."""
    if scale <= 0:
        raise ValueError("Background scale must be positive")

    bg_height, bg_width = background_bgr.shape[:2]
    source_width = max(1, int(math.ceil(width / scale)))
    source_height = max(1, int(math.ceil(height / scale)))
    start_x, start_y = choose_hex_safe_crop_origin(
        bg_width,
        bg_height,
        source_width,
        source_height,
        rng,
    )
    source_crop = background_bgr[start_y : start_y + source_height, start_x : start_x + source_width]
    canvas = cv2.resize(source_crop, (width, height), interpolation=cv2.INTER_CUBIC)
    metadata = {
        "scale": scale,
        "source_crop_inside_region_hex": True,
        "source_crop": {
            "x": start_x,
            "y": start_y,
            "width": source_width,
            "height": source_height,
        },
        "region_hex": {
            "width": bg_width,
            "height": bg_height,
            "L": bg_width / 2.0,
            "H": bg_height / 2.0,
            "vertices": centered_hex_vertices(bg_width, bg_height),
        },
    }
    return canvas, metadata


def choose_cluster_size(rng: random.Random) -> int:
    roll = rng.random()
    if roll < 0.34:
        return 1
    if roll < 0.86:
        return rng.randint(2, 6)
    if roll < 0.98:
        return rng.randint(7, 15)
    return rng.randint(16, 32)


def choose_cluster_radius(cluster_size: int, rng: random.Random) -> float:
    if cluster_size <= 1:
        return 0.0
    if cluster_size <= 6:
        return rng.uniform(14.0, 44.0)
    if cluster_size <= 15:
        return rng.uniform(36.0, 86.0)
    return rng.uniform(58.0, 128.0)


def icon_bounds(center_x: float, center_y: float, icon: IconAsset) -> tuple[int, int, int, int]:
    left = int(round(center_x - icon.anchor_x))
    top = int(round(center_y - icon.anchor_y))
    return left, top, left + icon.width, top + icon.height


def icon_is_visible(center_x: float, center_y: float, icon: IconAsset, width: int, height: int) -> bool:
    left, top, right, bottom = icon_bounds(center_x, center_y, icon)
    return left < width and top < height and right > 0 and bottom > 0


def center_is_far_enough(
    center_x: float,
    center_y: float,
    planned: Sequence[tuple[PlannedIcon, IconAsset]],
) -> bool:
    min_distance_sq = MIN_ICON_CENTER_DISTANCE * MIN_ICON_CENTER_DISTANCE
    for previous, _icon in planned:
        dx = center_x - previous.center_x
        dy = center_y - previous.center_y
        if dx * dx + dy * dy < min_distance_sq:
            return False
    return True


def next_cluster_id(planned: Sequence[tuple[PlannedIcon, IconAsset]]) -> int:
    if not planned:
        return 0
    return max(planned_icon.cluster_id for planned_icon, _icon in planned) + 1


def assign_draw_order(planned: list[tuple[PlannedIcon, IconAsset]]) -> None:
    planned.sort(key=lambda item: (item[0].center_y, item[0].center_x, item[0].label))
    for draw_order, (planned_icon, _icon) in enumerate(planned):
        planned_icon.draw_order = draw_order


def rotated_screen_offset(local_screen_x: float, local_screen_y: float, rotation_degrees: float) -> tuple[float, float]:
    angle = math.radians(rotation_degrees)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return (
        local_screen_x * cos_a - local_screen_y * sin_a,
        local_screen_x * sin_a + local_screen_y * cos_a,
    )


def seat_screen_offset(seat: SeatMapSeat, rotation_degrees: float) -> tuple[float, float]:
    # Seatmap +X is vehicle-left and +Y is vehicle-front; screen +Y points down.
    local_screen_x = -seat.x_cm * SEATMAP_PIXELS_PER_UNIT
    local_screen_y = -seat.y_cm * SEATMAP_PIXELS_PER_UNIT
    return rotated_screen_offset(local_screen_x, local_screen_y, rotation_degrees)


def crew_icon_screen_offset(rotation_degrees: float) -> tuple[float, float]:
    return rotated_screen_offset(
        CREW_ICON_LOCAL_OFFSET_PX[0],
        CREW_ICON_LOCAL_OFFSET_PX[1],
        rotation_degrees,
    )


def add_offsets(left: tuple[float, float], right: tuple[float, float]) -> tuple[float, float]:
    return left[0] + right[0], left[1] + right[1]


def center_bounds_for_offsets(
    offsets: Sequence[tuple[float, float]],
    width: int,
    height: int,
) -> tuple[float, float, float, float] | None:
    min_center_x = max(-offset_x for offset_x, _offset_y in offsets)
    max_center_x = min(float(width - 1) - offset_x for offset_x, _offset_y in offsets)
    min_center_y = max(-offset_y for _offset_x, offset_y in offsets)
    max_center_y = min(float(height - 1) - offset_y for _offset_x, offset_y in offsets)
    if min_center_x > max_center_x or min_center_y > max_center_y:
        return None
    return min_center_x, max_center_x, min_center_y, max_center_y


def group_is_far_enough(
    centers: Sequence[tuple[float, float]],
    planned: Sequence[tuple[PlannedIcon, IconAsset]],
) -> bool:
    return all(center_is_far_enough(center_x, center_y, planned) for center_x, center_y in centers)


def planned_icon_from_asset(
    icon: IconAsset,
    center_x: float,
    center_y: float,
    cluster_id: int,
    cluster_dominant_team: str,
    metadata: dict[str, object] | None = None,
) -> PlannedIcon:
    return PlannedIcon(
        label=icon.label,
        team=icon.team,
        icon_file=icon.path.name,
        source_path=path_for_json(icon.path, ROOT),
        center_x=float(center_x),
        center_y=float(center_y),
        width=icon.width,
        height=icon.height,
        full_scaled_width=icon.full_scaled_width,
        full_scaled_height=icon.full_scaled_height,
        crop_left=icon.crop_left,
        crop_top=icon.crop_top,
        anchor_x=icon.anchor_x,
        anchor_y=icon.anchor_y,
        cluster_id=cluster_id,
        cluster_dominant_team=cluster_dominant_team,
        metadata=metadata,
    )


def seat_metadata(
    seat: SeatMapSeat,
    occupied: bool,
    offset_x: float,
    offset_y: float,
    crew_icon_offset_x: float,
    crew_icon_offset_y: float,
    center_x: float,
    center_y: float,
    icon_center_x: float,
    icon_center_y: float,
) -> dict[str, object]:
    return {
        "seat_index": seat.seat_index,
        "component": seat.component,
        "role": seat.role,
        "is_driver": is_driver_seat(seat),
        "is_weapon": is_weapon_seat(seat),
        "is_gunner": seat.is_gunner,
        "side": seat.side,
        "direction": seat.direction,
        "trigger": seat.trigger,
        "exit": seat.exit,
        "occupied": occupied,
        "occupancy_probability": seat_occupancy_probability(seat),
        "relative_offset_cm": {
            "x": round(seat.x_cm, 3),
            "y": round(seat.y_cm, 3),
            "z": None if seat.z_cm is None else round(seat.z_cm, 3),
        },
        "screen_offset_px": {
            "x": round(offset_x, 3),
            "y": round(offset_y, 3),
        },
        "crew_icon_screen_offset_px": {
            "x": round(crew_icon_offset_x, 3),
            "y": round(crew_icon_offset_y, 3),
        },
        "center": {
            "x": round(center_x, 3),
            "y": round(center_y, 3),
        },
        "icon_center": {
            "x": round(icon_center_x, 3),
            "y": round(icon_center_y, 3),
        },
    }


def plan_seatmap_vehicle_groups(
    icons_by_label: dict[str, IconAsset],
    seat_maps: Sequence[SeatMap],
    width: int,
    height: int,
    rng: random.Random,
    vehicle_count: int,
    start_cluster_id: int,
    existing_planned: Sequence[tuple[PlannedIcon, IconAsset]],
    forced_seat_map: SeatMap | None = None,
    forced_team: str | None = None,
    forced_rotation_degrees: float | None = None,
    forced_center: tuple[float, float] | None = None,
    force_all_seats_occupied: bool = False,
    forced_occupied_seats: set[int] | None = None,
) -> tuple[list[tuple[PlannedIcon, IconAsset]], list[dict[str, object]]]:
    vehicle_planned: list[tuple[PlannedIcon, IconAsset]] = []
    vehicle_groups: list[dict[str, object]] = []

    for vehicle_group_id in range(vehicle_count):
        placed = False
        for _attempt in range(600):
            seat_map = forced_seat_map or rng.choice(list(seat_maps))
            team = forced_team or rng.choice(["C", "W"])
            vehicle_icon = icons_by_label.get(f"{team}-triang")
            crew_icon = icons_by_label.get(f"{team}-dot")
            if vehicle_icon is None or crew_icon is None:
                raise ValueError("Expected C/W triang and dot icons in known_icons")

            if forced_occupied_seats is not None:
                occupied_seat_indexes = set(forced_occupied_seats)
            elif force_all_seats_occupied:
                occupied_seat_indexes = {seat.seat_index for seat in seat_map.seats}
            else:
                occupied_seat_indexes = choose_occupied_seats(seat_map, rng)
            rotation_degrees = (
                forced_rotation_degrees % 360.0
                if forced_rotation_degrees is not None
                else rng.uniform(0.0, 360.0)
            )
            seat_offsets = [
                (seat, *seat_screen_offset(seat, rotation_degrees))
                for seat in seat_map.seats
            ]
            crew_offset = crew_icon_screen_offset(rotation_degrees)
            active_offsets = [(0.0, 0.0)] + [
                add_offsets((offset_x, offset_y), crew_offset)
                for seat, offset_x, offset_y in seat_offsets
                if seat.seat_index in occupied_seat_indexes
            ]
            bounds = center_bounds_for_offsets(active_offsets, width, height)
            if bounds is None:
                continue

            min_center_x, max_center_x, min_center_y, max_center_y = bounds
            if forced_center is not None:
                center_x, center_y = forced_center
                if (
                    center_x < min_center_x
                    or center_x > max_center_x
                    or center_y < min_center_y
                    or center_y > max_center_y
                ):
                    continue
            else:
                center_x = rng.uniform(min_center_x, max_center_x)
                center_y = rng.uniform(min_center_y, max_center_y)
            active_centers = [
                (center_x + offset_x, center_y + offset_y)
                for offset_x, offset_y in active_offsets
            ]
            if not group_is_far_enough(active_centers, existing_planned):
                continue
            if not group_is_far_enough(active_centers, vehicle_planned):
                continue
            if not all(
                icon_is_visible(icon_center_x, icon_center_y, icon, width, height)
                for icon_center_x, icon_center_y, icon in [
                    (center_x, center_y, vehicle_icon),
                    *[
                        (
                            center_x + offset_x + crew_offset[0],
                            center_y + offset_y + crew_offset[1],
                            crew_icon,
                        )
                        for seat, offset_x, offset_y in seat_offsets
                        if seat.seat_index in occupied_seat_indexes
                    ],
                ]
            ):
                continue

            cluster_id = start_cluster_id + vehicle_group_id
            seatmap_path = path_for_json(seat_map.path, REPO_ROOT)
            common_metadata = {
                "vehicle_group_id": vehicle_group_id,
                "vehicle_group_team": team,
                "vehicle_group_rotation_degrees": round(rotation_degrees, 3),
                "vehicle_seatmap_path": seatmap_path,
                "vehicle_target": seat_map.target,
                "vehicle_display_name": seat_map.display_name,
                "vehicle_category": seat_map.category,
            }
            group_seats: list[dict[str, object]] = []
            for seat, offset_x, offset_y in seat_offsets:
                occupied = seat.seat_index in occupied_seat_indexes
                group_seats.append(
                    seat_metadata(
                        seat,
                        occupied,
                        offset_x,
                        offset_y,
                        crew_offset[0],
                        crew_offset[1],
                        center_x + offset_x,
                        center_y + offset_y,
                        center_x + offset_x + crew_offset[0],
                        center_y + offset_y + crew_offset[1],
                    )
                )

            vehicle_planned.append(
                (
                    planned_icon_from_asset(
                        vehicle_icon,
                        center_x,
                        center_y,
                        cluster_id,
                        team,
                        {**common_metadata, "vehicle_group_role": "vehicle"},
                    ),
                    vehicle_icon,
                )
            )
            for seat_row in group_seats:
                if not seat_row["occupied"]:
                    continue
                crew_center = seat_row["center"]
                if not isinstance(crew_center, dict):
                    continue
                icon_center = seat_row["icon_center"]
                if not isinstance(icon_center, dict):
                    continue
                vehicle_planned.append(
                    (
                        planned_icon_from_asset(
                            crew_icon,
                            float(icon_center["x"]),
                            float(icon_center["y"]),
                            cluster_id,
                            team,
                            {
                                **common_metadata,
                                "vehicle_group_role": "crew",
                                "seat": seat_row,
                            },
                        ),
                        crew_icon,
                    )
                )

            vehicle_groups.append(
                {
                    "id": vehicle_group_id,
                    "cluster_id": cluster_id,
                    "team": team,
                    "vehicle_icon": vehicle_icon.label,
                    "crew_icon": crew_icon.label,
                    "seatmap": {
                        "path": seatmap_path,
                        "target": seat_map.target,
                        "display_name": seat_map.display_name,
                        "code_name": seat_map.code_name,
                        "category": seat_map.category,
                    },
                    "center": {
                        "x": round(center_x, 3),
                        "y": round(center_y, 3),
                    },
                    "rotation_degrees": round(rotation_degrees, 3),
                    "seats": group_seats,
                }
            )
            placed = True
            break

        if not placed:
            raise ValueError(f"Could not place seatmap vehicle group {vehicle_group_id + 1}")

    return vehicle_planned, vehicle_groups


def plan_icons(
    icons_by_team: dict[str, list[IconAsset]],
    width: int,
    height: int,
    rng: random.Random,
) -> list[tuple[PlannedIcon, IconAsset]]:
    cluster_count = rng.choices([1, 2, 3, 4, 5, 6], weights=[1, 4, 5, 4, 2, 1], k=1)[0]
    planned: list[tuple[PlannedIcon, IconAsset]] = []

    for cluster_id in range(cluster_count):
        dominant_team = rng.choice(["C", "W"])
        cluster_size = choose_cluster_size(rng)
        radius = choose_cluster_radius(cluster_size, rng)
        center_x = rng.uniform(0.0, float(width - 1))
        center_y = rng.uniform(0.0, float(height - 1))

        for _ in range(cluster_size):
            team = dominant_team
            if rng.random() < 0.12:
                team = "W" if dominant_team == "C" else "C"

            icon = rng.choices(
                icons_by_team[team],
                weights=[icon_choice_weight(icon) for icon in icons_by_team[team]],
                k=1,
            )[0]
            placed = False
            icon_center_x = center_x
            icon_center_y = center_y
            for _attempt in range(80):
                if cluster_size == 1:
                    icon_center_x = center_x
                    icon_center_y = center_y
                else:
                    icon_center_x = rng.gauss(center_x, radius)
                    icon_center_y = rng.gauss(center_y, radius)

                # Centers stay in-image for detector labels. The cropped icon
                # bitmap can still hang over the image edge via its anchor.
                icon_center_x = min(max(icon_center_x, 0.0), float(width - 1))
                icon_center_y = min(max(icon_center_y, 0.0), float(height - 1))
                if not icon_is_visible(icon_center_x, icon_center_y, icon, width, height):
                    continue
                if not center_is_far_enough(icon_center_x, icon_center_y, planned):
                    continue
                placed = True
                break
            if not placed:
                continue

            planned.append(
                (
                    planned_icon_from_asset(
                        icon,
                        icon_center_x,
                        icon_center_y,
                        cluster_id,
                        dominant_team,
                    ),
                    icon,
                )
            )

    assign_draw_order(planned)
    return planned


def alpha_blend_icon(canvas_bgr: np.ndarray, icon: IconAsset, center_x: float, center_y: float) -> None:
    left, top, right, bottom = icon_bounds(center_x, center_y, icon)

    clip_left = max(left, 0)
    clip_top = max(top, 0)
    clip_right = min(right, canvas_bgr.shape[1])
    clip_bottom = min(bottom, canvas_bgr.shape[0])
    if clip_left >= clip_right or clip_top >= clip_bottom:
        return

    icon_left = clip_left - left
    icon_top = clip_top - top
    icon_right = icon_left + (clip_right - clip_left)
    icon_bottom = icon_top + (clip_bottom - clip_top)

    icon_crop = icon.image_bgra[icon_top:icon_bottom, icon_left:icon_right].astype(np.float32)
    alpha = icon_crop[:, :, 3:4] / 255.0
    foreground = icon_crop[:, :, :3]
    background = canvas_bgr[clip_top:clip_bottom, clip_left:clip_right].astype(np.float32)
    blended = foreground * alpha + background * (1.0 - alpha)
    canvas_bgr[clip_top:clip_bottom, clip_left:clip_right] = np.clip(blended, 0, 255).astype(np.uint8)


def vehicle_forward_vector(rotation_degrees: float) -> tuple[float, float]:
    angle = math.radians(rotation_degrees)
    return math.sin(angle), -math.cos(angle)


def draw_pixel_dot(canvas_bgr: np.ndarray, x: float, y: float, color_bgr: tuple[int, int, int]) -> None:
    px = int(round(x))
    py = int(round(y))
    if 0 <= px < canvas_bgr.shape[1] and 0 <= py < canvas_bgr.shape[0]:
        canvas_bgr[py, px] = color_bgr


def debug_label_text(text: str) -> str:
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def draw_label_box(canvas_bgr: np.ndarray, text: str, x: float, y: float) -> None:
    text = debug_label_text(text)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.38
    thickness = 1
    padding = 4
    text_size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
    box_width = text_size[0] + padding * 2
    box_height = text_size[1] + baseline + padding * 2

    left = int(round(x))
    top = int(round(y))
    left = max(0, min(left, max(0, canvas_bgr.shape[1] - box_width - 1)))
    top = max(0, min(top, max(0, canvas_bgr.shape[0] - box_height - 1)))
    right = left + box_width
    bottom = top + box_height

    cv2.rectangle(canvas_bgr, (left, top), (right, bottom), (245, 245, 245), thickness=-1)
    cv2.rectangle(canvas_bgr, (left, top), (right, bottom), (0, 0, 0), thickness=1)
    cv2.putText(
        canvas_bgr,
        text,
        (left + padding, top + padding + text_size[1]),
        font,
        font_scale,
        (0, 0, 0),
        thickness,
        lineType=cv2.LINE_AA,
    )


def seat_debug_color(seat: dict[str, object]) -> tuple[int, int, int]:
    if seat.get("is_driver"):
        return (0, 180, 0)
    if seat.get("is_weapon") or seat.get("is_gunner"):
        return (0, 0, 255)
    return (255, 0, 0)


def write_crew_vehicle_debug_view(
    path: Path,
    canvas_bgr: np.ndarray,
    vehicle_groups: Sequence[dict[str, object]],
) -> None:
    debug = canvas_bgr.copy()
    for group in vehicle_groups:
        center = group.get("center")
        if not isinstance(center, dict):
            continue
        center_x = float(center.get("x", 0.0))
        center_y = float(center.get("y", 0.0))
        rotation_degrees = float(group.get("rotation_degrees", 0.0))
        forward_x, forward_y = vehicle_forward_vector(rotation_degrees)
        arrow_tip = (
            int(round(center_x + forward_x * VEHICLE_DEBUG_ARROW_LENGTH)),
            int(round(center_y + forward_y * VEHICLE_DEBUG_ARROW_LENGTH)),
        )
        arrow_base = (int(round(center_x)), int(round(center_y)))
        cv2.arrowedLine(
            debug,
            arrow_base,
            arrow_tip,
            (0, 0, 0),
            thickness=1,
            line_type=cv2.LINE_AA,
            tipLength=0.35,
        )

        debug_center_x = center_x
        debug_center_y = center_y + SEATMAP_DEBUG_OFFSET_Y
        draw_pixel_dot(debug, debug_center_x, debug_center_y, (0, 0, 0))
        seats = group.get("seats", [])
        if isinstance(seats, list):
            for seat in seats:
                if not isinstance(seat, dict):
                    continue
                offset = seat.get("screen_offset_px")
                if not isinstance(offset, dict):
                    continue
                seat_x = debug_center_x + float(offset.get("x", 0.0))
                seat_y = debug_center_y + float(offset.get("y", 0.0))
                draw_pixel_dot(debug, seat_x, seat_y, seat_debug_color(seat))

        seatmap = group.get("seatmap")
        if isinstance(seatmap, dict):
            name = str(seatmap.get("display_name") or seatmap.get("target") or "vehicle")
        else:
            name = "vehicle"
        draw_label_box(debug, name, debug_center_x + 6.0, debug_center_y + 8.0)

    if not cv2.imwrite(str(path), debug):
        raise ValueError(f"Failed to write crew vehicle debug view: {path}")


def write_sample_json(
    path: Path,
    label: str,
    sample_index: int,
    image_name: str,
    width: int,
    height: int,
    background_path: Path,
    background_metadata: dict,
    planned_icons: Sequence[tuple[PlannedIcon, IconAsset]],
    vehicle_groups: Sequence[dict[str, object]],
    vehicle_group_generation: dict[str, object] | None,
    crew_vehicle_debug_image: str | None,
) -> None:
    icon_rows: list[dict[str, object]] = []
    for index, (planned_icon, _icon) in enumerate(planned_icons):
        row: dict[str, object] = {
            "id": index,
            "draw_order": planned_icon.draw_order,
            "label": planned_icon.label,
            "team": planned_icon.team,
            "icon_file": planned_icon.icon_file,
            "source_path": planned_icon.source_path,
            "center": {
                "x": round(planned_icon.center_x, 3),
                "y": round(planned_icon.center_y, 3),
            },
            "size": {
                "width": planned_icon.width,
                "height": planned_icon.height,
            },
            "full_scaled_size": {
                "width": planned_icon.full_scaled_width,
                "height": planned_icon.full_scaled_height,
            },
            "crop": {
                "left": planned_icon.crop_left,
                "top": planned_icon.crop_top,
            },
            "anchor": {
                "x": round(planned_icon.anchor_x, 3),
                "y": round(planned_icon.anchor_y, 3),
            },
            "cluster_id": planned_icon.cluster_id,
            "cluster_dominant_team": planned_icon.cluster_dominant_team,
        }
        if planned_icon.metadata:
            row.update(planned_icon.metadata)
        icon_rows.append(row)

    payload = {
        "version": 2,
        "label": label,
        "sample_index": sample_index,
        "image": image_name,
        "width": width,
        "height": height,
        "icon_scale": ICON_SCALE,
        "background": path_for_json(background_path, ROOT),
        "background_transform": background_metadata,
        "min_icon_center_distance": MIN_ICON_CENTER_DISTANCE,
        "icon_crop": "alpha_gt_0_after_scale",
        "draw_order": "top_to_bottom_left_to_right",
        "vehicle_group_generation": vehicle_group_generation,
        "crew_vehicle_debug_image": crew_vehicle_debug_image,
        "vehicle_groups": list(vehicle_groups),
        "icons": icon_rows,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def safe_output_dir(label: str) -> Path:
    label_parts = Path(label).parts
    if (
        not label
        or len(label_parts) != 1
        or any(part in {"", ".", ".."} for part in label_parts)
    ):
        raise ValueError("LABEL must be a simple folder name")
    output_dir = (OUTPUT_ROOT / label).resolve()
    output_root = OUTPUT_ROOT.resolve()
    if output_root not in output_dir.parents and output_dir != output_root:
        raise ValueError("LABEL must stay inside sample_outputs")
    return output_dir


def default_vehicle_count_range(width: int, height: int) -> tuple[int, int]:
    if width == DEFAULT_WIDTH and height == DEFAULT_HEIGHT:
        return FULL_SIZE_VEHICLE_COUNT_RANGE
    area_ratio = (width * height) / float(DEFAULT_WIDTH * DEFAULT_HEIGHT)
    min_count = max(1, int(round(FULL_SIZE_VEHICLE_COUNT_RANGE[0] * area_ratio)))
    max_count = max(min_count, int(round(FULL_SIZE_VEHICLE_COUNT_RANGE[1] * area_ratio)))
    return min_count, max_count


def parse_vehicle_count_range(value: str) -> tuple[int, int]:
    parts = value.split("-", 1)
    try:
        if len(parts) == 1:
            min_count = max_count = int(parts[0])
        else:
            min_count = int(parts[0])
            max_count = int(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected N or MIN-MAX") from exc
    if min_count < 0 or max_count < min_count:
        raise argparse.ArgumentTypeError("Vehicle count must be N or MIN-MAX with 0 <= MIN <= MAX")
    return min_count, max_count


def parse_xy(value: str) -> tuple[float, float]:
    parts = [part.strip() for part in value.split(",", 1)]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected X,Y")
    try:
        return float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected numeric X,Y") from exc


def parse_seat_indexes(value: str) -> set[int]:
    indexes: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            index = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("Expected comma-separated integer seat indexes") from exc
        if index < 1:
            raise argparse.ArgumentTypeError("Seat indexes must be positive")
        indexes.add(index)
    if not indexes:
        raise argparse.ArgumentTypeError("Expected at least one seat index")
    return indexes


def resolve_forced_seat_map(seat_maps: Sequence[SeatMap], query: str, seatmap_root: Path) -> SeatMap:
    query_path = Path(query)
    candidate_paths = [query_path]
    if not query_path.is_absolute():
        candidate_paths.append(seatmap_root / query_path)
        candidate_paths.append(REPO_ROOT / query_path)

    for candidate_path in candidate_paths:
        try:
            resolved = candidate_path.resolve()
        except OSError:
            continue
        for seat_map in seat_maps:
            if seat_map.path.resolve() == resolved:
                return seat_map

    query_lower = query.lower()
    matches = [
        seat_map
        for seat_map in seat_maps
        if query_lower in seat_map.path.stem.lower()
        or query_lower in seat_map.target.lower()
        or query_lower in seat_map.display_name.lower()
        or query_lower in path_for_json(seat_map.path, REPO_ROOT).lower()
    ]
    if not matches:
        raise ValueError(f"No seatmap matches {query!r}")
    if len(matches) > 1:
        names = ", ".join(path_for_json(seat_map.path, REPO_ROOT) for seat_map in matches[:8])
        suffix = "" if len(matches) <= 8 else f", ... ({len(matches)} total)"
        raise ValueError(f"Seatmap query {query!r} is ambiguous: {names}{suffix}")
    return matches[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate synthetic Foxhole intel icon screenshots for ML training.",
    )
    parser.add_argument("label", metavar="LABEL", help="Output folder name under sample_outputs.")
    parser.add_argument(
        "num_samples",
        metavar="NUM_SAMPLES",
        nargs="?",
        type=int,
        default=1,
        help="Number of samples to generate. Defaults to 1.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for repeatable samples.")
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH, help=argparse.SUPPRESS)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT, help=argparse.SUPPRESS)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output folder with the same LABEL.",
    )
    parser.add_argument(
        "--seatmap-root",
        type=Path,
        default=SEAT_MAP_ROOT,
        help="Folder containing extracted-seat-maps JSON files.",
    )
    parser.add_argument(
        "--vehicle-count",
        type=parse_vehicle_count_range,
        default=None,
        metavar="N|MIN-MAX",
        help="Seatmap vehicle groups per sample. Defaults to 10-20 at full size.",
    )
    parser.add_argument(
        "--no-seatmap-vehicles",
        action="store_true",
        help="Disable seatmap-backed vehicle group generation.",
    )
    parser.add_argument(
        "--crew-debug-view",
        "--vehicle-debug-view",
        dest="crew_debug_view",
        action="store_true",
        help="Write a crewed vehicle debug PNG with facing arrows and rotated seatmap centers.",
    )
    parser.add_argument(
        "--force-vehicle-seatmap",
        help="Force every generated seatmap vehicle to use a matching seatmap path, stem, target, or display name.",
    )
    parser.add_argument(
        "--force-vehicle-team",
        choices=["C", "W"],
        help="Force generated seatmap vehicles to one team. C is the green Colonial icon set.",
    )
    parser.add_argument(
        "--force-vehicle-rotation-degrees",
        type=float,
        help="Force vehicle rotation. 0 is north/up, 90 is east/right.",
    )
    parser.add_argument(
        "--force-vehicle-center",
        type=parse_xy,
        metavar="X,Y",
        help="Force the vehicle center in output image pixels.",
    )
    parser.add_argument(
        "--force-fully-crewed",
        action="store_true",
        help="Mark every seat in forced/generated seatmap vehicles as occupied.",
    )
    parser.add_argument(
        "--force-occupied-seats",
        type=parse_seat_indexes,
        metavar="N[,N...]",
        help="Mark only the listed seat indexes as occupied in forced/generated seatmap vehicles.",
    )
    parser.add_argument(
        "--no-random-icons",
        action="store_true",
        help="Do not add unrelated random icon clusters.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.num_samples < 1:
        raise SystemExit("NUM_SAMPLES must be at least 1")
    if args.width < 128 or args.height < 128:
        raise SystemExit("Output dimensions must be at least 128x128")
    if args.force_fully_crewed and args.force_occupied_seats is not None:
        raise SystemExit("--force-fully-crewed and --force-occupied-seats cannot be used together")

    rng = random.Random(args.seed)
    seatmap_root = args.seatmap_root
    if not seatmap_root.is_absolute():
        seatmap_root = REPO_ROOT / seatmap_root
    output_dir = safe_output_dir(args.label)
    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Output folder already exists: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)

    icon_assets = load_icon_assets(KNOWN_ICONS_ROOT, ICON_SCALE)
    icons_by_label = {icon.label: icon for icon in icon_assets}
    icons_by_team = {
        "C": [icon for icon in icon_assets if icon.team == "C"],
        "W": [icon for icon in icon_assets if icon.team == "W"],
    }
    if not icons_by_team["C"] or not icons_by_team["W"]:
        raise SystemExit("Expected both C-* and W-* icon images under known_icons")

    seat_maps: list[SeatMap] = []
    forced_seat_map: SeatMap | None = None
    vehicle_count_range = (0, 0)
    if not args.no_seatmap_vehicles:
        seat_maps = load_seat_maps(seatmap_root)
        if args.force_vehicle_seatmap:
            forced_seat_map = resolve_forced_seat_map(seat_maps, args.force_vehicle_seatmap, seatmap_root)
        if args.vehicle_count:
            vehicle_count_range = args.vehicle_count
        elif forced_seat_map is not None:
            vehicle_count_range = (1, 1)
        else:
            vehicle_count_range = default_vehicle_count_range(args.width, args.height)
        print(
            "Loaded "
            f"{len(seat_maps)} seatmap(s) from {seatmap_root}; "
            f"vehicle groups per sample: {vehicle_count_range[0]}-{vehicle_count_range[1]}"
        )
        if forced_seat_map is not None:
            print(f"Forced seatmap: {path_for_json(forced_seat_map.path, REPO_ROOT)}")

    background_paths = load_background_paths(BACKGROUNDS_ROOT)
    for sample_index in range(1, args.num_samples + 1):
        background_path = rng.choice(background_paths)
        background_bgr = bgra_to_bgr(read_bgra(background_path))
        canvas, background_metadata = random_scaled_background_crop(
            background_bgr,
            args.width,
            args.height,
            BACKGROUND_SCALE,
            rng,
        )
        planned_icons = [] if args.no_random_icons else plan_icons(icons_by_team, args.width, args.height, rng)
        vehicle_groups: list[dict[str, object]] = []
        vehicle_group_generation: dict[str, object] | None = None
        if seat_maps:
            vehicle_count = rng.randint(vehicle_count_range[0], vehicle_count_range[1])
            vehicle_planned, vehicle_groups = plan_seatmap_vehicle_groups(
                icons_by_label,
                seat_maps,
                args.width,
                args.height,
                rng,
                vehicle_count,
                next_cluster_id(planned_icons),
                planned_icons,
                forced_seat_map=forced_seat_map,
                forced_team=args.force_vehicle_team,
                forced_rotation_degrees=args.force_vehicle_rotation_degrees,
                forced_center=args.force_vehicle_center,
                force_all_seats_occupied=args.force_fully_crewed,
                forced_occupied_seats=args.force_occupied_seats,
            )
            planned_icons.extend(vehicle_planned)
            vehicle_group_generation = {
                "enabled": True,
                "seatmap_root": path_for_json(seatmap_root, REPO_ROOT),
                "seatmap_count": len(seat_maps),
                "pixels_per_meter": SCREEN_PIXELS_PER_METER,
                "seatmap_units_per_meter": SEATMAP_UNITS_PER_METER,
                "pixels_per_seatmap_unit": SEATMAP_PIXELS_PER_UNIT,
                "crew_icon_local_offset_px": {
                    "x": CREW_ICON_LOCAL_OFFSET_PX[0],
                    "y": CREW_ICON_LOCAL_OFFSET_PX[1],
                },
                "vehicle_count_requested": vehicle_count,
                "vehicle_count_placed": len(vehicle_groups),
                "full_size_vehicle_count_range": list(FULL_SIZE_VEHICLE_COUNT_RANGE),
                "forced": {
                    "seatmap": None
                    if forced_seat_map is None
                    else path_for_json(forced_seat_map.path, REPO_ROOT),
                    "team": args.force_vehicle_team,
                    "rotation_degrees": args.force_vehicle_rotation_degrees,
                    "center": None
                    if args.force_vehicle_center is None
                    else {
                        "x": round(args.force_vehicle_center[0], 3),
                        "y": round(args.force_vehicle_center[1], 3),
                    },
                    "fully_crewed": args.force_fully_crewed,
                    "occupied_seats": None
                    if args.force_occupied_seats is None
                    else sorted(args.force_occupied_seats),
                    "random_icons_disabled": args.no_random_icons,
                },
                "occupancy_probabilities": {
                    "driver": DRIVER_OCCUPANCY_PROBABILITY,
                    "weapon_or_armament": WEAPON_OCCUPANCY_PROBABILITY,
                    "other": PASSENGER_OCCUPANCY_PROBABILITY,
                },
                "rotation_degrees": "0 is vehicle-front-up; positive values rotate clockwise in screen coordinates",
            }
        elif args.no_seatmap_vehicles:
            vehicle_group_generation = {"enabled": False}
        assign_draw_order(planned_icons)

        for planned_icon, icon in planned_icons:
            alpha_blend_icon(canvas, icon, planned_icon.center_x, planned_icon.center_y)

        image_name = f"screenshot_sample_{sample_index}.png"
        json_name = f"screenshot_sample_{sample_index}_icons.json"
        crew_debug_name = f"screenshot_sample_{sample_index}_crew_vehicle_debug.png"
        image_path = output_dir / image_name
        json_path = output_dir / json_name
        crew_debug_path = output_dir / crew_debug_name

        if not cv2.imwrite(str(image_path), canvas):
            raise SystemExit(f"Failed to write {image_path}")
        crew_vehicle_debug_image = None
        if args.crew_debug_view:
            write_crew_vehicle_debug_view(crew_debug_path, canvas, vehicle_groups)
            crew_vehicle_debug_image = crew_debug_name
        write_sample_json(
            json_path,
            args.label,
            sample_index,
            image_name,
            args.width,
            args.height,
            background_path,
            background_metadata,
            planned_icons,
            vehicle_groups,
            vehicle_group_generation,
            crew_vehicle_debug_image,
        )
        print(
            f"Wrote {image_path} with {len(planned_icons)} icons "
            f"({len(vehicle_groups)} seatmap vehicles)"
        )

    print(f"Sample folder: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
