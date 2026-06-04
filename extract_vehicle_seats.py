from __future__ import annotations

import argparse
import html
import json
import math
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any


ENGINE_VERSION_NAME = "VER_UE4_24"
GAME_VEHICLE_BLUEPRINT_PREFIX = "/Game/Blueprints/Vehicles/"
GAME_VEHICLE_MESH_PREFIX = "/Game/Meshes/Vehicles/"
CONTENT_ROOT = Path("game-assets/Content")
CONTENT_VEHICLE_BLUEPRINT_ROOT = CONTENT_ROOT / "Blueprints/Vehicles"
CONTENT_VEHICLE_MESH_ROOT = CONTENT_ROOT / "Meshes/Vehicles"
LEGACY_VEHICLE_ROOT = Path("Vehicles")
OUTPUT_ROOT = Path("extracted-seat-maps")
UASSETAPI_DLL_DIR = Path("third-party/UAssetAPI-python-example-master-1959203/netstandard2.0")

#DEFAULT_INPUT_FOLDERS = [
#    #"ArmoredCar",
#    #"BattleTanks",
#    #"Cranes",
#    #"DestroyerTank",
#    #"FieldWeapons",
#    #"Gunboats",
#    "Halftrack",
#    #"HeavyTruck",
#    #"LandingCraft",
#    #"LandingShips",
#    #"LargeShips",
#    #"LightBoats",
#    "LightTank",
#    "LogisticsVehicles",
#    #"MediumBoats",
#    #"MediumTank",
#    #"Motorcycle",
#    #"Rail",
#    #"ScoutTank",
#    #"ScoutVehicle",
#    #"SuperTank",
#    "Tankette",
#    "Truck"
#    ]
    
DEFAULT_INPUT_FOLDERS = [
    "ArmoredCar",
    #"BattleTanks",
    "Cranes",
    #"DestroyerTank",
    "FieldWeapons",
    #"Gunboats",
    "Halftrack",
    "HeavyTruck",
    #"LandingCraft",
    #"LandingShips",
    #"LargeShips",
    #"LightBoats",
    "LightTank",
    "LogisticsVehicles",
    "MediumBoats",
    #"MediumTank",
    "Motorcycle",
    #"Rail",
    "ScoutTank",
    "ScoutVehicle",
    #"SuperTank",
    "Tankette",
    "Truck"
    ]
to_scale_distances = True
#PIXELS_PER_UNREAL_CM = 0.35
PIXELS_PER_UNREAL_CM = 1.5
_UASSETAPI_CACHE: tuple[Any, Any] | None = None
TRIPOD_GUNNER_SEAT_OVERRIDES: dict[str, dict[str, Any]] = {
    "BPHalfTrackC": {
        "component": "GunnerSeat2",
        "seat_index": 3,
        "role": "tripod_gunner",
        "source": "BPHalfTrackC GunnerSeat2 / S_GunnerSeat socket",
        "json_offset": {"x": -0.5808115005493164, "y": -159.1392059326172},
        "mount_component_paths": [
            "/Game/Blueprints/Structures/Components/BPATRifleTCMount",
            "/Game/Blueprints/Structures/Components/BPATRPGTWMountComponent",
            "/Game/Blueprints/Structures/Components/BPInfantrySupportGunMount",
            "/Game/Blueprints/Structures/Components/BPMGTCGunMount",
            "/Game/Blueprints/Structures/Components/BPMGTWGunMount",
            "/Game/Blueprints/Structures/Components/BPRPGTWMountComponent",
        ],
        "tripod_mesh_path": "/Game/Meshes/Weapons/SK_RpgMortarATWTripod",
    },
}


def load_uassetapi(root: Path) -> tuple[Any, Any]:
    global _UASSETAPI_CACHE
    if _UASSETAPI_CACHE is not None:
        return _UASSETAPI_CACHE

    from pythonnet import load

    load("coreclr")
    import clr

    dll_dir = root / UASSETAPI_DLL_DIR
    sys.path.append(str(dll_dir.resolve()))
    clr.AddReference("UAssetAPI")
    from UAssetAPI import UAsset
    from UAssetAPI.UnrealTypes import EngineVersion

    _UASSETAPI_CACHE = (UAsset, getattr(EngineVersion, ENGINE_VERSION_NAME))
    return _UASSETAPI_CACHE


def resolve_target_asset(root: Path, target: str) -> Path:
    target_path = Path(target)
    candidates: list[Path] = []
    if target_path.suffix.lower() == ".uasset":
        candidates.append(target_path if target_path.is_absolute() else root / target_path)
    else:
        candidates.extend((root / CONTENT_VEHICLE_BLUEPRINT_ROOT).glob(f"**/{target}.uasset"))
        candidates.extend((root / LEGACY_VEHICLE_ROOT).glob(f"**/{target}.uasset"))

    existing = sorted(path for path in candidates if path.exists())
    if not existing:
        raise FileNotFoundError(f"could not find target asset {target!r}")
    if len(existing) > 1:
        choices = "\n".join(f"  {path}" for path in existing)
        raise ValueError(f"target {target!r} matched multiple assets:\n{choices}")
    return existing[0]


def game_reference_to_path(root: Path, reference: str) -> Path | None:
    if not reference.startswith(GAME_VEHICLE_BLUEPRINT_PREFIX):
        return None
    relative = reference.removeprefix(GAME_VEHICLE_BLUEPRINT_PREFIX)
    for base in (CONTENT_VEHICLE_BLUEPRINT_ROOT, LEGACY_VEHICLE_ROOT):
        path = root / base / f"{relative}.uasset"
        if path.exists():
            return path
    return None


def game_mesh_reference_to_path(root: Path, reference: str) -> Path | None:
    if not reference.startswith(GAME_VEHICLE_MESH_PREFIX):
        return None
    relative = reference.removeprefix(GAME_VEHICLE_MESH_PREFIX)
    path = root / CONTENT_VEHICLE_MESH_ROOT / f"{relative}.uasset"
    return path if path.exists() else None


def output_asset_path(root: Path, path: Path) -> str:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        relative = resolved_path.relative_to(resolved_root / CONTENT_VEHICLE_BLUEPRINT_ROOT)
    except ValueError:
        return str(path)
    return str(resolved_root / LEGACY_VEHICLE_ROOT / relative)


def import_from_ref(data: dict[str, Any], ref: Any) -> dict[str, Any] | None:
    if not isinstance(ref, int) or ref >= 0:
        return None
    imports = data.get("Imports", [])
    index = -ref - 1
    if not isinstance(imports, list) or index >= len(imports):
        return None
    import_row = imports[index]
    return import_row if isinstance(import_row, dict) else None


def import_package_path(data: dict[str, Any], ref: Any) -> str | None:
    import_row = import_from_ref(data, ref)
    if import_row is None:
        return None
    object_name = import_row.get("ObjectName")
    if isinstance(object_name, str) and object_name.startswith("/Game/"):
        return object_name
    outer = import_row.get("OuterIndex")
    return import_package_path(data, outer)


def import_object_path(data: dict[str, Any], ref: Any) -> str | None:
    import_row = import_from_ref(data, ref)
    if import_row is None:
        return None
    object_name = import_row.get("ObjectName")
    package_path = import_package_path(data, import_row.get("OuterIndex"))
    if isinstance(object_name, str) and package_path:
        return f"{package_path}.{object_name}"
    return package_path


def first_vehicle_skeletal_mesh_reference(data: dict[str, Any]) -> str | None:
    for index, import_row in enumerate(data.get("Imports", []), start=1):
        if not isinstance(import_row, dict) or import_row.get("ClassName") != "SkeletalMesh":
            continue
        package_path = import_package_path(data, -index)
        if isinstance(package_path, str) and package_path.startswith(GAME_VEHICLE_MESH_PREFIX):
            return package_path
    return None


def vector_from_property(prop: dict[str, Any]) -> dict[str, float] | None:
    values = prop.get("Value")
    if not isinstance(values, list) or not values:
        return None
    vector = values[0].get("Value") if isinstance(values[0], dict) else None
    if not isinstance(vector, dict):
        return None
    return {
        "x": float(vector["X"]),
        "y": float(vector["Y"]),
        "z": float(vector["Z"]),
    }


def rotator_from_property(prop: dict[str, Any] | None) -> dict[str, float]:
    if prop is None:
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    values = prop.get("Value")
    if not isinstance(values, list) or not values:
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    rotator = values[0].get("Value") if isinstance(values[0], dict) else None
    if not isinstance(rotator, dict):
        return {"pitch": 0.0, "yaw": 0.0, "roll": 0.0}
    return {
        "pitch": float(rotator.get("Pitch", 0.0)),
        "yaw": float(rotator.get("Yaw", 0.0)),
        "roll": float(rotator.get("Roll", 0.0)),
    }


def rotate_yaw(location: dict[str, float], yaw_degrees: float) -> dict[str, float]:
    radians = math.radians(yaw_degrees)
    cos_yaw = math.cos(radians)
    sin_yaw = math.sin(radians)
    return {
        "x": location["x"] * cos_yaw - location["y"] * sin_yaw,
        "y": location["x"] * sin_yaw + location["y"] * cos_yaw,
        "z": location["z"],
    }


def add_vectors(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    return {
        "x": left["x"] + right["x"],
        "y": left["y"] + right["y"],
        "z": left["z"] + right["z"],
    }


def seat_index(component: str, props: dict[str, dict[str, Any]]) -> int:
    prop = props.get("Index")
    if prop and isinstance(prop.get("Value"), int):
        return int(prop["Value"]) + 1
    digits = "".join(ch for ch in component if ch.isdigit())
    return int(digits or 0) + 1


def is_seat_component_name(component: str) -> bool:
    lowered = component.lower()
    if "seat" not in lowered:
        return False
    if "exit" in lowered or "trigger" in lowered:
        return False
    return True


def role_from_component(component: str, props: dict[str, dict[str, Any]] | None = None) -> str:
    lowered = component.lower()
    if "machinegunner" in lowered or "machine_gunner" in lowered:
        return "mg_gunner"
    if "tripod" in lowered:
        return "tripod_gunner"
    if "gunner" in lowered:
        return "main_gunner"
    if "engineer" in lowered:
        return "engineer"
    if "commander" in lowered:
        return "commander"
    if component.startswith("DriverSeat"):
        return "driver"
    props = props or {}
    if props.get("MountCodeName") or props.get("MountComponent"):
        return "gunner"
    return "passenger"


def is_gunner_seat(component: str, props: dict[str, dict[str, Any]]) -> bool:
    role = role_from_component(component, props)
    if role in {"main_gunner", "mg_gunner", "gunner"}:
        return True
    mount_code = props.get("MountCodeName", {}).get("Value")
    if isinstance(mount_code, str):
        return "gunner" in mount_code.lower() or "mount" in mount_code.lower()
    return False


def side_from_location(location: dict[str, float]) -> str:
    # From known R-1 Hauler seats: positive local X is vehicle-left.
    if location["x"] > 0:
        return "left"
    if location["x"] < 0:
        return "right"
    return "center"


def property_map(export: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        prop["Name"]: prop
        for prop in export.get("Data", [])
        if isinstance(prop, dict) and isinstance(prop.get("Name"), str)
    }


def merged_property_map(base: dict[str, dict[str, Any]], override: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    merged = dict(base)
    merged.update(override)
    return merged


def export_name_from_ref(data: dict[str, Any], ref: Any) -> str | None:
    if not isinstance(ref, int) or ref <= 0:
        return None
    exports = data.get("Exports", [])
    index = ref - 1
    if not isinstance(exports, list) or index >= len(exports):
        return None
    name = exports[index].get("ObjectName")
    return name if isinstance(name, str) else None


def scs_attach_socket_map(data: dict[str, Any]) -> dict[str, str]:
    sockets: dict[str, str] = {}
    for export in data.get("Exports", []):
        name = export.get("ObjectName")
        if not isinstance(name, str) or not name.startswith("SCS_Node"):
            continue
        props = property_map(export)
        template_ref = props.get("ComponentTemplate", {}).get("Value")
        template = export_name_from_ref(data, template_ref)
        socket = props.get("AttachToName", {}).get("Value")
        if isinstance(template, str) and isinstance(socket, str):
            sockets[template.removesuffix("_GEN_VARIABLE")] = socket
    return sockets


def socket_map(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sockets: dict[str, dict[str, Any]] = {}
    for export in data.get("Exports", []):
        props = property_map(export)
        socket_name = props.get("SocketName", {}).get("Value")
        if not isinstance(socket_name, str):
            continue
        location_prop = props.get("RelativeLocation")
        rotation_prop = props.get("RelativeRotation")
        location = vector_from_property(location_prop) if location_prop is not None else {"x": 0.0, "y": 0.0, "z": 0.0}
        if location is None:
            continue
        sockets[socket_name] = {
            "relative_location": location,
            "relative_rotation": rotator_from_property(rotation_prop),
            "has_transform": location_prop is not None or rotation_prop is not None,
        }
    return sockets


def skeletal_mesh_reference_from_component(component_props: dict[str, dict[str, Any]], data: dict[str, Any]) -> str | None:
    mesh_ref = component_props.get("SkeletalMesh", {}).get("Value")
    mesh_path = import_package_path(data, mesh_ref)
    return mesh_path if isinstance(mesh_path, str) else None


def resolve_skeleton_asset(root: Path, mesh_data: dict[str, Any]) -> Path | None:
    for export in mesh_data.get("Exports", []):
        props = property_map(export)
        skeleton_ref = props.get("Skeleton", {}).get("Value")
        skeleton_path = import_package_path(mesh_data, skeleton_ref)
        if isinstance(skeleton_path, str):
            resolved = game_mesh_reference_to_path(root, skeleton_path)
            if resolved is not None:
                return resolved
    return None


def load_mesh_socket_map(root: Path, mesh_reference: str, asset_loader: Any) -> dict[str, dict[str, Any]]:
    mesh_asset = game_mesh_reference_to_path(root, mesh_reference)
    if mesh_asset is None:
        return {}
    mesh_data = json.loads(str(asset_loader(str(mesh_asset)).SerializeJson()))
    sockets = socket_map(mesh_data)
    skeleton_asset = resolve_skeleton_asset(root, mesh_data)
    if skeleton_asset is not None:
        skeleton_data = json.loads(str(asset_loader(str(skeleton_asset)).SerializeJson()))
        sockets.update(socket_map(skeleton_data))
    return sockets


def asset_metadata(data: dict[str, Any]) -> dict[str, str | None]:
    metadata: dict[str, str | None] = {
        "display_name": None,
        "code_name": None,
        "description": None,
    }
    for export in data.get("Exports", []):
        name = export.get("ObjectName")
        if not isinstance(name, str) or not name.startswith("Default__"):
            continue
        props = property_map(export)
        display_name = props.get("DisplayName")
        code_name = props.get("CodeName")
        description = props.get("Description")
        if display_name:
            metadata["display_name"] = display_name.get("CultureInvariantString") or display_name.get("Value")
        if code_name:
            metadata["code_name"] = code_name.get("Value")
        if description:
            metadata["description"] = description.get("CultureInvariantString") or description.get("Value")
    return metadata


def readable_text(value: str | None) -> str | None:
    if value is None:
        return None
    return value.replace("\ufffd", "'")


def collect_related_assets(root: Path, target: Path, asset_loader: Any) -> tuple[list[Path], list[str]]:
    ordered: list[Path] = []
    seen: set[Path] = set()
    errors: list[str] = []

    @lru_cache(maxsize=None)
    def load_json(path_text: str) -> dict[str, Any]:
        return json.loads(str(asset_loader(path_text).SerializeJson()))

    def visit(path: Path) -> None:
        resolved = path.resolve()
        if resolved in seen:
            return
        seen.add(resolved)
        ordered.append(path)
        try:
            data = load_json(str(path))
        except Exception as ex:
            errors.append(f"Could not serialize related asset {path}: {type(ex).__name__}: {str(ex).splitlines()[0]}")
            return
        for name in data.get("NameMap", []):
            if isinstance(name, dict):
                value = name.get("Value") or name.get("Name")
            else:
                value = name
            if not isinstance(value, str):
                continue
            referenced = game_reference_to_path(root, value)
            if referenced is not None:
                visit(referenced)

    visit(target)
    return ordered, errors


def extract(root: Path, target: str) -> dict[str, Any]:
    UAsset, engine_version = load_uassetapi(root)

    def load_asset(path_text: str) -> Any:
        return UAsset(path_text, engine_version)

    target_asset = resolve_target_asset(root, target)
    related_assets, errors = collect_related_assets(root, target_asset, load_asset)
    target_data = json.loads(str(load_asset(str(target_asset)).SerializeJson()))
    mesh_sockets: dict[str, dict[str, Any]] = {}
    mesh_reference = first_vehicle_skeletal_mesh_reference(target_data)
    if mesh_reference:
        try:
            mesh_sockets = load_mesh_socket_map(root, mesh_reference, load_asset)
        except Exception as ex:
            errors.append(f"Could not load mesh sockets {mesh_reference}: {type(ex).__name__}: {str(ex).splitlines()[0]}")
    metadata = asset_metadata(target_data)
    display_name = readable_text(metadata["display_name"])
    if display_name is None:
        for related_asset in related_assets[1:]:
            try:
                related_data = json.loads(str(load_asset(str(related_asset)).SerializeJson()))
            except Exception:
                continue
            related_metadata = asset_metadata(related_data)
            display_name = readable_text(related_metadata["display_name"])
            if display_name:
                break
    display_name = display_name or target_asset.stem
    description = readable_text(metadata["description"])

    result: dict[str, Any] = {
        "target": target_asset.stem,
        "target_asset": output_asset_path(root, target_asset),
        "display_name": display_name,
        "code_name": metadata["code_name"],
        "description": description,
        "engine_version": ENGINE_VERSION_NAME,
        "center": {"x": 0.0, "y": 0.0, "z": 0.0, "source": "vehicle actor origin"},
        "assets": [],
        "errors": errors,
        "seats": [],
    }
    scanned_assets: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    component_attach_sockets: dict[str, str] = {}

    for path in related_assets:
        try:
            data = json.loads(str(load_asset(str(path)).SerializeJson()))
        except Exception as ex:
            result["errors"].append(f"Could not serialize scanned asset {path}: {type(ex).__name__}: {str(ex).splitlines()[0]}")
            continue
        asset_row = {
            "path": str(path),
            "exports": len(data.get("Exports", [])),
            "seat_templates": 0,
        }
        asset_row["path"] = output_asset_path(root, path)
        scanned_assets.append((path, data, asset_row))
        component_attach_sockets.update(scs_attach_socket_map(data))
        result["assets"].append(asset_row)

    component_templates: dict[str, dict[str, dict[str, Any]]] = {}
    seat_templates: dict[str, dict[str, dict[str, Any]]] = {}
    seat_template_assets: dict[str, str] = {}
    target_resolved = target_asset.resolve()
    merge_order = sorted(
        scanned_assets,
        key=lambda item: (item[0].resolve() == target_resolved, len(item[0].stem)),
    )

    for path, data, asset_row in merge_order:
        for export in data.get("Exports", []):
            name = export.get("ObjectName")
            if not isinstance(name, str) or not name.endswith("_GEN_VARIABLE"):
                continue
            props = property_map(export)
            component = name.removesuffix("_GEN_VARIABLE")

            if component in component_templates:
                component_templates[component] = merged_property_map(component_templates[component], props)
            else:
                component_templates[component] = dict(props)

            if not is_seat_component_name(component):
                continue

            if component in seat_templates:
                seat_templates[component] = merged_property_map(seat_templates[component], props)
            else:
                seat_templates[component] = dict(props)
            seat_template_assets[component] = str(path)

    for component, props in seat_templates.items():
        if props.get("bIsEnabled", {}).get("Value") is False:
            continue
        location_prop = props.get("RelativeLocation")
        if location_prop is None:
            continue
        location = vector_from_property(location_prop)
        if location is None:
            continue
        side_location = location
        location_source = "seat_relative_location"
        attach_socket = component_attach_sockets.get(component)
        socket = mesh_sockets.get(attach_socket) if isinstance(attach_socket, str) else None
        if socket is not None and socket.get("has_transform"):
            rotated_location = rotate_yaw(location, socket["relative_rotation"]["yaw"])
            location = add_vectors(socket["relative_location"], rotated_location)
            side_location = location
            location_source = f"mesh_socket:{attach_socket}"

        direction = props.get("Direction", {}).get("Value")
        role = role_from_component(component, props)
        row = {
            "asset": output_asset_path(root, Path(seat_template_assets[component])),
            "component": component,
            "seat_index": seat_index(component, props),
            "role": role,
            "is_gunner": is_gunner_seat(component, props),
            "side": side_from_location(side_location),
            "direction": direction,
            "trigger": props.get("TriggerName", {}).get("Value"),
            "exit": props.get("ExitName", {}).get("Value"),
            "relative_location": location,
            "location_source": location_source,
        }
        result["seats"].append(row)
        for path, _, asset_row in scanned_assets:
            if output_asset_path(root, path) == row["asset"]:
                asset_row["seat_templates"] += 1
                break

    tripod_override = TRIPOD_GUNNER_SEAT_OVERRIDES.get(target_asset.stem)
    if tripod_override is not None and not any(
        seat.get("seat_index") == tripod_override["seat_index"] and seat.get("component") == tripod_override["component"]
        for seat in result["seats"]
    ):
        json_offset = tripod_override["json_offset"]
        result["seats"].append(
            {
                "asset": output_asset_path(root, target_asset),
                "component": tripod_override["component"],
                "seat_index": tripod_override["seat_index"],
                "role": tripod_override["role"],
                "is_gunner": True,
                "side": side_from_location({"x": float(json_offset["x"]), "y": float(json_offset["y"]), "z": 0.0}),
                "direction": None,
                "trigger": None,
                "exit": None,
                "relative_location": {"x": float(json_offset["x"]), "y": float(json_offset["y"]), "z": 0.0},
                "location_source": "javelin_test:tripod_gunner_source",
                "source": tripod_override["source"],
                "mount_component_paths": tripod_override["mount_component_paths"],
                "tripod_mesh_path": tripod_override["tripod_mesh_path"],
            }
        )

    result["seats"].sort(key=lambda row: (row["seat_index"], row["component"], row["asset"]))
    return result


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return slug or "vehicle"


def real_vehicle_assets(root: Path, folder: Path) -> list[Path]:
    UAsset, engine_version = load_uassetapi(root)
    base = folder if folder.is_absolute() else root / folder
    vehicles: list[Path] = []
    for path in sorted(base.glob("*.uasset")):
        try:
            data = json.loads(str(UAsset(str(path), engine_version).SerializeJson()))
        except Exception:
            continue
        metadata = asset_metadata(data)
        if metadata["code_name"]:
            vehicles.append(path)
    return vehicles


def write_seat_svg(result: dict[str, Any], path: Path) -> None:
    seats = [
        seat
        for seat in result["seats"]
        if isinstance(seat.get("relative_location"), dict)
        and isinstance(seat["relative_location"].get("x"), (int, float))
        and isinstance(seat["relative_location"].get("y"), (int, float))
    ]
    if not seats:
        return

    xs = [0.0, *[float(seat["relative_location"]["x"]) for seat in seats]]
    ys = [0.0, *[float(seat["relative_location"]["y"]) for seat in seats]]
    margin = 72.0
    title_height = 52.0
    plot_width = 640.0
    plot_height = 520.0
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    if to_scale_distances:
        scale = PIXELS_PER_UNREAL_CM
        width = span_x * scale + margin * 2
        height = span_y * scale + margin * 2 + title_height
    else:
        scale = min(plot_width / span_x, plot_height / span_y)
        width = span_x * scale + margin * 2
        height = span_y * scale + margin * 2 + title_height

    def project(x: float, y: float) -> tuple[float, float]:
        # From known R-1 Hauler seats: positive local X is vehicle-left.
        return margin + (max_x - x) * scale, margin + title_height + (max_y - y) * scale

    origin_x, origin_y = project(0.0, 0.0)
    title = html.escape(str(result.get("display_name") or result["target"]))
    subtitle = html.escape(str(result.get("target")))

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" viewBox="0 0 {width:.3f} {height:.3f}">',
        "<style>",
        "text { font-family: Arial, Helvetica, sans-serif; }",
        ".title { fill: #151515; font-size: 22px; font-weight: 700; text-anchor: middle; }",
        ".subtitle { fill: #444; font-size: 13px; text-anchor: middle; }",
        ".label { fill: white; font-size: 18px; font-weight: 700; text-anchor: middle; dominant-baseline: central; }",
        ".small { fill: #222; font-size: 13px; text-anchor: middle; }",
        "</style>",
        '<rect width="100%" height="100%" fill="#f7f7f4"/>',
        f'<text x="{width / 2:.3f}" y="28" class="title">{title}</text>',
        f'<text x="{width / 2:.3f}" y="47" class="subtitle">{subtitle} seat offsets (+X/left, +Y/front, scale={scale:.3f}px/cm)</text>',
        f'<line x1="{origin_x - 12:.3f}" y1="{origin_y:.3f}" x2="{origin_x + 12:.3f}" y2="{origin_y:.3f}" stroke="#555" stroke-width="2"/>',
        f'<line x1="{origin_x:.3f}" y1="{origin_y - 12:.3f}" x2="{origin_x:.3f}" y2="{origin_y + 12:.3f}" stroke="#555" stroke-width="2"/>',
        f'<circle cx="{origin_x:.3f}" cy="{origin_y:.3f}" r="4" fill="#222"/>',
        f'<text x="{origin_x:.3f}" y="{origin_y + 28:.3f}" class="small">center</text>',
    ]

    for seat in sorted(seats, key=lambda row: (row["seat_index"], row["component"])):
        loc = seat["relative_location"]
        x, y = project(float(loc["x"]), float(loc["y"]))
        role = seat["role"]
        color = "#16803c" if role == "driver" else "#1f67d2"
        if seat.get("is_gunner"):
            color = "#c92a2a"
        elif role == "engineer":
            color = "#b7791f"
        elif role == "commander":
            color = "#5f3dc4"
        elif role == "tripod_gunner":
            color = "#8a1c1c"
        component = html.escape(str(seat["component"]))
        extra_text = ""
        if seat.get("is_gunner"):
            extra_text = f'<text x="{x:.3f}" y="{y + 58:.3f}" class="small">isGunner</text>'
        source = seat.get("source")
        if isinstance(source, str) and source:
            source_text = html.escape(source)
            extra_text = (
                extra_text
                + f'<text x="{x:.3f}" y="{y + 76:.3f}" class="small">{source_text}</text>'
            )
        lines.extend(
            [
                f'<circle cx="{x:.3f}" cy="{y:.3f}" r="24" fill="{color}" stroke="#111" stroke-width="2"/>',
                f'<text x="{x:.3f}" y="{y:.3f}" class="label">{seat["seat_index"]}</text>',
                f'<text x="{x:.3f}" y="{y + 42:.3f}" class="small">{component}</text>',
                extra_text,
            ]
        )

    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_vehicle_json(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def print_result(result: dict[str, Any]) -> None:
    print(f"Target: {result['target']}")
    print(f"Name: {result['display_name']}")
    print(f"Target asset: {result['target_asset']}")
    print(f"Engine version: {result['engine_version']}")
    center = result["center"]
    print(f"Center: x={center['x']:.3f} y={center['y']:.3f} z={center['z']:.3f} ({center['source']})")
    print("\nAssets scanned:")
    for asset in result["assets"]:
        print(f"  {asset['path']} exports={asset['exports']} seat_templates={asset['seat_templates']}")

    print("\nSeats:")
    for seat in result["seats"]:
        loc = seat["relative_location"]
        print(
            "  index={seat_index:<2} {role:<12} {component:<18} side={side:<6} "
            "is_gunner={is_gunner!s:<5} dir={direction!s:<24} x={x:9.3f} y={y:9.3f} z={z:9.3f} "
            "trigger={trigger!s:<18} exit={exit!s} source={source!s}".format(
                seat_index=seat["seat_index"],
                role=seat["role"],
                component=seat["component"],
                side=seat["side"],
                is_gunner=seat.get("is_gunner"),
                direction=seat["direction"],
                x=loc["x"],
                y=loc["y"],
                z=loc["z"],
                trigger=seat["trigger"],
                exit=seat["exit"],
                source=seat.get("source", seat.get("location_source")),
            )
        )


def folder_path(root: Path, folder_name: str) -> Path:
    folder = Path(folder_name)
    if folder.is_absolute():
        return folder
    if folder.parts and folder.parts[0].lower() == "content":
        return root / CONTENT_ROOT / Path(*folder.parts[1:])
    if folder.parts and folder.parts[0].lower() == "vehicles":
        return root / CONTENT_VEHICLE_BLUEPRINT_ROOT / Path(*folder.parts[1:])
    return root / CONTENT_VEHICLE_BLUEPRINT_ROOT / folder


def export_folder(root: Path, folder: Path, out_root: Path, no_images: bool) -> list[dict[str, Any]]:
    vehicles = real_vehicle_assets(root, folder)
    results = []
    output_dir = out_root / folder.name
    for asset in vehicles:
        try:
            result = extract(root, str(asset))
        except Exception as ex:
            result = {
                "target": asset.stem,
                "target_asset": output_asset_path(root, asset),
                "display_name": asset.stem,
                "center": {"x": 0.0, "y": 0.0, "z": 0.0, "source": "vehicle actor origin"},
                "seats": [],
                "errors": [f"Could not extract target {asset}: {type(ex).__name__}: {str(ex).splitlines()[0]}"],
            }
            base_name = f"{slugify(str(result['target']))}_{slugify(str(result['display_name']))}"
            json_path = output_dir / f"{base_name}.json"
            result["json"] = str(json_path)
            write_vehicle_json(result, json_path)
            results.append(result)
            continue
        results.append(result)
        base_name = f"{slugify(str(result['target']))}_{slugify(str(result['display_name']))}"
        json_path = output_dir / f"{base_name}.json"
        result["json"] = str(json_path)
        if not no_images:
            image_path = output_dir / f"{base_name}.svg"
            write_seat_svg(result, image_path)
            result["image"] = str(image_path)
        write_vehicle_json(result, json_path)
    return results


def print_batch_summary(folder_results: list[tuple[Path, list[dict[str, Any]]]], out_root: Path, no_images: bool) -> None:
    total = sum(len(results) for _, results in folder_results)
    print(f"Exported {total} real vehicles from {len(folder_results)} folders")
    if not no_images:
        print(f"Image output root: {out_root}")
    for folder, results in folder_results:
        print(f"\n{folder.name}: {len(results)} vehicles")
        for result in results:
            print(f"  {result['target']}: {result['display_name']} ({len(result['seats'])} seats)")
            if result.get("image"):
                print(f"    {result['image']}")
            if result.get("json"):
                print(f"    {result['json']}")
            for error in result.get("errors", []):
                print(f"    warning: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract vehicle seat offsets using UAssetAPI via pythonnet.")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--target", help="Single vehicle Blueprint name/path for debugging")
    parser.add_argument("--folder", type=Path, help="Single folder of vehicle .uasset files to batch export")
    parser.add_argument(
        "--folders",
        nargs="+",
        default=DEFAULT_INPUT_FOLDERS,
        help="Vehicle subfolders to batch export when --target/--folder are not used",
    )
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_ROOT, help="Directory for SVG output")
    parser.add_argument("--no-image", "--no-images", dest="no_images", action="store_true", help="Do not write SVG files; still write JSON sidecars")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    out_root = args.out_dir if args.out_dir.is_absolute() else args.root / args.out_dir

    if args.folder:
        folder = folder_path(args.root, str(args.folder))
        results = export_folder(args.root, folder, out_root, args.no_images)
        if args.json:
            print(json.dumps(results, indent=2))
            return
        print_batch_summary([(folder, results)], out_root, args.no_images)
        return

    if not args.target:
        folder_results = []
        for folder_name in args.folders:
            folder = folder_path(args.root, folder_name)
            folder_results.append((folder, export_folder(args.root, folder, out_root, args.no_images)))
        if args.json:
            print(json.dumps({folder.name: results for folder, results in folder_results}, indent=2))
            return
        print_batch_summary(folder_results, out_root, args.no_images)
        return

    result = extract(args.root, args.target)
    out_dir = args.out_dir if args.out_dir.is_absolute() else args.root / args.out_dir
    base_name = f"{slugify(str(result['target']))}_{slugify(str(result['display_name']))}"
    json_path = out_dir / f"{base_name}.json"
    result["json"] = str(json_path)
    if not args.no_images:
        image_path = out_dir / f"{base_name}.svg"
        write_seat_svg(result, image_path)
        result["image"] = str(image_path)
    write_vehicle_json(result, json_path)
    if args.json:
        print(json.dumps(result, indent=2))
        return

    if result.get("image"):
        print(f"Image: {result['image']}")
    print(f"JSON: {result['json']}")
    print_result(result)


if __name__ == "__main__":
    main()
