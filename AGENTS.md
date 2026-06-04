# AGENTS.md

Guidance for coding agents working in this repository.

## Project Overview

This repo contains Python tools for identifying Foxhole vehicles from map intel screenshots. The current workflow is script-based:

- `extract_vehicle_seats.py` extracts vehicle seat offsets from locally exported Foxhole `.uasset` files.
- `process_map_icons.py` converts locally exported map icon textures into detector-ready masks and metadata.
- `detect_overlapping_map_icons.py` detects overlapping infantry/vehicle map icons in a cropped example image and writes a debug visualization.
- `extract_icon_centers.py` detects infantry/vehicle icon centers from full screenshots or isolated icon blobs, optionally using `_icon_mask` and `_hud_mask` preprocess outputs.
- `utils/config.py` holds shared paths and detector tuning constants.

The repository intentionally does not include original Foxhole game assets. Local game exports live under `game-assets/` and should not be committed.

## Repository Layout

- `example/`: checked-in sample input crops and expected/debug output images.
- `processed-map-icons/`: detector-ready icon masks and `manifest.json`. Some files are tracked as derived fallback assets; preview/RGBA outputs generated from local assets are ignored.
- `extracted-seat-maps/`: generated vehicle seat JSON/SVG outputs. Only the example R-1 Hauler outputs are tracked.
- `screenshots/`: README/supporting screenshots.
- `third-party/UAssetAPI-python-example-master-1959203/`: bundled UAssetAPI/pythonnet example and DLLs used by seat extraction.

## Environment

Use Python 3. The scripts depend on:

- `opencv-python` (`cv2`)
- `numpy`
- `pythonnet` for `extract_vehicle_seats.py`

There is no committed package manager file for the root project yet. Use the repository-local `.venv` Python when it exists:

```powershell
.\.venv\Scripts\python.exe --version
```

Do not commit `.venv/`.

## Common Commands

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe process_map_icons.py
.\.venv\Scripts\python.exe detect_overlapping_map_icons.py
.\.venv\Scripts\python.exe detect_overlapping_map_icons.py --show-failing-candidate-row --show-failing-candidate-center
.\.venv\Scripts\python.exe extract_icon_centers.py full_input\test_1\test_1_raw.png
.\.venv\Scripts\python.exe extract_icon_centers.py full_input\test_1\test_1_raw.png --blob-id 52 --diagnose --show-failed-candidate-score
.\.venv\Scripts\python.exe extract_vehicle_seats.py --target BPTruckC
.\.venv\Scripts\python.exe extract_vehicle_seats.py --folder Truck
.\.venv\Scripts\python.exe extract_vehicle_seats.py --no-images --json
```

`process_map_icons.py` requires locally exported icon textures in:

```text
game-assets/Content/Textures/UI/MapIcons/Intel/
```

`extract_vehicle_seats.py` requires locally exported vehicle assets in:

```text
game-assets/Content/Blueprints/Vehicles/
game-assets/Content/Meshes/Vehicles/
```

## `extract_icon_centers.py` Debug Flags

Use `extract_icon_centers.py` when working on full-map preprocessing and blob-level icon detection. By default it looks for sibling masks named `<input_stem>_icon_mask.png` and `<input_stem>_hud_mask.png`; when no icon mask exists, it treats the whole image as one foreground blob.

Useful flags:

- `--blob-id N`: restrict processing to one 4-connected icon-mask blob label.
- `--diagnose`: print detailed diagnostics for one `--blob-id`; this requires `--blob-id`.
- `--verbose`: with `--diagnose`, print the final marginal score formula and plugged-in score formulas for final picks and the final rejected next candidate.
- `--max-verbose`: implies `--verbose` and also prints expanded static score formulas for listed search candidates.
- `--show-failed-candidate-score`: with `--diagnose`, print the best final next candidate that failed to extend the final hypothesis. This also marks that candidate in the candidate-phase output with `candidate_phase=final_next_candidate`; the final-next line is team-color corrected the same way final picks are.
- `--debug-stack [PATH]`: with `--diagnose`, write a per-blob stacked debug image. If no path is provided, the default is `<input_stem>_blob_<blob_id>_debug_stack.png`.
- `--no-debug-stack`: with `--diagnose`, skip writing the default per-blob debug stack.
- `--workers N`: set worker process count for full runs; use `--workers 1` for serial debugging.
- `--output-label LABEL` or `--output-tag LABEL`: insert a comparison label into default log and icon centers JSON filenames, such as `control` or `modified`. Full-run defaults become `<input_stem>_<label>_icon_centers.json` and `<input_stem>_<label>_extract_icon_centers.log`; diagnose defaults become `<input_stem>_blob_<blob_id>_<label>_icon_centers.json` and `<input_stem>_blob_<blob_id>_<label>_diagnose.log`.
- `--output-json PATH` and `--output-image PATH`: override the default `<input_stem>_icon_centers.json` and `<input_stem>_icon_detected.png` outputs.

Terminal output is duplicated to a log file that is overwritten each run. Full runs write `<input_stem>_extract_icon_centers.log` unless labeled. Diagnose runs write `<input_stem>_blob_<blob_id>_diagnose.log` unless labeled. Full runs do not delete or overwrite old per-blob diagnose logs. Diagnose runs also write blob-specific icon centers JSON files so control/modified outputs can be diffed directly.

## Verification

There is no formal test suite in the repo. For changes to detector logic, run:

```powershell
.\.venv\Scripts\python.exe detect_overlapping_map_icons.py
```

Confirm that it writes `example/quad_crew_1_classify_stack.png` and inspect the debug image when behavior changes.

For changes to map icon processing, run:

```powershell
.\.venv\Scripts\python.exe process_map_icons.py
.\.venv\Scripts\python.exe detect_overlapping_map_icons.py
```

For changes to seat extraction, run a narrow target first, then a folder batch if local assets are available:

```powershell
.\.venv\Scripts\python.exe extract_vehicle_seats.py --target BPTruckC
.\.venv\Scripts\python.exe extract_vehicle_seats.py --folder Truck
```

If required local `game-assets/` are missing, say that verification was limited and avoid inventing results.

## Coding Conventions

- Keep scripts plain Python and preserve the current style: type hints, dataclasses where helpful, `Path` for paths, and explicit small helper functions.
- Prefer structured parsing and JSON serialization over ad hoc string parsing.
- Keep image arrays as normalized `float32` where existing code does so; OpenCV reads/writes in BGR/BGRA channel order in this project.
- Centralize shared detector constants and paths in `utils/config.py` rather than duplicating them across scripts.
- Use concise docstrings for public helpers and non-obvious image-processing steps.
- Avoid broad refactors while tuning detector weights or evidence-map logic; small numeric changes can alter classification behavior substantially.

## Asset And Output Rules

- Do not commit original Foxhole assets or anything under `game-assets/`.
- Be careful with generated outputs. The `.gitignore` intentionally excludes most `processed-map-icons/*preview.png`, `processed-map-icons/*rgba.png`, and `extracted-seat-maps/**`.
- If regenerating `processed-map-icons/manifest.json` or tracked masks, review the diff carefully for changes caused by local game asset versions.
- Do not remove the tracked R-1 Hauler example outputs unless the README/examples are updated with replacements.

## Third-Party Code

Treat `third-party/UAssetAPI-python-example-master-1959203/` as vendored reference code. Avoid editing it unless the task specifically concerns the UAssetAPI bridge or notices. Keep `THIRD_PARTY_NOTICES.md` accurate when third-party contents change.

## Git Hygiene

- Check `git status --short` before and after edits.
- Do not revert user changes.
- Keep changes scoped to the requested task.
- When changing generated files, mention which command produced them.
