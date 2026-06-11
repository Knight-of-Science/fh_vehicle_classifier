from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

#INPUT_PATH = ROOT / "example" / "triple_crew_2.png"
#OUTPUT_PATH = ROOT / "example" / "triple_crew_2_classify_stack.png"

INPUT_PATH = ROOT / "example" / "quad_crew_1.png"
OUTPUT_PATH = ROOT / "example" / "quad_crew_1_classify_stack.png"

GAME_ASSETS_CONTENT_ROOT = ROOT / "game-assets" / "Content"
MAP_ICON_SOURCE_ROOT = GAME_ASSETS_CONTENT_ROOT / "Textures" / "UI" / "MapIcons" / "Intel"
PROCESSED_MAP_ICON_ROOT = ROOT / "processed-map-icons"
PROCESSED_MAP_ICON_MANIFEST = PROCESSED_MAP_ICON_ROOT / "manifest.json"
MAP_ICON_SPECS = [
    ("C-dot", "C-dot-act.png"),
    ("C-triang", "C-triang-act.png"),
    ("C-shield", "C-shield-act.png"),
    ("C-diamond", "C-diamond-act.png"),
    ("C-medical", "C-Medical-act.png"),
    ("C-square", "C-square-act.png"),
    ("W-dot", "W-dot-act.png"),
    ("W-triang", "W-triang-act.png"),
    ("W-shield", "W-shield-act.png"),
    ("W-diamond", "W-diamond-act.png"),
    ("W-medical", "W-Medical-act.png"),
    ("W-square", "W-square-act.png"),
]

ICON_SCALE = 1.10
SAT = 6
FILL_STEP_DELTA = 12.0
BEAM_WIDTH = 20
MAX_ICONS = 8
STATIC_TOP_N = 280
GRID_STRIDE = 2
NMS_RADIUS = 4
MIN_IMPROVEMENT = 0.0
MIN_PANEL_WIDTH = 300
LEFT_COL_WIDTH = 180

COLONIAL_TOP_BLACK_DISTANCE = 100.0
WARDEN_TOP_BLACK_DISTANCE = 150.0
COLONIAL_FILL_MATCH_DISTANCE = 55.0
WARDEN_FILL_MATCH_DISTANCE = 75.0
TOP_BLACK_DISTANCE = COLONIAL_TOP_BLACK_DISTANCE
FILL_MATCH_DISTANCE = COLONIAL_FILL_MATCH_DISTANCE
MAX_DEBUG_ROWS = 15

STATIC_TOP_WEIGHT = 3.4
STATIC_U1_WEIGHT = 2.5
STATIC_FILL_WEIGHT = 0.12
STATIC_BORDER_OUTSIDE_BLOB_WEIGHT = 9.0
STATIC_FILL_OUTSIDE_BLOB_WEIGHT = 6.0
STATIC_BORDER_OVER_U_WEIGHT = 1.5

MARGINAL_TOP_WEIGHT = 3.4
MARGINAL_U1_WEIGHT = 2.4
MARGINAL_COVER_WEIGHT = 2.2
MARGINAL_FILL_WEIGHT = 0.12
MARGINAL_BORDER_OUTSIDE_BLOB_WEIGHT = 9.0
MARGINAL_FILL_OUTSIDE_BLOB_WEIGHT = 6.0
MARGINAL_OVER_COVER_WEIGHT = 2.2
MARGINAL_BORDER_OVER_U_WEIGHT = 2.0
MARGINAL_BORDER_NOT_TOP_WEIGHT = 2.0
MARGINAL_DUPLICATE_WEIGHT = 150.0
MARGINAL_ICON_COST = 49.0
MASK_EPS = 1e-4

VERIFY_T_WEIGHT = 3.4
VERIFY_U_WEIGHT = 2.4
VERIFY_FILL_MISMATCH_WEIGHT = 0.05
VERIFY_ICON_COST = 0.0
