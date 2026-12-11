#!/usr/bin/env bash
# Example: run crown detection on a folder of GeoTIFF tiles.
# Edit the paths below, then run from the repository root:
#     bash scripts_sh/run_inference_example.sh
set -euo pipefail

# ---- Edit these -------------------------------------------------------------
MODEL_PATH="/path/to/savedmodels/s1_convnext_full_full"   # folder with last.ckpt + args.yaml
DATA_PATH="/path/to/data/MarieFlambeck/newtiles"          # folder of georeferenced .tif tiles
OUT_DIR="./preds/my_first_run"                            # where results are written
HIST_REF="resources/datasets/oam_biome_aligned_4_5_aligned_histcdf.yaml"
MODE="tta"          # plain | tta | iterative
DEVICE="cuda"       # use "cpu" if you have no GPU (much slower)
# -----------------------------------------------------------------------------

python scripts_py/run_inference_pipeline.py \
    --model_path "$MODEL_PATH" \
    --data_path "$DATA_PATH" \
    --out_dir "$OUT_DIR" \
    --hist_ref "$HIST_REF" \
    --mode "$MODE" \
    --device "$DEVICE" \
    --score_threshold 0.3 \
    --format gpkg
