# FlambeckLQA

Repo for Label Quality Assessment from the Flambeck Site.

## Running the inference pipeline

`scripts_py/run_inference_pipeline.py` detects tree crowns in a folder of
pre-tiled, georeferenced orthomosaic tiles. In one run it:

1. Preprocesses each tile (optional histogram matching to a reference, plus OAM
   mean/std normalization) and runs the Mask R-CNN model.
2. Writes one georeferenced prediction file per tile.
3. Merges all tiles back into a single de-duplicated crown layer, and stitches
   the tiles into one RGB mosaic GeoTIFF.

### 1. Setup

Use Python 3.8 or newer. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

This installs the `LQApy` package and its dependencies (PyTorch, rasterio,
geopandas, ...). A CUDA GPU is strongly recommended; CPU works but is slow.

### 2. What you need

- **A trained model folder**, e.g. `savedmodels/s1_convnext_full_full/`, containing
  `last.ckpt` and `args.yaml`. You can also point directly at a `.ckpt` file, as
  long as `args.yaml` sits next to it.
- **A folder of tiles**: georeferenced RGB `.tif` / `.tiff` files. Every
  `.tif` in the folder is processed.
- **(Optional) A reference histogram** for histogram matching. One is included
  in `resources/datasets/oam_biome_aligned_4_5_aligned_histcdf.yaml`.

### 3. Quick start

Open `scripts_sh/run_inference_example.sh`, set `MODEL_PATH`, `DATA_PATH` and
`OUT_DIR`, then run it from the repository root:

```bash
bash scripts_sh/run_inference_example.sh
```

Or call the script directly:

```bash
python scripts_py/run_inference_pipeline.py \
    --model_path /path/to/savedmodels/s1_convnext_full_full \
    --data_path /path/to/newtiles \
    --out_dir ./preds/my_first_run \
    --hist_ref resources/datasets/oam_biome_aligned_4_5_aligned_histcdf.yaml \
    --mode tta
```

Run `python scripts_py/run_inference_pipeline.py --help` to see every option.

### 4. Output

```
preds/my_first_run/
├── run_args.yaml     # the exact arguments used, for reproducibility
├── tiles/            # one prediction file per tile (tile_00003.gpkg, ...)
├── merged.gpkg       # all crowns for the whole area, duplicates removed
├── mosaic.tif        # stitched RGB image (skipped with --no_mosaic)
└── predictions.json  # raw per-tile predictions (only with --save_json)
```

Each crown polygon carries `id`, `label`, and `score` (model confidence) columns.
To inspect the results, open `mosaic.tif` and `merged.gpkg` together in QGIS, or
load them in Python:

```python
import geopandas as gpd
crowns = gpd.read_file("preds/my_first_run/merged.gpkg")
print(len(crowns), "crowns")
print(crowns[["label", "score"]].describe())
```

### 5. Choosing a mode

| `--mode`    | What it does                                                   | Speed   |
|-------------|----------------------------------------------------------------|---------|
| `plain`     | One forward pass per tile                                      | fastest |
| `tta`       | Test-time augmentation: original + horizontal/vertical/both flips, merged with NMS. **Default.** | ~4× plain |
| `iterative` | Runs TTA, blanks out the crowns it found, and runs again (up to `--max_iterations`, default 4) to find crowns hidden behind them | slowest |

Start with `tta`. Try `iterative` if crowns are being missed in dense stands.

### 6. Useful options

| Option | Default | Meaning |
|---|---|---|
| `--score_threshold` | 0.3 | Minimum confidence kept in the exported crowns. Raise it to drop weak detections, lower it to keep more. |
| `--model_score_threshold` | 0.05 | Minimum confidence kept from the raw model output, before TTA/iterative merging. |
| `--mask_threshold` | 0.5 | Pixel probability cut-off when turning masks into polygons. |
| `--nms_threshold` | 0.3 | Overlap (IoU) above which boxes are treated as duplicates during TTA/iterative merging. |
| `--merge_iou` / `--merge_ios` | 0.5 / 0.7 | How overlapping crowns from neighbouring tiles are de-duplicated when merging. |
| `--hist_ref` | none | Reference histogram YAML. Leave it out to skip histogram matching. |
| `--no_normalize` | off | Skip OAM mean/std normalization. |
| `--format` | `gpkg` | `gpkg` or `geojson`. |
| `--no_mosaic` | off | Don't write `mosaic.tif` (saves time and disk space). |
| `--save_json` | off | Also save raw predictions as JSON. |
| `--device` | `cuda` | Use `cpu` if no GPU is available. |
| `--batch_size` / `--num_workers` | 1 / 4 | Data loading settings. |

### 7. Troubleshooting

- **`FileNotFoundError: .../args.yaml` or `last.ckpt`**: `--model_path` must be the
  model folder (containing both files) or a `.ckpt` file with `args.yaml` beside it.
- **`ModuleNotFoundError: No module named 'LQApy'`**: run `pip install -e .` in the
  repository root, with your virtual environment activated.
- **CUDA errors / no GPU**: add `--device cpu`.
- **Out of memory**: keep `--batch_size 1`, and try `--mode plain`.
- **A tile prints "Skipping ...: no valid geometries"**: nothing was detected on that
  tile above `--score_threshold`. This is normal for empty tiles.
