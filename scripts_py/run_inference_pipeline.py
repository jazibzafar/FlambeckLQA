"""
End-to-end crown detection on pre-tiled orthomosaic tiles.

1. Preprocess each tile (optional histogram matching + OAM normalization) and
   run Mask R-CNN in plain, TTA or iterative-TTA mode.
2. Export georeferenced predictions per tile (GPKG/GeoJSON).
3. Reverse the tiling: one de-duplicated crown layer for the whole area, and a
   mosaicked RGB GeoTIFF.

Example:
    python scripts_py/run_inference_pipeline.py \
        --model_path /home/jazib/projects/savedmodels/s1_convnext_full_full \
        --data_path /home/jazib/projects/data/MarieFlambeck/newtiles \
        --out_dir ./preds/newtiles_iterative \
        --hist_ref resources/datasets/oam_biome_aligned_4_5_aligned_histcdf.yaml \
        --mode iterative
"""
import argparse
import os

import yaml

from LQApy.datasets import create_predict_loader, list_tiles
from LQApy.modules import load_pretrained_maskrcnn_model
from LQApy.predict import predict
from LQApy.preprocess import load_reference_hist
from LQApy.stitch import merge_tile_predictions, mosaic_tiles
from LQApy.utils import export_predictions_geo, save_preds_json


def get_args():
    p = argparse.ArgumentParser(description="Tile inference -> georeferenced export -> stitched output")
    p.add_argument("--model_path", required=True, help="Model run directory or .ckpt file")
    p.add_argument("--data_path", required=True, help="Directory of georeferenced .tif tiles")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--hist_ref", default=None, help="Reference histogram YAML for histogram matching")
    p.add_argument("--no_normalize", action="store_true", help="Skip OAM mean/std normalization")
    p.add_argument("--mode", choices=["plain", "tta", "iterative"], default="tta")
    p.add_argument("--score_threshold", type=float, default=0.3, help="Min score kept in the exported annotations")
    p.add_argument("--model_score_threshold", type=float, default=0.05,
                   help="Min score kept from raw model output before TTA/iterative merging")
    p.add_argument("--mask_threshold", type=float, default=0.5)
    p.add_argument("--nms_threshold", type=float, default=0.3, help="Box NMS IoU for TTA/iteration merging")
    p.add_argument("--max_iterations", type=int, default=4, help="Iterative mode only")
    p.add_argument("--merge_iou", type=float, default=0.5, help="Cross-tile polygon NMS IoU threshold")
    p.add_argument("--merge_ios", type=float, default=0.7, help="Cross-tile polygon NMS intersection/smaller threshold")
    p.add_argument("--format", choices=["gpkg", "geojson"], default="gpkg")
    p.add_argument("--no_mosaic", action="store_true")
    p.add_argument("--save_json", action="store_true", help="Also dump raw per-tile predictions as JSON")
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def mode_kwargs(args):
    if args.mode == "plain":
        return {"score_threshold": args.model_score_threshold}
    if args.mode == "tta":
        return {"score_threshold": args.model_score_threshold, "nms_threshold": args.nms_threshold}
    return {
        "max_iterations": args.max_iterations,
        "score_threshold": args.model_score_threshold,
        "mask_threshold": args.mask_threshold,
        "tta_nms_threshold": args.nms_threshold,
        "global_nms_threshold": args.nms_threshold,
        "duplicate_iou_threshold": args.nms_threshold,
    }


def main():
    args = get_args()
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "run_args.yaml"), "w") as f:
        yaml.safe_dump(vars(args), f, sort_keys=False)

    ref_hist = load_reference_hist(args.hist_ref) if args.hist_ref else None
    model = load_pretrained_maskrcnn_model(args.model_path)
    loader = create_predict_loader(
        args.data_path, args.batch_size, args.num_workers,
        oam_normalization=not args.no_normalize, ref_hist=ref_hist,
    )

    # 1. Inference
    preds = predict(
        model, loader,
        score_threshold=args.score_threshold,
        mask_threshold=args.mask_threshold,
        filter_tree_groups=True,
        device=args.device,
        mode=args.mode,
        mode_kwargs=mode_kwargs(args),
    )
    if args.save_json:
        save_preds_json(preds, os.path.join(args.out_dir, "predictions.json"))

    # 2. Per-tile georeferenced export
    export_predictions_geo(preds, os.path.join(args.out_dir, "tiles"), file_format=args.format)

    # 3. Reverse tiling
    tile_paths = [os.path.join(args.data_path, t) for t in list_tiles(args.data_path)]
    merged_path = os.path.join(args.out_dir, f"merged.{args.format}")
    merge_tile_predictions(
        preds, tile_paths,
        iou_threshold=args.merge_iou, ios_threshold=args.merge_ios,
        output_path=merged_path,
    )
    print(f"Merged crowns -> {merged_path}")
    if not args.no_mosaic:
        mosaic_path = mosaic_tiles(tile_paths, os.path.join(args.out_dir, "mosaic.tif"))
        print(f"Mosaic -> {mosaic_path}")


if __name__ == "__main__":
    main()
