import numpy as np
import torch
from pyproj import CRS
from tqdm import tqdm

from LQApy.geo_utils import mask_to_polygons, pixel_to_geo
from LQApy.inference import run_model


def collect_preds_geo(outputs, metadata, score_threshold=0.5, mask_threshold=0.5, filter_tree_groups=True):
    """
        Filter Mask R-CNN predictions and create georeferenced annotations.

        Parameters
        ----------
        meta : dict
            Geospatial metadata containing:
                - tile_names
                - transform (or tranform)
                - crs
            provided as lists containing one entry per tile.
        outputs : list
            Mask R-CNN prediction outputs.
        score_threshold : float
            Minimum confidence score to retain an annotation.
        filter_tree_groups : bool
            If True, filter out tree group predictions (label 1).
        mask_threshold : float
            Threshold for converting predicted mask probabilities to binary masks.
        Returns
        -------
        list
            Dictionary for each tile containing georeferenced annotations.
    """
    assert len(metadata) == len(outputs), "len(meta) /= len(outputs)"

    pred_list = []
    for i, (current_meta, current_output) in enumerate(zip(metadata, outputs)):
        tile_name = current_meta["tile_name"]
        transform = current_meta["transform"]
        crs = CRS.from_user_input(current_meta["crs"])

        boxes = current_output["boxes"]
        labels = current_output["labels"]
        scores = current_output["scores"]
        masks = current_output["masks"]

        annotations = []
        for box, label, score, mask in zip(boxes, labels, scores, masks):
            # Convert tensors to Python/NumPy objects
            label = int(label.detach().cpu().item())
            score = float(score.detach().cpu().item())

            # Filter tree groups
            if filter_tree_groups and label == 1:
                continue

            # Filter low-confidence predictions
            if score < score_threshold:
                continue

            box = box.detach().cpu().numpy()
            mask = mask.detach().cpu().numpy()[0]  # Mask shape: [1, H, W]
            mask_binary = (mask >= mask_threshold).astype(np.uint8)
            # Extract polygons in pixel coordinates
            segmentation = mask_to_polygons(mask_binary)
            if len(segmentation) == 0:
                continue

            # Convert segmentation polygons to geographic coordinates
            segmentation_geo = [pixel_to_geo(poly, transform) for poly in segmentation]
            x1, y1, x2, y2 = box
            bbox_geo = [
                list(transform * (x1, y1)),
                list(transform * (x2, y1)),
                list(transform * (x2, y2)),
                list(transform * (x1, y2)),
            ]
            # Pixel area
            area = float(mask_binary.sum())
            annotations.append({
                "id": len(annotations) + 1,
                "label": label,
                "score": score,
                # Original pixel coordinates
                "box": box.tolist(),
                "segmentation": segmentation,
                # Geographic coordinates
                "bbox_geo": bbox_geo,
                "segmentation_geo": segmentation_geo,
                "area": area,
            })
        pred_list.append({
            "tile": tile_name,
            "crs": crs.to_string(),
            "transform": list(transform)[:6],
            "num_detections": len(annotations),
            "annotations": annotations,
        })
    return pred_list


def predict(
    pred_model,
    pred_loader,
    score_threshold=0.5,
    mask_threshold=0.5,
    filter_tree_groups=True,
    device="cuda",
    mode="plain",
    mode_kwargs=None,
):
    """
    Predict boxes and masks for every tile in the loader and georeference them.
    :param pred_model: loaded Mask R-CNN
    :param pred_loader: dataloader from create_predict_loader
    :param score_threshold: minimum box score kept in the output annotations
    :param mask_threshold: threshold for binarizing masks
    :param filter_tree_groups: drop tree-group predictions (label 1)
    :param device: "cuda" if available, else "cpu"
    :param mode: "plain" | "tta" | "iterative" (see LQApy.inference.run_model)
    :param mode_kwargs: dict of extra arguments for the chosen inference mode
        (e.g. its own pre-merge score_threshold)
    :return: list of per-tile prediction dicts (see collect_preds_geo)
    """
    mode_kwargs = mode_kwargs or {}
    pred_model.to(device)
    pred_model.eval()

    preds = []
    for images, metadata in tqdm(pred_loader, desc=f"Predicting ({mode})"):
        outputs = []
        for image in images:
            output = run_model(pred_model, image.to(device), mode=mode, **mode_kwargs)
            outputs.append({k: v.cpu() for k, v in output.items()})
        preds.extend(collect_preds_geo(outputs, metadata, score_threshold, mask_threshold, filter_tree_groups))
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return preds
