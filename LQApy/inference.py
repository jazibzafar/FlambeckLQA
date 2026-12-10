"""Mask R-CNN inference strategies: plain, test-time augmentation (TTA), and iterative TTA."""
import torch
from torchvision.ops import batched_nms, box_iou

TTA_TRANSFORMS = ("identity", "hflip", "vflip", "hvflip")
INFERENCE_MODES = ("plain", "tta", "iterative")


# ---------------------------------------------------------
# TTA transforms and their inverses
# ---------------------------------------------------------

def apply_tta(image, transform):
    """image: Tensor [C, H, W]."""
    if transform == "identity":
        return image
    if transform == "hflip":
        return torch.flip(image, dims=[-1])
    if transform == "vflip":
        return torch.flip(image, dims=[-2])
    if transform == "hvflip":
        return torch.flip(image, dims=[-2, -1])
    raise ValueError(f"Unknown transform: {transform}")


def invert_tta_boxes(boxes, transform, height, width):
    """Map xyxy boxes predicted on a transformed image back to original coordinates."""
    boxes = boxes.clone()
    if transform in ("hflip", "hvflip"):
        x1 = width - boxes[:, 2]
        x2 = width - boxes[:, 0]
        boxes[:, 0] = x1
        boxes[:, 2] = x2
    if transform in ("vflip", "hvflip"):
        y1 = height - boxes[:, 3]
        y2 = height - boxes[:, 1]
        boxes[:, 1] = y1
        boxes[:, 3] = y2
    return boxes


def invert_tta_masks(masks, transform):
    """masks: Tensor [N, 1, H, W]. Flips are their own inverse."""
    if transform == "identity":
        return masks
    return apply_tta(masks, transform)


# ---------------------------------------------------------
# Merging helpers
# ---------------------------------------------------------

def empty_prediction(height, width, device="cpu"):
    return {
        "boxes": torch.empty((0, 4), device=device),
        "labels": torch.empty(0, dtype=torch.int64, device=device),
        "scores": torch.empty(0, device=device),
        "masks": torch.empty((0, 1, height, width), device=device),
    }


def merge_predictions(predictions, nms_threshold=0.5):
    """Merge a list of Mask R-CNN prediction dicts with class-aware box NMS. Returns None if empty."""
    predictions = [p for p in predictions if p is not None and len(p["boxes"]) > 0]
    if not predictions:
        return None
    merged = {k: torch.cat([p[k] for p in predictions]) for k in ("boxes", "labels", "scores", "masks")}
    keep = batched_nms(merged["boxes"], merged["scores"], merged["labels"], nms_threshold)
    return {k: v[keep] for k, v in merged.items()}


def filter_predictions(prediction, score_threshold=0.0, exclude_label=None):
    keep = prediction["scores"] >= score_threshold
    if exclude_label is not None:
        keep &= prediction["labels"] != exclude_label
    return {k: v[keep] for k, v in prediction.items()}


def filter_previous_detections(prediction, previous_boxes, previous_labels, iou_threshold=0.5):
    """Drop predictions overlapping (same class, box IoU >= threshold) with earlier detections."""
    if len(previous_boxes) == 0 or len(prediction["boxes"]) == 0:
        return prediction
    iou = box_iou(prediction["boxes"], previous_boxes)
    same_class = prediction["labels"][:, None] == previous_labels[None, :]
    keep = ~((iou >= iou_threshold) & same_class).any(dim=1)
    return {k: v[keep] for k, v in prediction.items()}


# ---------------------------------------------------------
# Inference strategies
# ---------------------------------------------------------

@torch.inference_mode()
def predict_plain(model, image, score_threshold=0.05, exclude_label=None):
    """Single forward pass. image: Tensor [C, H, W] on the model's device."""
    prediction = model([image])[0]
    return filter_predictions(prediction, score_threshold, exclude_label)


@torch.inference_mode()
def predict_tta(
    model,
    image,
    transforms=TTA_TRANSFORMS,
    nms_threshold=0.5,
    score_threshold=0.05,
    exclude_label=None,
):
    """Flip-based TTA: predict on each transformed image, invert, merge with class-aware NMS."""
    _, height, width = image.shape
    predictions = []
    for transform in transforms:
        prediction = model([apply_tta(image, transform)])[0]
        prediction = {
            "boxes": invert_tta_boxes(prediction["boxes"], transform, height, width),
            "labels": prediction["labels"],
            "scores": prediction["scores"],
            "masks": invert_tta_masks(prediction["masks"], transform),
        }
        predictions.append(filter_predictions(prediction, score_threshold, exclude_label))
    merged = merge_predictions(predictions, nms_threshold)
    return merged if merged is not None else empty_prediction(height, width, image.device)


@torch.inference_mode()
def iterative_mask_rcnn(
    model,
    image,
    max_iterations=3,
    transforms=TTA_TRANSFORMS,
    score_threshold=0.5,
    mask_threshold=0.5,
    tree_group_label=1,
    tta_nms_threshold=0.5,
    global_nms_threshold=0.5,
    duplicate_iou_threshold=0.5,
    mask_value=0.0,
):
    """
    Iterative Mask R-CNN inference with TTA.

    Each iteration runs TTA, keeps new detections (not already found in earlier
    iterations), then paints the detected crowns with `mask_value` so the next
    pass can find crowns that were hidden behind them. Tree-group predictions
    (`tree_group_label`) are dropped.

    image: Tensor [C, H, W], already normalized, on the model's device.
    mask_value: fill for detected crown pixels. 0.0 is the dataset mean in
        normalized space; a per-channel tensor is also accepted.
    """
    _, height, width = image.shape
    current_image = image.clone()
    all_predictions, previous_boxes, previous_labels = [], [], []

    if isinstance(mask_value, torch.Tensor):
        fill_value = mask_value.to(device=image.device, dtype=image.dtype).view(-1, 1)
    else:
        fill_value = mask_value

    for _ in range(max_iterations):
        result = predict_tta(
            model,
            current_image,
            transforms=transforms,
            nms_threshold=tta_nms_threshold,
            score_threshold=score_threshold,
            exclude_label=tree_group_label,
        )
        if previous_boxes:
            result = filter_previous_detections(
                result,
                torch.cat(previous_boxes),
                torch.cat(previous_labels),
                iou_threshold=duplicate_iou_threshold,
            )
        if len(result["boxes"]) == 0:
            break

        all_predictions.append(result)
        previous_boxes.append(result["boxes"])
        previous_labels.append(result["labels"])

        mask_region = (result["masks"][:, 0] >= mask_threshold).any(dim=0)
        if not mask_region.any():
            break
        current_image[:, mask_region] = fill_value

    final = merge_predictions(all_predictions, nms_threshold=global_nms_threshold)
    return final if final is not None else empty_prediction(height, width, image.device)


def run_model(model, image, mode="plain", **kwargs):
    """
    Run one image through the model using the chosen inference mode.

    mode: "plain" | "tta" | "iterative". kwargs go to the matching function
    (predict_plain, predict_tta, iterative_mask_rcnn).
    Returns a torchvision-style dict: boxes, labels, scores, masks.
    """
    if mode == "plain":
        return predict_plain(model, image, **kwargs)
    if mode == "tta":
        return predict_tta(model, image, **kwargs)
    if mode == "iterative":
        return iterative_mask_rcnn(model, image, **kwargs)
    raise ValueError(f"Unknown inference mode '{mode}'. Choose from {INFERENCE_MODES}.")
