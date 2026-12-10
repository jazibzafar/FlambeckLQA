"""Tile preprocessing: histogram matching and normalization."""
import numpy as np
import torch
import yaml
from torchvision.transforms import Normalize

OAM_NORM_MEAN = [0.4519094796444375, 0.46631762029216894, 0.36423604965610323]
OAM_NORM_STDV = [0.23539068291108825, 0.2267043341867209, 0.2203186645671427]


def load_reference_hist(yaml_path):
    """Load a reference RGB histogram (as written by LoRA4TCD) into a (3, 256) array."""
    with open(yaml_path) as f:
        data = yaml.safe_load(f)
    hist = data["hist"]
    return np.vstack([hist["red"], hist["green"], hist["blue"]]).astype(np.float64)


def match_rgb_histogram_with_exclusions(target_image, ref_hist, exclude_values=None):
    """
    Match an RGB image's histogram to a reference histogram, ignoring given pixel values.

    target_image: (H, W, 3) array, uint8 or float in [0, 1].
    ref_hist: array of size 768 or shape (3, 256) / (256, 3).
    exclude_values: values ignored in both histograms and left unchanged in the
        output (e.g. [0, 255] for nodata).
    """
    if exclude_values is None:
        exclude_values = []

    target_image = np.asarray(target_image)
    if np.issubdtype(target_image.dtype, np.floating) and target_image.max() <= 1.0:
        target_image = (target_image * 255).astype(np.uint8)
    original_dtype = target_image.dtype

    ref_hist = np.asarray(ref_hist, dtype=np.float64)
    if ref_hist.size == 768:
        ref_hist = ref_hist.reshape(3, 256)
    elif ref_hist.shape == (256, 3):
        ref_hist = ref_hist.T

    num_bins = 256
    ref_pixels = np.arange(num_bins, dtype=np.float64)
    excluded = [int(v) for v in exclude_values if 0 <= v < num_bins]

    matched_channels = []
    for i in range(3):
        channel_hist = ref_hist[i].copy()
        target_channel = target_image[..., i]

        target_h, _ = np.histogram(target_channel.ravel(), bins=num_bins, range=(0, num_bins))
        channel_hist[excluded] = 0
        target_h[excluded] = 0

        target_cdf = np.cumsum(target_h).astype(np.float64)
        if target_cdf[-1] > 0:
            target_cdf /= target_cdf[-1]

        ref_cdf = np.cumsum(channel_hist)
        if ref_cdf[-1] > 0:
            ref_cdf /= ref_cdf[-1]
        else:
            ref_cdf = np.linspace(0, 1, num_bins)

        mapping = np.interp(target_cdf, ref_cdf, ref_pixels)
        pixel_idxs = target_channel.clip(0, num_bins - 1).astype(int)
        matched = mapping[pixel_idxs]
        for val in excluded:
            matched[target_channel == val] = val
        matched_channels.append(np.clip(matched, 0, num_bins - 1))

    return np.stack(matched_channels, axis=-1).astype(original_dtype)


_NORMALIZE = Normalize(mean=OAM_NORM_MEAN, std=OAM_NORM_STDV)


def preprocess_tile(arr_hwc, ref_hist=None, normalize=True, exclude_values=(0, 255)):
    """
    Convert an (H, W, 3) uint8 tile into a model-ready float tensor [3, H, W].

    ref_hist: optional (3, 256) reference histogram for histogram matching.
    normalize: apply OAM mean/std normalization.
    """
    arr = np.asarray(arr_hwc)
    if ref_hist is not None:
        arr = match_rgb_histogram_with_exclusions(arr, ref_hist, exclude_values=list(exclude_values))
    tensor = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float() / 255.0
    if normalize:
        tensor = _NORMALIZE(tensor)
    return tensor
