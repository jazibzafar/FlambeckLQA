import os

import numpy as np
import rasterio
from torch.utils.data import Dataset, DataLoader

from LQApy.preprocess import OAM_NORM_MEAN, OAM_NORM_STDV, preprocess_tile  # noqa: F401 (re-exported)


def collate_fn(batch):
    return tuple(zip(*batch))


def list_tiles(data_path):
    """Sorted list of .tif tiles in a directory."""
    return sorted(t for t in os.listdir(data_path) if t.lower().endswith((".tif", ".tiff")))


class MinimalPredictTifDataset(Dataset):
    """
    Georeferenced RGB tiles for prediction.

    Returns (tensor [3, H, W], metadata) where metadata holds tile_name, path,
    transform, crs, width, height.
    """

    def __init__(self, data_path, oam_normalize=True, ref_hist=None):
        self.data_path = data_path
        self.predict_tile_list = list_tiles(data_path)
        self.oam_normalize = oam_normalize
        self.ref_hist = ref_hist

    def __len__(self):
        return len(self.predict_tile_list)

    def __getitem__(self, idx):
        tile_name = self.predict_tile_list[idx]
        path = os.path.join(self.data_path, tile_name)
        with rasterio.open(path) as src:
            transform = src.transform
            crs = src.crs
            arr = src.read(indexes=[1, 2, 3])  # [3, H, W]
        if arr.dtype != np.uint8:
            raise ValueError(f"{tile_name}: expected uint8 tiles, got {arr.dtype}")
        tile = preprocess_tile(arr.transpose(1, 2, 0), ref_hist=self.ref_hist, normalize=self.oam_normalize)
        metadata = {
            "tile_name": tile_name,
            "path": path,
            "transform": transform,
            "crs": crs,
            "height": arr.shape[1],
            "width": arr.shape[2],
        }
        return tile, metadata


def create_predict_loader(data_path, batch_size, num_workers, oam_normalization=False, ref_hist=None):
    """
    Create a dataloader over a directory of prediction tiles.
    :param data_path: full/path/to/prediction/data/directory/
    :param ref_hist: optional (3, 256) reference histogram for histogram matching
    :return: dataloader
    """
    dataset = MinimalPredictTifDataset(data_path, oam_normalization, ref_hist)
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_fn,
    )
