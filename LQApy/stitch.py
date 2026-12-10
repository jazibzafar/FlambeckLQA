"""
Reverse tiling: merge per-tile crown predictions into one layer and mosaic the tiles.

Overlapping tiles see the same crowns twice, and crowns crossing a tile edge
come out truncated. Merging happens in two steps:

A. Core assignment. Each detection is kept only by the tile in which its
   centroid lies farthest from the tile edge. On a regular grid this is the
   tile's "core" (its footprint shrunk by overlap/2 towards each neighbour);
   on the outer border, or next to a missing tile, the tile keeps its full
   extent. This removes duplicates and the truncated copies cut by tile edges.
B. Polygon NMS across tiles. Leftover duplicates whose centroids landed in
   different cores are suppressed by polygon IoU or intersection-over-smaller,
   keeping the higher-scoring polygon.
"""
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.merge import merge as rio_merge
from shapely.geometry import box as shapely_box

from LQApy.utils import tile_preds_to_gdf, write_gdf


# ---------------------------------------------------------
# Tile index
# ---------------------------------------------------------

def _min_positive_step(values):
    steps = np.diff(np.unique(values))
    steps = steps[steps > 0]
    return int(steps.min()) if len(steps) else None


def build_tile_index(tile_paths):
    """
    Read each tile's georeference (no pixels) and lay the tiles out on a grid.

    Returns (GeoDataFrame, info), where the GeoDataFrame has columns tile, path,
    col, row, width, height and a footprint geometry, and info holds
    res, tile_size, stride_px and overlap_px.
    """
    records = []
    crs = None
    for path in tile_paths:
        with rasterio.open(path) as src:
            if crs is None:
                crs = src.crs
            elif src.crs != crs:
                raise ValueError(f"{path}: CRS {src.crs} differs from {crs}")
            records.append({
                "tile": os.path.basename(path),
                "path": path,
                "width": src.width,
                "height": src.height,
                "res_x": src.transform.a,
                "res_y": -src.transform.e,
                "x0": src.transform.c,
                "y0": src.transform.f,
                "geometry": shapely_box(*src.bounds),
            })
    if not records:
        raise ValueError("No tiles given.")

    index = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
    res_x, res_y = index["res_x"].iloc[0], index["res_y"].iloc[0]
    if not (np.allclose(index["res_x"], res_x) and np.allclose(index["res_y"], res_y)):
        raise ValueError("Tiles have different pixel sizes.")

    # Pixel offsets of each tile origin relative to the top-left tile
    off_x = np.rint((index["x0"] - index["x0"].min()) / res_x).astype(int)
    off_y = np.rint((index["y0"].max() - index["y0"]) / res_y).astype(int)
    stride_x = _min_positive_step(off_x) or int(index["width"].iloc[0])
    stride_y = _min_positive_step(off_y) or int(index["height"].iloc[0])
    index["col"] = off_x // stride_x
    index["row"] = off_y // stride_y

    info = {
        "res": (float(res_x), float(res_y)),
        "tile_size": (int(index["width"].iloc[0]), int(index["height"].iloc[0])),
        "stride_px": (stride_x, stride_y),
        "overlap_px": (int(index["width"].iloc[0]) - stride_x, int(index["height"].iloc[0]) - stride_y),
        "n_cols": int(index["col"].max()) + 1,
        "n_rows": int(index["row"].max()) + 1,
    }
    index = index.drop(columns=["res_x", "res_y", "x0", "y0"])
    return index, info


# ---------------------------------------------------------
# Step A: core assignment
# ---------------------------------------------------------

def _edge_distance(points, footprints):
    """Distance from each point to the nearest edge of its paired (axis-aligned) footprint."""
    px, py = shapely.get_x(points), shapely.get_y(points)
    b = shapely.bounds(footprints)  # minx, miny, maxx, maxy
    return np.minimum.reduce([px - b[:, 0], b[:, 2] - px, py - b[:, 1], b[:, 3] - py])


def assign_to_core(preds, tile_index):
    """
    Keep each detection only if its own tile is, among all tiles containing its
    centroid, the one where the centroid is farthest from the edge.

    preds: GeoDataFrame with a "tile" column matching tile_index["tile"].
    """
    if len(preds) == 0:
        return preds.copy()
    missing = set(preds["tile"]) - set(tile_index["tile"])
    if missing:
        raise ValueError(f"Predictions reference tiles not in the tile index: {sorted(missing)[:5]}")

    points = preds.geometry.representative_point().values
    tile_pos = pd.Series(np.arange(len(tile_index)), index=tile_index["tile"].values)
    own = tile_pos.loc[preds["tile"].values].to_numpy()
    footprints = tile_index.geometry.values

    own_dist = _edge_distance(points, footprints[own])

    # Best edge distance over every tile that contains the centroid
    tree = shapely.STRtree(footprints)
    det_idx, tile_idx = tree.query(points, predicate="intersects")
    best = np.full(len(preds), -np.inf)
    dists = _edge_distance(points[det_idx], footprints[tile_idx])
    np.maximum.at(best, det_idx, dists)

    # Ties (centroid exactly on a core boundary) go to the tile listed first in the index
    best_tile = np.full(len(preds), np.iinfo(np.int64).max)
    is_best = np.isclose(dists, best[det_idx])
    np.minimum.at(best_tile, det_idx[is_best], tile_idx[is_best])

    keep = np.isclose(own_dist, best) & (own == best_tile)
    return preds[keep].copy()


# ---------------------------------------------------------
# Step B: polygon NMS
# ---------------------------------------------------------

def polygon_nms(preds, iou_threshold=0.5, ios_threshold=0.7, class_aware=True, cross_tile_only=True):
    """
    Greedy, score-ordered NMS on polygons.

    A detection is suppressed by a higher-scoring kept one if their polygon
    IoU >= iou_threshold or intersection / smaller area >= ios_threshold.
    cross_tile_only: only compare detections from different tiles (within-tile
    duplicates were already handled by box NMS during inference).
    """
    if len(preds) == 0:
        return preds.copy()
    preds = preds.sort_values("score", ascending=False).reset_index(drop=True)
    geoms = preds.geometry.values
    areas = shapely.area(geoms)

    tree = shapely.STRtree(geoms)
    i, j = tree.query(geoms, predicate="intersects")
    pair = i < j  # i has the higher (or equal) score since rows are sorted
    if class_aware:
        pair &= preds["label"].values[i] == preds["label"].values[j]
    if cross_tile_only:
        pair &= preds["tile"].values[i] != preds["tile"].values[j]
    i, j = i[pair], j[pair]

    inter = shapely.area(shapely.intersection(geoms[i], geoms[j]))
    union = areas[i] + areas[j] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    smaller = np.minimum(areas[i], areas[j])
    ios = np.divide(inter, smaller, out=np.zeros_like(inter), where=smaller > 0)
    overlapping = (iou >= iou_threshold) | (ios >= ios_threshold)
    i, j = i[overlapping], j[overlapping]

    suppressors = {}
    for a, b in zip(i, j):
        suppressors.setdefault(b, []).append(a)

    keep = np.ones(len(preds), dtype=bool)
    for idx in range(len(preds)):  # descending score order
        if any(keep[s] for s in suppressors.get(idx, ())):
            keep[idx] = False
    return preds[keep].copy()


# ---------------------------------------------------------
# Public API
# ---------------------------------------------------------

def _to_gdf(predictions):
    """Accept a pred_list (collect_preds_geo output), a list of GPKG/GeoJSON paths, or a GeoDataFrame."""
    if isinstance(predictions, gpd.GeoDataFrame):
        return predictions.copy()
    if not predictions:
        raise ValueError("No predictions given.")
    if isinstance(predictions[0], str):
        frames = [gpd.read_file(p) for p in predictions]
    else:
        frames = [tile_preds_to_gdf(t) for t in predictions]
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return gpd.GeoDataFrame(columns=["tile", "label", "score", "geometry"], geometry="geometry")
    crs = frames[0].crs
    return gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry", crs=crs)


def merge_tile_predictions(
    predictions,
    tile_paths,
    iou_threshold=0.5,
    ios_threshold=0.7,
    class_aware=True,
    output_path=None,
    verbose=True,
):
    """
    Merge per-tile predictions from overlapping tiles into one de-duplicated layer.

    predictions: pred_list from LQApy.predict.predict, a list of per-tile
        GPKG/GeoJSON paths, or a GeoDataFrame with tile/label/score columns.
    tile_paths: paths of the tiles the predictions were made on (used for the
        tile footprints and grid layout).
    output_path: optional .gpkg/.geojson to write.
    Returns the merged GeoDataFrame.
    """
    tile_index, info = build_tile_index(tile_paths)
    preds = _to_gdf(predictions)
    if preds.crs is not None and tile_index.crs is not None and preds.crs != tile_index.crs:
        preds = preds.to_crs(tile_index.crs)

    n_in = len(preds)
    cored = assign_to_core(preds, tile_index)
    merged = polygon_nms(cored, iou_threshold, ios_threshold, class_aware=class_aware)

    merged = merged.reset_index(drop=True)
    merged["tile_det_id"] = merged["id"] if "id" in merged else None
    merged["id"] = np.arange(1, len(merged) + 1)
    merged["area_m2"] = merged.geometry.area
    merged = merged.set_crs(tile_index.crs, allow_override=True)

    if verbose:
        print(
            f"Tiles: {len(tile_index)} ({info['n_cols']}x{info['n_rows']} grid), "
            f"stride {info['stride_px']} px, overlap {info['overlap_px']} px"
        )
        print(f"Detections: {n_in} per-tile -> {len(cored)} after core assignment -> {len(merged)} after polygon NMS")

    if output_path is not None:
        write_gdf(merged, output_path)
    return merged


def mosaic_tiles(tile_paths, output_path, nodata=255):
    """Stitch overlapping georeferenced tiles back into one GeoTIFF (first tile wins in overlaps)."""
    with rasterio.open(tile_paths[0]) as src:
        count = src.count
        dtype = src.dtypes[0]
    rio_merge(
        list(tile_paths),
        nodata=nodata,
        dst_path=output_path,
        dst_kwds={
            "driver": "GTiff",
            "count": count,
            "dtype": dtype,
            "tiled": True,
            "blockxsize": 512,
            "blockysize": 512,
            "compress": "deflate",
            "predictor": 2,
            "BIGTIFF": "IF_SAFER",
        },
    )
    return output_path
