# %% 1. IMPORTS

from pathlib import Path
import yaml
import math

import numpy as np
import rasterio
import geopandas as gpd

from rasterio.mask import mask
from rasterio.warp import reproject
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.windows import Window
from scipy.interpolate import griddata

# %% 2. Documentation and directory


def save_yaml(data, output_path):
  """
  Save dictionary to a YAML file.
  """

  output_path.parent.mkdir(
    parents=True,
    exist_ok=True
  )

  with open(
    output_path,
    "w",
    encoding="utf-8"
  ) as file:
    
    yaml.safe_dump(
      data,
      file,
      sort_keys=False,
      allow_unicode=True
    )


def setup_directories(params):
  """
  Create output folders.
  """

  output_dir = Path(
    params["output_dir"]
  )

  output_dir.mkdir(
    parents=True,
    exist_ok=True
  )

  params["output_dir"] = str(output_dir)

  return output_dir


# %% 3. functions
def clip_raster_to_buffered_polygon(params):
    """
    Buffer polygon and clip raster.
    Additionally creates a binary mask:
    1 = inside buffered polygon
    0 = outside buffered polygon
    """

    input_tif = Path(params["input_tif"])
    polygon_file = Path(params["polygon_file"])

    output_file = (
        Path(params["output_dir"])
        / "01_clipped.tif"
    )

    mask_file = (
        Path(params["output_dir"])
        / "01_buffer_mask.tif"
    )

    polygons = gpd.read_file(polygon_file)

    with rasterio.open(input_tif) as src:

        polygons = polygons.to_crs(src.crs)

        polygons["geometry"] = polygons.buffer(
            params["buffer_distance"]
        )

        shapes = [
            geom.__geo_interface__
            for geom in polygons.geometry
        ]

        # Clip raster
        clipped, transform = mask(
            src,
            shapes,
            crop=True,
            nodata=params["source_nodata"]
        )

        profile = src.profile.copy()

        profile.update(
            height=clipped.shape[1],
            width=clipped.shape[2],
            transform=transform,
            nodata=params["source_nodata"],
            BIGTIFF="YES",
            compress="DEFLATE",
            tiled=True
        )

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            dst.write(clipped)

        # Create binary mask
        inside_mask, _ = mask(
            src,
            shapes,
            crop=True,
            filled=False
        )

        inside_mask = ~inside_mask.mask[0]

        mask_profile = profile.copy()

        mask_profile.update(
            count=1,
            dtype="uint8",
            nodata=0
        )

        with rasterio.open(
            mask_file,
            "w",
            **mask_profile
        ) as dst:

            dst.write(
                inside_mask.astype(np.uint8),
                1
            )

    params["clipped_raster"] = str(output_file)
    params["buffer_mask"] = str(mask_file)

    return params


def resample_to_target_gsd(params):
    """
    Resample raster and buffer mask to target GSD.
    """

    input_file = Path(params["clipped_raster"])

    output_file = (
        Path(params["output_dir"])
        / "02_resampled.tif"
    )

    mask_file = Path(params["buffer_mask"])

    output_mask = (
        Path(params["output_dir"])
        / "02_buffer_mask.tif"
    )

    target_res = params["target_resolution"]

    with rasterio.open(input_file) as src:

        bounds = src.bounds

        width = math.ceil(
            (bounds.right - bounds.left) / target_res
        )

        height = math.ceil(
            (bounds.top - bounds.bottom) / target_res
        )

        transform = from_origin(
            bounds.left,
            bounds.top,
            target_res,
            target_res
        )

        profile = src.profile.copy()

        profile.update(
            width=width,
            height=height,
            transform=transform,
            BIGTIFF="YES",
            compress="DEFLATE",
            tiled=True
        )

        # Resample RGB raster
        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            for band in range(1, src.count + 1):

                reproject(
                    source=rasterio.band(src, band),
                    destination=rasterio.band(dst, band),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=src.crs,
                    src_nodata=params["source_nodata"],
                    dst_nodata=params["source_nodata"],
                    resampling=Resampling.cubic
                )

        # Resample binary buffer mask
        with rasterio.open(mask_file) as mask_src:

            mask_data = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            reproject(
                source=rasterio.band(mask_src, 1),
                destination=mask_data,
                src_transform=mask_src.transform,
                src_crs=mask_src.crs,
                dst_transform=transform,
                dst_crs=src.crs,
                resampling=Resampling.nearest
            )

            mask_profile = profile.copy()

            mask_profile.update(
                count=1,
                dtype="uint8",
                nodata=0
            )

            with rasterio.open(
                output_mask,
                "w",
                **mask_profile
            ) as dst:

                dst.write(mask_data, 1)

    params["resampled_raster"] = str(output_file)
    params["buffer_mask_resampled"] = str(output_mask)

    return params

def convert_uint16_to_uint8(params):
    """
    Convert UInt16 raster to UInt8.

    NoData:
    65535 -> 255
    """

    input_file = Path(
        params["interpolated_raster"]
    )

    output_file = (
        Path(params["output_dir"])
        / "05_uint8.tif"
    )

    source_nodata = params["source_nodata"]
    target_nodata = params["target_nodata"]

    with rasterio.open(input_file) as src:

        profile = src.profile.copy()

        profile.update(
            dtype="uint8",
            nodata=target_nodata
        )

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            for band in range(1, src.count + 1):

                data = src.read(band)

                valid = data != source_nodata

                scaled = np.full(
                    data.shape,
                    target_nodata,
                    dtype=np.uint8
                )

                if np.any(valid):

                    values = data[valid].astype(np.float32)

                    min_val = values.min()
                    max_val = values.max()

                    if max_val > min_val:

                        scaled_values = (
                            (values - min_val)
                            / (max_val - min_val)
                        ) * 254

                        scaled[valid] = np.clip(
                            np.rint(scaled_values),
                            0,
                            254
                        ).astype(np.uint8)

                    else:
                        scaled[valid] = 0

                dst.write(scaled, band)

    params["uint8_raster"] = str(output_file)

    return params



def create_nodata_mask(params):

    input_file = Path(
        params["resampled_raster"]
    )

    output_file = (
        Path(params["output_dir"])
        / "03_nodata_mask.tif"
    )

    with rasterio.open(input_file) as src:

        data = src.read(1)

        mask = (
            data == params["source_nodata"]
        ).astype(np.uint8)

        profile = src.profile.copy()

        profile.update(
            dtype="uint8",
            count=1,
            nodata=0
        )

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            dst.write(mask, 1)

    params["nodata_mask"] = str(
        output_file
    )

    return params

# #alle 3 Bänder zusammen betrachtet:

def fill_nodata_cubic_rgb(
    data,
    nodata_value,
    inside_mask
):
    """
    Interpolate NoData pixels in all RGB bands.

    Only interpolate NoData pixels inside the buffered polygon.

    Input shape: (bands, rows, cols)
    """

    bands, height, width = data.shape

    # Pixels with valid values in at least one RGB band
    valid = (
        ~np.all(data == nodata_value, axis=0)
        & inside_mask
    )

    # NoData pixels inside buffered polygon
    missing = (
        np.all(data == nodata_value, axis=0)
        & inside_mask
    )

    # Nothing to interpolate
    if not np.any(missing):
        return data.astype(np.float32)

    rows, cols = np.indices((height, width))

    known_points = np.column_stack(
        (
            rows[valid],
            cols[valid]
        )
    )

    missing_points = np.column_stack(
        (
            rows[missing],
            cols[missing]
        )
    )

    if missing_points.shape[0] > 500000:
        raise ValueError(
            "Too many NoData pixels for cubic interpolation."
        )

    result = data.astype(np.float32)

    # Interpolate each RGB band using the same spatial positions
    for band in range(bands):

        known_values = data[band][valid]

        interpolated = griddata(
            known_points,
            known_values,
            missing_points,
            method="cubic"
        )

        # Replace NaN with nearest neighbour
        nan_mask = np.isnan(interpolated)

        if np.any(nan_mask):

            interpolated[nan_mask] = griddata(
                known_points,
                known_values,
                missing_points[nan_mask],
                method="nearest"
            )

        # Write interpolated values only inside buffered polygon
        result[band][missing] = interpolated

    return result


def fill_nodata_values(params):

    if not params["fill_nodata"]:
        return params

    input_file = Path(
        params["resampled_raster"]
    )

    output_file = (
        Path(params["output_dir"])
        / "04_interpolated.tif"
    )

    mask_file = Path(
        params["buffer_mask_resampled"]
    )

    with rasterio.open(input_file) as src:

        data = src.read().astype(np.float32)

        profile = src.profile.copy()

        profile.update(
            dtype="uint16",
            BIGTIFF="YES",
            compress="DEFLATE",
            tiled=True
        )

        # Read buffer mask
        with rasterio.open(mask_file) as mask_src:

            inside_mask = mask_src.read(1) == 1

        # RGB interpolation only inside buffered polygon
        interpolated = fill_nodata_cubic_rgb(
            data,
            params["source_nodata"],
            inside_mask
        )

        # Round interpolated values
        interpolated = np.rint(interpolated)

        # Limit values to UInt16 range
        interpolated = np.clip(
            interpolated,
            0,
            65534
        )

        interpolated = interpolated.astype(np.uint16)

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            dst.write(interpolated)

    params["interpolated_raster"] = str(output_file)

    return params

def create_tiles(params):

    input_file = Path(
        params["uint8_raster"]
    )

    tile_folder = (
        Path(params["output_dir"])
        / "tiles"
    )

    tile_folder.mkdir(
        exist_ok=True
    )

    tile_size = params[
        "tile_size"
    ]

    overlap = int(
        tile_size
        * params[
            "tile_overlap_percent"
        ]
        / 100
    )

    stride = (
        tile_size
        - overlap
    )

    tile_count = 0

    with rasterio.open(
        input_file
    ) as src:

        profile = src.profile.copy()

        for row in range(
            0,
            src.height,
            stride
        ):

            for col in range(
                0,
                src.width,
                stride
            ):

                width = min(
                    tile_size,
                    src.width - col
                )

                height = min(
                    tile_size,
                    src.height - row
                )

                window = Window(
                    col,
                    row,
                    width,
                    height
                )

                data = src.read(
                    window=window
                )

                tile = np.full(
                    (
                        src.count,
                        tile_size,
                        tile_size
                    ),
                    params["target_nodata"],
                    dtype=np.uint8
                )

                tile[
                    :,
                    :height,
                    :width
                ] = data

                tile_count += 1

                transform = (
                    src.window_transform(
                        window
                    )
                )

                profile.update(
                    width=tile_size,
                    height=tile_size,
                    transform=transform
                )

                output_tile = (
                    tile_folder
                    /
                    f"tile_{tile_count:05d}.tif"
                )

                with rasterio.open(
                    output_tile,
                    "w",
                    **profile
                ) as dst:

                    dst.write(
                        tile
                    )

    params["tile_folder"] = str(
        tile_folder
    )

    params["tile_count"] = tile_count

    return params

# %% 4. PARAMETER CATALOG

PARAMS = {
  
    # Input data
    "input_tif":
        r"P:\projects\Flambeck\raster\flambeck_rgb_raw_v1.tif",
    
    "polygon_file":
        r"P:\projects\Flambeck\Marie\Baumkronenpunkte_SAM\Preprocessing\AoI.gpkg",
    
    # Output
    "output_dir":
        r"C:\Users\AWF\Documents\Masterarbeit Marie\pre_tree_crowns",
    
    # Buffer around AOI polygon [m]
    "buffer_distance":
        5.0,
    
    # Original UInt16 NoData value
    "source_nodata":
        65535,
    
    # UInt8 NoData value
    "target_nodata":
        255,
    
    # Target ground sampling distance [m]
    "target_resolution":
        0.1,

    # NoData interpolation
    "fill_nodata": True,

    # cubic or lanczos
    "interpolation_method": "cubic",

    # Tiling
    "tile_size": 1024,

    # 30 % overlap
    "tile_overlap_percent": 30,
}



# %% 5. EXECUTE WORKFLOW
def execute_workflow(params):

    print("\n===== CLIPPING =====")
    clip_raster_to_buffered_polygon(params)

    print("\n===== RESAMPLING =====")
    resample_to_target_gsd(params)

    print("\n===== NODATA MASK =====")
    create_nodata_mask(params)

    print("\n===== INTERPOLATION =====")
    fill_nodata_values(params)

    print("\n===== UINT8 CONVERSION =====")
    convert_uint16_to_uint8(params)

    print("\n===== TILING =====")
    create_tiles(params)

    print("\n===== WORKFLOW COMPLETED =====")

    return params


if __name__ == "__main__":

    setup_directories(
        PARAMS
    )

    save_yaml(
        PARAMS,
        Path(
            PARAMS["output_dir"]
        )
        / "parameter_catalog.yaml"
    )

    execute_workflow(
        PARAMS
    )
