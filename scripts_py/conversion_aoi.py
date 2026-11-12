# 1. IMPORTS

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

# 2. Functions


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


def clip_raster_to_buffered_polygon(params):
  """
  Buffer polygon and clip raster.
  """

  input_tif = Path(
    params["input_tif"]
  )

  polygon_file = Path(
    params["polygon_file"]
  )

  output_file = (
    Path(params["output_dir"])
    / "01_clipped.tif"
  )

  polygons = gpd.read_file(
    polygon_file
  )

  with rasterio.open(
    input_tif
  ) as src:
    
    polygons = polygons.to_crs(
      src.crs
    )

    polygons["geometry"] = (
      polygons.buffer(
        params["buffer_distance"]
      )
    )

    shapes = [
      geom.__geo_interface__
      for geom in polygons.geometry
    ]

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
      nodata=params["source_nodata"]
    )

    with rasterio.open(
      output_file,
      "w",
      **profile
    ) as dst:
      
      dst.write(
        clipped
      )

  params["clipped_raster"] = str(
    output_file
  )

  return params


def resample_to_target_gsd(params):
  """
  Resample raster to target GSD.
  """

  input_file = Path(
    params["clipped_raster"]
  )

  output_file = (
    Path(params["output_dir"])
    / "02_resampled.tif"
  )

  target_res = params[
    "target_resolution"
  ]

  with rasterio.open(
    input_file
  ) as src:
    
    bounds = src.bounds

    width = math.ceil(
      (bounds.right - bounds.left)
      / target_res
    )

    height = math.ceil(
      (bounds.top - bounds.bottom)
      / target_res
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
      transform=transform
    )

    with rasterio.open(
      output_file,
      "w",
      **profile
    ) as dst:
      
      for band in range(
        1,
        src.count + 1
      ):
      
        reproject(
            source=rasterio.band(
            src,
            band
            ),
            destination=rasterio.band(
            dst,
            band
            ),
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=transform,
            dst_crs=src.crs,
            src_nodata=params[
            "source_nodata"
            ],
            dst_nodata=params[
            "source_nodata"
            ],
            resampling=Resampling.cubic
        )

  params["resampled_raster"] = str(
    output_file
  )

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

def fill_nodata_cubic(data, nodata_value):

    valid = data != nodata_value

    if valid.all():
        return data

    rows, cols = np.indices(data.shape)

    known_points = np.column_stack(
        (
            rows[valid],
            cols[valid]
        )
    )

    known_values = data[valid]

    missing_points = np.column_stack(
        (
            rows[~valid],
            cols[~valid]
        )
    )

    result = data.astype(np.float32)

    if missing_points.shape[0] > 500000:
        raise ValueError(
            "Too many NoData pixels for cubic interpolation."
        )

    interpolated = griddata(
      known_points,
      known_values,
      missing_points,
      method="cubic"
    )

    # Replace NaN values with nearest-neighbour interpolation
    nan_mask = np.isnan(
        interpolated
    )

    if np.any(nan_mask):

        interpolated[nan_mask] = griddata(
            known_points,
            known_values,
            missing_points[nan_mask],
            method="nearest"
        )

    result[~valid] = interpolated

    return result

def fill_nodata_values(params):

    if not params["fill_nodata"]:
        return

    input_file = Path(
        params["resampled_raster"]
    )

    output_file = (
        Path(params["output_dir"])
        / "04_interpolated.tif"
    )

    with rasterio.open(input_file) as src:

        profile = src.profile.copy()

        with rasterio.open(
            output_file,
            "w",
            **profile
        ) as dst:

            for band in range(
                1,
                src.count + 1
            ):

                data = src.read(
                    band
                )

                data = fill_nodata_cubic(
                    data,
                    params["source_nodata"]
                )

                dst.write(
                    data.astype(
                        src.dtypes[0]
                    ),
                    band
                )

    params["interpolated_raster"] = str(
        output_file
    )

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

# %% 3. PARAMETER CATALOG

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



# %% 4. EXECUTE WORKFLOW


def execute_workflow(params):

    clip_raster_to_buffered_polygon(
        params
    )

    resample_to_target_gsd(
        params
    )

    create_nodata_mask(
        params
    )

    fill_nodata_values(
        params
    )

    convert_uint16_to_uint8(
        params
    )

    create_tiles(
        params
    )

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