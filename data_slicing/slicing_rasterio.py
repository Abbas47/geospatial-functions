"""Cut a GeoTIFF into smaller GeoTIFFs that keep their position on the ground.

python data_slicing/slicing_rasterio.py scene.tif tiles/ --size 256 --skip-incomplete
"""
import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window


def slice_raster(raster_path, output_folder, width=256, height=256, skip_incomplete=False):
    """Write <name>_<row>_<column>.tif for each tile. Returns the paths written.

    skip_incomplete leaves out tiles at the edge that are too small, and tiles in which
    any pixel is no data or every pixel is zero.
    """
    if min(width, height) < 1:
        raise ValueError("Tile size must be positive")
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    written = []
    with rasterio.open(raster_path) as src:
        for y in range(0, src.height, height):
            for x in range(0, src.width, width):
                window = Window(x, y, min(width, src.width-x), min(height, src.height-y))
                data = src.read(window=window)
                if skip_incomplete:
                    whole = (window.width, window.height) == (width, height)
                    missing = (src.read_masks(window=window) == 0).any() or not np.isfinite(data).all()
                    if not whole or missing or not data.any():
                        continue
                path = output_folder/f"{Path(raster_path).stem}_{y}_{x}.tif"
                with rasterio.open(path, "w", driver="GTiff", width=window.width, height=window.height,
                                   count=src.count, dtype=src.dtypes[0], crs=src.crs, nodata=src.nodata,
                                   transform=src.window_transform(window), compress="deflate") as dst:
                    dst.write(data)
                written.append(path)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raster")
    p.add_argument("output_folder")
    p.add_argument("--size", type=int, default=256, help="Tile width and height in pixels")
    p.add_argument("--skip-incomplete", action="store_true")
    a = p.parse_args(argv)
    print(len(slice_raster(a.raster, a.output_folder, a.size, a.size, a.skip_incomplete)), "tiles written")


if __name__ == "__main__":
    main()
