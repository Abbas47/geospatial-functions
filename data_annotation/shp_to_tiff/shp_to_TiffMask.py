"""Labelled polygons to a mask with the same grid as an image.

python data_annotation/shp_to_tiff/shp_to_TiffMask.py labels.shp image.tif mask.tif --field class_id

0 is background, 255 is no data in the image. Without --field, every polygon is 1.
"""
import argparse

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize

NODATA = 255


def polygons_to_mask(vector_path, raster_path, output_path, field=None, all_touched=False):
    """Burn polygons onto the grid of an image. The image is only read, never changed."""
    with rasterio.open(raster_path) as src:
        labels = gpd.read_file(vector_path).to_crs(src.crs)
        labels = labels[labels.geometry.notna() & ~labels.geometry.is_empty]
        values = labels[field].astype(int) if field else np.ones(len(labels), int)
        if len(values) and not (min(values) >= 1 and max(values) < NODATA):
            raise ValueError(f"Class values must be between 1 and {NODATA-1}")
        pairs = list(zip(labels.geometry, values))
        mask = rasterize(pairs, src.shape, transform=src.transform, all_touched=all_touched,
                         dtype="uint8") if pairs else np.zeros(src.shape, "uint8")
        mask[src.dataset_mask() == 0] = NODATA
        with rasterio.open(output_path, "w", driver="GTiff", width=src.width, height=src.height, count=1,
                           dtype="uint8", crs=src.crs, transform=src.transform, nodata=NODATA,
                           compress="deflate") as dst:
            dst.write(mask, 1)
    return mask


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("vector")
    p.add_argument("raster")
    p.add_argument("output")
    p.add_argument("--field", help="Column with class numbers from 1 to 254")
    p.add_argument("--all-touched", action="store_true", help="Include every pixel that a polygon touches")
    a = p.parse_args(argv)
    mask = polygons_to_mask(a.vector, a.raster, a.output, a.field, a.all_touched)
    print(int(((mask > 0) & (mask < NODATA)).sum()), "labelled pixels")


if __name__ == "__main__":
    main()
