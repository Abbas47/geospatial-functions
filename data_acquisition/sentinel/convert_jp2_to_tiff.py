"""Bands of a Sentinel-2 .SAFE folder to one GeoTIFF. Works for L1C and L2A.

python data_acquisition/sentinel/convert_jp2_to_tiff.py product.SAFE bands.tif --bands B02 B03 B04 B08

Values are copied as stored. Since January 2022 they include an offset of 1000; see
BOA_ADD_OFFSET or RADIO_ADD_OFFSET in the product metadata before calculating reflectance.
"""
import argparse
import re
from pathlib import Path

import rasterio
from rasterio.enums import Resampling

BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B10", "B11", "B12"]


def find_bands(safe_folder):
    """{band: file} with the finest available resolution of each band."""
    found = {}
    for path in Path(safe_folder).glob("GRANULE/*/IMG_DATA/**/*.jp2"):
        match = re.search(r"_(B\d[\dA]|SCL)(?:_(\d+)m)?\.jp2$", path.name)
        if match:
            resolution = int(match[2] or 0)
            if match[1] not in found or resolution < found[match[1]][0]:
                found[match[1]] = resolution, path
    return {band: path for band, (_, path) in found.items()}


def safe_to_tiff(safe_folder, output_path, bands=None, resolution=10):
    """Resample bands to one grid and stack them in the order given."""
    files = find_bands(safe_folder)
    if not files:
        raise FileNotFoundError(f"No Sentinel-2 bands in {safe_folder}")
    bands = list(bands or [b for b in BANDS if b in files])
    missing = [b for b in bands if b not in files]
    if missing:
        raise ValueError(f"Bands not in this product: {missing}")
    with rasterio.open(files[bands[0]]) as src:
        crs, bounds = src.crs, src.bounds
    width, height = (round((high-low)/resolution) for low, high in
                     ((bounds.left, bounds.right), (bounds.bottom, bounds.top)))
    transform = rasterio.transform.from_bounds(*bounds, width, height)
    with rasterio.open(output_path, "w", driver="GTiff", width=width, height=height, count=len(bands),
                       dtype="uint16", crs=crs, transform=transform, nodata=0, tiled=True,
                       compress="deflate", predictor=2, BIGTIFF="IF_SAFER") as dst:
        for i, band in enumerate(bands, 1):
            with rasterio.open(files[band]) as src:
                if src.crs != crs or src.bounds != bounds:
                    raise ValueError(f"{band} covers a different area")
                method = Resampling.nearest if band == "SCL" else Resampling.bilinear
                dst.write(src.read(1, out_shape=(height, width), resampling=method), i)
            dst.set_band_description(i, band)
    return bands


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("safe_folder")
    p.add_argument("output")
    p.add_argument("--bands", nargs="+", help="All spectral bands by default")
    p.add_argument("--resolution", type=float, default=10, help="Pixel size in metres")
    a = p.parse_args(argv)
    print("Written:", ", ".join(safe_to_tiff(a.safe_folder, a.output, a.bands, a.resolution)))


if __name__ == "__main__":
    main()
