"""GeoTIFF to JPEG 2000, which is much smaller and keeps the position on the ground.

python data_conversion/tiff_to_jp2.py scene.tif scene.jp2               every pixel value is kept
python data_conversion/tiff_to_jp2.py scene.tif scene.jp2 --quality 25  smaller, values change
"""
import argparse
from pathlib import Path

import rasterio
from rasterio.shutil import copy


def tiff_to_jp2(raster_path, output_path, quality=None):
    """quality is None for lossless, or above 0 and up to 100. Returns new size / old size."""
    if quality is not None and not 0 < quality <= 100:
        raise ValueError("Quality must be above 0 and at most 100")
    with rasterio.open(raster_path) as src:
        kinds = set(src.dtypes)
    if len(kinds) != 1 or not kinds <= {"uint8", "int16", "uint16"}:
        raise ValueError(f"JPEG 2000 needs 8 or 16 bit whole numbers, not {', '.join(sorted(kinds))}. "
                         "For decimals, use a compressed GeoTIFF.")
    options = {"QUALITY": 100, "REVERSIBLE": "YES"} if quality is None else {"QUALITY": quality, "REVERSIBLE": "NO"}
    # Mixing the colour bands makes photos smaller but changes measured values.
    copy(str(raster_path), str(output_path), driver="JP2OpenJPEG", YCC="NO", **options)
    return Path(output_path).stat().st_size/Path(raster_path).stat().st_size


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raster")
    p.add_argument("output", help=".jp2 file")
    p.add_argument("--quality", type=float, help="Up to 100; leave out to keep every value")
    a = p.parse_args(argv)
    print(f"Written, {100*tiff_to_jp2(a.raster, a.output, a.quality):.0f}% of the original size")


if __name__ == "__main__":
    main()
