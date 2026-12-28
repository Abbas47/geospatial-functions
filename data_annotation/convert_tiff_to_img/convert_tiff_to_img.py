"""GeoTIFF to an 8-bit PNG or JPEG for viewing or labelling.

python data_annotation/convert_tiff_to_img/convert_tiff_to_img.py scene.tif scene.png --bands 4 3 2
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from geospatial_helper import stretch  # noqa: E402


def tiff_to_image(raster_path, image_path, bands=(1, 2, 3), percentiles=(2, 98)):
    """Stretch each band between two percentiles of its valid pixels. No data is black."""
    if len(bands) not in (1, 3):
        raise ValueError("Give one band (grey) or three bands (red, green, blue)")
    with rasterio.open(raster_path) as src:
        layers = [stretch(src.read(b, masked=True), percentiles) for b in bands]
    Image.fromarray(layers[0] if len(layers) == 1 else np.dstack(layers)).save(image_path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raster")
    p.add_argument("image", help="Output; the ending decides the format (.png or .jpg)")
    p.add_argument("--bands", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--percentiles", type=float, nargs=2, default=[2, 98])
    a = p.parse_args(argv)
    tiff_to_image(a.raster, a.image, a.bands, a.percentiles)


if __name__ == "__main__":
    main()
