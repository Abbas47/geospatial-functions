"""Copy only the usable tiles of a folder, and list why the others were left out.

python data_check/select_tiles.py tiles/ good/ --size 256 --max-nodata 5 --report report.csv
"""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
import rasterio


def tile_problem(path, size=None, max_nodata=0.0):
    """Why a tile is not usable, or None. max_nodata is the share of pixels in percent.

    A pixel counts as no data if any band is masked, NaN or infinite.
    """
    with rasterio.open(path) as src:
        if size and (src.width, src.height) != (size, size):
            return f"size {src.width} x {src.height}"
        data = src.read()
        valid = (src.read_masks() > 0).all(axis=0) & np.isfinite(data).all(axis=0)
    missing = 100*np.count_nonzero(~valid)/valid.size
    if missing > max_nodata or not valid.any():
        return f"no data {missing:.1f}%"
    values = data[:, valid]
    if (values == values[:, :1]).all():
        return "one value only"
    return None


def select_tiles(folder, output_folder, size=None, max_nodata=0.0):
    """Copy the usable .tif files. Returns {file name: problem or None}. The originals stay."""
    folder, output_folder = Path(folder), Path(output_folder)
    if folder.resolve() == output_folder.resolve():
        raise ValueError("The two folders must be different")
    output_folder.mkdir(parents=True, exist_ok=True)
    result = {}
    for path in sorted(p for p in folder.iterdir() if p.suffix.lower() in (".tif", ".tiff")):
        result[path.name] = tile_problem(path, size, max_nodata)
        if result[path.name] is None:
            shutil.copy2(path, output_folder/path.name)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("output_folder")
    p.add_argument("--size", type=int, help="Expected width and height in pixels")
    p.add_argument("--max-nodata", type=float, default=0, help="Highest share of no data in percent")
    p.add_argument("--report", help="CSV file with the result for every tile")
    a = p.parse_args(argv)
    result = select_tiles(a.folder, a.output_folder, a.size, a.max_nodata)
    if a.report:
        with open(a.report, "w", newline="") as file:
            csv.writer(file).writerows([("tile", "problem"), *((n, r or "") for n, r in result.items())])
    print(sum(r is None for r in result.values()), "of", len(result), "tiles copied")


if __name__ == "__main__":
    main()
