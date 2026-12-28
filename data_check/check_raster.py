"""Check a GeoTIFF for common problems before using it.

python data_check/check_raster.py scene.tif
"""
import argparse
import json

import numpy as np
import rasterio


def check_raster(path, max_nodata_percent=50):
    """Report the main properties of a raster and a list of problems."""
    problems = []
    with rasterio.open(path) as src:
        report = {"file": str(path), "size": [src.width, src.height], "bands": src.count,
                  "type": src.dtypes[0], "crs": src.crs.to_string() if src.crs else None,
                  "pixel_size": [round(v, 8) for v in src.res], "nodata": str(src.nodata), "band_statistics": []}
        if src.crs is None:
            problems.append("No coordinate system")
        if src.transform == rasterio.Affine.identity():
            problems.append("No position on the ground")
        if src.nodata is None:
            problems.append("No nodata value is declared")
        for i in range(1, src.count+1):
            low, high, valid, total, amount = np.inf, -np.inf, 0, 0.0, 0
            for _, window in src.block_windows(i):
                data = np.ma.masked_invalid(src.read(i, window=window, masked=True))
                amount += data.size
                if data.count():
                    low, high = min(low, data.min()), max(high, data.max())
                    valid, total = valid+data.count(), total+data.sum(dtype="float64")
            missing = 100*(1-valid/amount)
            report["band_statistics"].append({"band": i, "min": float(low) if valid else None,
                                              "max": float(high) if valid else None,
                                              "mean": float(total/valid) if valid else None,
                                              "nodata_percent": round(float(missing), 3)})
            if not valid:
                problems.append(f"Band {i} has no valid pixels")
            elif low == high:
                problems.append(f"Band {i} has one value everywhere")
            if valid and missing > max_nodata_percent:
                problems.append(f"Band {i} is {missing:.0f}% no data")
    report["problems"] = problems
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("raster")
    p.add_argument("--max-nodata-percent", type=float, default=50)
    a = p.parse_args(argv)
    report = check_raster(a.raster, a.max_nodata_percent)
    print(json.dumps(report, indent=2))
    return 1 if report["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
