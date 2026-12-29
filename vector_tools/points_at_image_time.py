"""Records that lie inside an image and were taken close to the time of the image.

Useful for moving things (ships, vehicles, animals) and for field readings.

python vector_tools/points_at_image_time.py tracks.csv scene.tif matched.gpkg --time time --longitude lon \\
    --latitude lat --id ship --minutes 10

The time of the image is read from a Sentinel file name, or given with --image-time.
All times are UTC unless they say otherwise.
"""
import argparse
import re
from pathlib import Path

import geopandas as gpd
import pandas as pd
import rasterio
from shapely.geometry import box


def time_from_name(path):
    """The first date and time such as 20261124T005315 in a file name, as UTC."""
    found = re.search(r"(?<!\d)(\d{8}t\d{6})(?!\d)", Path(path).name, re.IGNORECASE)
    if not found:
        raise ValueError(f"No date and time in the name {Path(path).name}; give --image-time")
    return pd.to_datetime(found.group(1).upper(), format="%Y%m%dT%H%M%S", utc=True)


def points_at_image_time(csv_path, raster_path, time, longitude, latitude, minutes=10, track_id=None,
                         image_time=None):
    """Matching rows as points, with "minutes_from_image" (negative is before the image).

    With track_id, only the record closest in time is kept for each track.
    """
    moment = pd.to_datetime(image_time, utc=True) if image_time else time_from_name(raster_path)
    table = pd.read_csv(csv_path)
    when = pd.to_datetime(table[time], utc=True, errors="coerce", format="mixed")
    if when.isna().all():
        raise ValueError(f'No readable times in the column "{time}"')
    table["minutes_from_image"] = (when-moment).dt.total_seconds()/60
    table = table[table["minutes_from_image"].abs() <= minutes].dropna(subset=[longitude, latitude])
    points = gpd.GeoDataFrame(table, geometry=gpd.points_from_xy(table[longitude], table[latitude]), crs="EPSG:4326")
    with rasterio.open(raster_path) as src:
        if src.crs is None:
            raise ValueError(f"{raster_path} has no coordinate system")
        inside = points.to_crs(src.crs).within(box(*src.bounds))
    points = points[inside.to_numpy()]
    if track_id:
        order = points["minutes_from_image"].abs().sort_values(kind="stable").index
        points = points.loc[order].drop_duplicates(track_id).sort_index()
    return points.reset_index(drop=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    p.add_argument("raster")
    p.add_argument("output")
    p.add_argument("--time", required=True, help="Name of the time column")
    p.add_argument("--longitude", required=True, help="Name of the longitude column, in degrees")
    p.add_argument("--latitude", required=True, help="Name of the latitude column, in degrees")
    p.add_argument("--id", help="Column that names the ship or animal: keep its closest record only")
    p.add_argument("--minutes", type=float, default=10, help="Largest difference in time")
    p.add_argument("--image-time", help="For example 2026-11-24T00:53:15")
    a = p.parse_args(argv)
    points = points_at_image_time(a.csv, a.raster, a.time, a.longitude, a.latitude, a.minutes, a.id, a.image_time)
    print(len(points), "records match")
    if len(points):
        points.to_file(a.output)


if __name__ == "__main__":
    main()
