"""Boxes drawn on an image, in pixels, to polygons on the ground.

python data_annotation/pixel_to_latlon/pixel_to_latlon.py labels.json image.tif boxes.geojson --crs EPSG:4326

Expected JSON: {"objects": [{"annotation": {"coord": {"x": 10, "y": 20, "width": 30, "height": 40}}}]}
"""
import argparse
import json

import geopandas as gpd
import rasterio
from shapely.geometry import Polygon


def pixel_to_map(rows, columns, transform):
    """Map coordinates of pixel positions. (0, 0) is the outer corner of the first pixel."""
    points = [transform*(column, row) for row, column in zip(rows, columns)]
    return [x for x, _ in points], [y for _, y in points]


def boxes_to_polygons(json_path, raster_path, output_path, dst_crs=None):
    """One polygon per box, in the coordinate system of the image unless dst_crs is given."""
    with open(json_path) as file:
        objects = json.load(file)["objects"]
    with rasterio.open(raster_path) as src:
        transform, crs = src.transform, src.crs
    polygons = []
    for item in objects:
        if "annotation" not in item:
            continue
        x, y, w, h = (float(v) for v in item["annotation"]["coord"].values())
        polygons.append(Polygon(zip(*pixel_to_map([y, y, y+h, y+h], [x, x+w, x+w, x], transform))))
    result = gpd.GeoDataFrame({"id": range(1, len(polygons)+1)}, geometry=polygons, crs=crs)
    if dst_crs:
        result = result.to_crs(dst_crs)
    result.to_file(output_path)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json")
    p.add_argument("raster")
    p.add_argument("output", help=".shp, .geojson or .gpkg")
    p.add_argument("--crs", help="Output coordinate system, for example EPSG:4326")
    a = p.parse_args(argv)
    print(len(boxes_to_polygons(a.json, a.raster, a.output, a.crs)), "boxes written")


if __name__ == "__main__":
    main()
