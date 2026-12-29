"""Cover areas with square cells of a fixed size in metres, for example to plan image downloads.

python vector_tools/grid_over_area.py areas.gpkg grid.gpkg --size 20000 --points centres.gpkg
"""
import argparse
import math

import geopandas as gpd
import pandas as pd
from shapely import prepare
from shapely.geometry import box


def grid_over_area(vector_path, size, dst_crs=None):
    """Cells that touch each feature, with the columns of that feature and "cell", its number there.

    Every feature gets its own grid in its own UTM zone, lined up with multiples of the size, so
    cells are true squares there. The result is in dst_crs, or in the system of the input.
    """
    if size <= 0:
        raise ValueError("The size must be positive")
    areas = gpd.read_file(vector_path)
    if areas.empty or areas.crs is None:
        raise ValueError(f"{vector_path} is empty or has no coordinate system")
    dst_crs, parts = dst_crs or areas.crs, []
    for index in range(len(areas)):
        one = areas.iloc[[index]]
        metric = one.to_crs(one.estimate_utm_crs())
        geometry = metric.geometry.iloc[0]
        prepare(geometry)
        west, south, east, north = (v/size for v in geometry.bounds)
        cells = [box(x*size, y*size, (x+1)*size, (y+1)*size)
                 for y in range(math.floor(south), math.ceil(north))
                 for x in range(math.floor(west), math.ceil(east))]
        # Cells that only share an edge with the area add nothing.
        cells = [c for c in cells if geometry.intersects(c) and not geometry.touches(c)]
        columns = {name: one[name].iloc[0] for name in one.columns if name != one.geometry.name}
        cell = gpd.GeoDataFrame({**{n: [v]*len(cells) for n, v in columns.items()}, "cell": range(1, len(cells)+1)},
                                geometry=cells, crs=metric.crs)
        cell["centre"] = cell.geometry.centroid.to_crs(dst_crs)
        parts.append(cell.to_crs(dst_crs))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=dst_crs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("areas", help="Vector file with polygons")
    p.add_argument("output")
    p.add_argument("--size", type=float, required=True, help="Width of a cell in metres")
    p.add_argument("--points", help="Also write the centre of each cell")
    p.add_argument("--crs", help="Output coordinate system, for example EPSG:4326")
    a = p.parse_args(argv)
    grid = grid_over_area(a.areas, a.size, a.crs)
    grid.drop(columns="centre").to_file(a.output)
    if a.points:
        grid.set_geometry("centre").drop(columns="geometry").to_file(a.points)
    print(len(grid), "cells")


if __name__ == "__main__":
    main()
