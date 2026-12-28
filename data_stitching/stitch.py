"""Join tiles into one image.

python data_stitching/stitch.py joined.tif tiles/*.tif     for GeoTIFF tiles

For tiles from slicing_numpy.py, import stitch_tiles.
"""
import argparse

import numpy as np
from rasterio.merge import merge


def stitch_tiles(tiles, scene_size, tile_size, step_size):
    """Undo slice_scene. scene_size is the shape of the original image.

    Where tiles overlap, their mean is used. The data type is kept.
    """
    height, width = scene_size[:2]
    starts = [(y, x) for y in range(0, height, step_size[0]) for x in range(0, width, step_size[1])]
    if len(tiles) != len(starts):
        raise ValueError(f"Expected {len(starts)} tiles, got {len(tiles)}")
    if step_size[0] > tile_size[0] or step_size[1] > tile_size[1]:
        raise ValueError("The step is larger than the tile, so parts of the image are missing")
    dtype = np.asarray(tiles[0]).dtype
    total = np.zeros(scene_size, "float64")
    times = np.zeros((height, width) + (1,)*(len(scene_size)-2))
    for tile, (y, x) in zip(tiles, starts):
        rows, columns = min(tile_size[0], height-y), min(tile_size[1], width-x)
        total[y:y+rows, x:x+columns] += tile[:rows, :columns]
        times[y:y+rows, x:x+columns] += 1
    result = total/times
    return (np.rint(result) if np.issubdtype(dtype, np.integer) else result).astype(dtype)


def stitch_rasters(raster_paths, output_path):
    """Mosaic GeoTIFFs by their position. The first file wins where they overlap."""
    merge([str(p) for p in raster_paths], dst_path=str(output_path), dst_kwds={"driver": "GTiff"})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("output")
    p.add_argument("tiles", nargs="+")
    a = p.parse_args(argv)
    stitch_rasters(a.tiles, a.output)
    print("Joined", len(a.tiles), "tiles")


if __name__ == "__main__":
    main()
