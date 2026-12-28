"""Cut an image into equal tiles as arrays. Edge tiles are filled with zeros.

python data_slicing/slicing_numpy.py image.png tiles.npy --tile 256 --step 256

Use slicing_rasterio.py when the tiles must keep their position on the ground.
"""
import argparse
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image


def gtiff_to_array(file_path):
    """GeoTIFF as rows x columns x bands."""
    with rasterio.open(file_path) as src:
        return np.moveaxis(src.read(), 0, -1)


def read_img(img_path):
    """PNG or JPEG as an array."""
    with Image.open(img_path) as image:
        return np.asarray(image)


def slice_scene(scene, tile_size, step_size):
    """List of tiles, row by row. Sizes are (rows, columns)."""
    height, width = scene.shape[:2]
    tiles = []
    for y in range(0, height, step_size[0]):
        for x in range(0, width, step_size[1]):
            part = scene[y:y+tile_size[0], x:x+tile_size[1]]
            tile = np.zeros((*tile_size, *scene.shape[2:]), scene.dtype)
            tile[:part.shape[0], :part.shape[1]] = part
            tiles.append(tile)
    return tiles


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image")
    p.add_argument("output", help=".npy file with all tiles")
    p.add_argument("--tile", type=int, default=256)
    p.add_argument("--step", type=int, help="Distance between tiles; the tile size by default")
    a = p.parse_args(argv)
    read = gtiff_to_array if Path(a.image).suffix.lower() in (".tif", ".tiff") else read_img
    scene, step = read(a.image), a.step or a.tile
    tiles = np.stack(slice_scene(scene, (a.tile, a.tile), (step, step)))
    np.save(a.output, tiles)
    print(f"{len(tiles)} tiles from an image of {scene.shape}")


if __name__ == "__main__":
    main()
