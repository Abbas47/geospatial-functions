"""Find and download Sentinel-2 L2A images. No account needed.

List scenes, the best first:
  python data_acquisition/sentinel/download_sentinel2.py --bbox 75.8 22.65 75.95 22.8 --start 2026-11-01 --end 2026-11-30

Download only your area from the two best scenes with at most 10% cloud:
  ... --cloud 10 --download 2 --clip --output data

Choose the area with --bbox, --point, --area (a vector file) or --place (a name).
Without --clip you get whole tiles of 110 x 110 km, about 200 MB for each 10 m band.

Images come from Earth Search (https://earth-search.aws.element84.com/v1). Reflectance is
value * scale + offset; both numbers are in item.json and in the files, normally 0.0001 and -0.1.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import rasterio
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from shapely.geometry import box, shape

API = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"
PLACES = "https://nominatim.openstreetmap.org/search"
AGENT = {"User-Agent": "geospatial-functions (github.com/Abbas47/geospatial-functions)"}
GRID = 60  # metres; the coarsest Sentinel-2 pixel, so that clipped bands of all sizes line up


def get_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as reply:
        return json.load(reply)


# Area --------------------------------------------------------------------

def bbox_from_point(longitude, latitude, size_km):
    """Square of size_km around a point."""
    height = size_km/2/111.32
    width = height/max(math.cos(math.radians(latitude)), 0.01)
    return [longitude-width, latitude-height, longitude+width, latitude+height]


def bbox_from_file(path):
    import geopandas as gpd
    data = gpd.read_file(path)
    if data.empty or data.crs is None:
        raise ValueError(f"{path} is empty or has no coordinate system")
    return data.to_crs(4326).total_bounds.tolist()


def bbox_from_place(name):
    """Outline of a place from OpenStreetMap."""
    found = get_json(f"{PLACES}?{urllib.parse.urlencode({'q': name, 'format': 'json', 'limit': 1})}")
    if not found:
        raise ValueError(f"Place not found: {name}")
    south, north, west, east = map(float, found[0]["boundingbox"])
    print("Place:", found[0]["display_name"], "(OpenStreetMap contributors)")
    return [west, south, east, north]


# Search ------------------------------------------------------------------

def search(bbox, start, end, cloud=100):
    """Scenes that touch the area. Best coverage first, then least cloud.

    Each scene gets "coverage", the percentage of the area inside its image footprint.
    Cloud is for the whole tile, not for your area.
    """
    if not (-180 <= bbox[0] < bbox[2] <= 180 and -90 <= bbox[1] < bbox[3] <= 90):
        raise ValueError("The area must be west south east north, in degrees")
    if start > end:
        raise ValueError("The start date is after the end date")
    query = {"collections": COLLECTION, "bbox": ",".join(map(str, bbox)), "limit": 100,
             "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z"}
    url, area, scenes = f"{API}/search?{urllib.parse.urlencode(query)}", box(*bbox), {}
    while url:
        page = get_json(url)
        for item in page["features"]:
            if item["properties"]["eo:cloud_cover"] <= cloud:
                footprint = shape(item["geometry"]).buffer(0)
                item["coverage"] = round(100*footprint.intersection(area).area/area.area, 1)
                if item["coverage"] > 0:
                    scenes[item["id"]] = item
        following = [link["href"] for link in page.get("links", []) if link["rel"] == "next"]
        url = following[0] if following and page["features"] else None
    return sorted(scenes.values(), key=lambda i: (-i["coverage"], i["properties"]["eo:cloud_cover"]))


# Download ----------------------------------------------------------------

def fetch(url, path, checksum=None, size=None):
    """Download a file, continue it if interrupted, and compare its SHA-256."""
    part = path.with_name(path.name+".part")
    done = part.stat().st_size if part.exists() else 0
    if size and done >= size:  # complete but not checked yet, or damaged
        done = 0
        part.unlink()
    if size and shutil.disk_usage(path.parent).free < size-done+500e6:
        raise OSError(f"Not enough disk space for {path.name} ({size/1e6:.0f} MB)")
    request = urllib.request.Request(url, headers={**AGENT, **({"Range": f"bytes={done}-"} if done else {})})
    with urllib.request.urlopen(request, timeout=60) as reply:
        with open(part, "ab" if done and reply.status == 206 else "wb") as out:
            shutil.copyfileobj(reply, out, 1 << 20)
    if checksum:
        digest = hashlib.sha256()
        with open(part, "rb") as file:
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != checksum:
            part.unlink()
            raise OSError(f"{path.name} is damaged; run the command again")
    os.replace(part, path)


def clip(url, path, bbox):
    """Read only the area from a remote cloud-optimized GeoTIFF. Pixels are copied unchanged."""
    part = path.with_name(path.name+".part")
    settings = {"GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR", "GDAL_HTTP_MAX_RETRY": 3, "GDAL_HTTP_RETRY_DELAY": 2}
    with rasterio.Env(**settings), rasterio.open(url) as src:
        left, bottom, right, top = transform_bounds("EPSG:4326", src.crs, *bbox, densify_pts=21)
        x0, y1 = src.bounds.left, src.bounds.top
        left, right = x0+math.floor((left-x0)/GRID)*GRID, x0+math.ceil((right-x0)/GRID)*GRID
        top, bottom = y1-math.floor((y1-top)/GRID)*GRID, y1-math.ceil((y1-bottom)/GRID)*GRID
        wanted = from_bounds(left, bottom, right, top, src.transform)
        column, row = max(round(wanted.col_off), 0), max(round(wanted.row_off), 0)
        width = min(round(wanted.col_off+wanted.width), src.width)-column
        height = min(round(wanted.row_off+wanted.height), src.height)-row
        if width <= 0 or height <= 0:
            raise ValueError("The area is outside this scene")
        window = Window(column, row, width, height)
        with rasterio.open(part, "w", driver="GTiff", width=window.width, height=window.height, count=src.count,
                           dtype=src.dtypes[0], crs=src.crs, transform=src.window_transform(window),
                           nodata=src.nodata, compress="deflate", tiled=True) as dst:
            dst.write(src.read(window=window))
            dst.scales, dst.offsets = src.scales, src.offsets
    os.replace(part, path)


def get_item(item_id):
    return get_json(f"{API}/collections/{COLLECTION}/items/{urllib.parse.quote(item_id)}")


def download(item, assets, output, bbox=None):
    """Save assets and item.json in output/<item id>. Existing files are kept. Returns the paths.

    With bbox, only that area is read, and file names end in _clip.
    """
    unknown = [a for a in assets if a not in item["assets"]]
    if unknown:
        raise ValueError(f"Not available: {', '.join(unknown)}. Choose from: {', '.join(sorted(item['assets']))}")
    folder = Path(output)/item["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"item.json").write_text(json.dumps(item, indent=2))
    saved = []
    for name in assets:
        asset = item["assets"][name]
        suffix = Path(urllib.parse.urlparse(asset["href"]).path).suffix
        crop = bbox is not None and suffix == ".tif"
        path = folder/f"{name}{'_clip' if crop else ''}{suffix}"
        if not path.exists():
            if crop:
                clip(asset["href"], path, bbox)
            else:
                # "1220" marks a SHA-256 in the format that STAC uses.
                checksum = asset.get("file:checksum", "")
                fetch(asset["href"], path, checksum[4:] if checksum.startswith("1220") else None,
                      asset.get("file:size"))
        print(f"{path}  {path.stat().st_size/1e6:.1f} MB")
        saved.append(path)
    return saved


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    where = p.add_mutually_exclusive_group()
    where.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    where.add_argument("--point", type=float, nargs=2, metavar=("LONGITUDE", "LATITUDE"))
    where.add_argument("--area", help="Vector file, such as .shp, .geojson or .gpkg; its outer limits are used")
    where.add_argument("--place", help='Name, for example "Indore, India"')
    p.add_argument("--size-km", type=float, default=10, help="Width of the square around --point")
    p.add_argument("--start", help="YYYY-MM-DD")
    p.add_argument("--end", help="YYYY-MM-DD")
    p.add_argument("--cloud", type=float, default=100, help="Highest cloud cover of the tile in percent")
    p.add_argument("--download", type=int, default=0, metavar="N", help="Download the N best scenes")
    p.add_argument("--item", help="Download this scene")
    p.add_argument("--clip", action="store_true", help="Download only the area, not the whole tile")
    p.add_argument("--assets", nargs="+", default=["red", "green", "blue", "nir", "scl"],
                   help="For example red nir swir16 scl product_metadata")
    p.add_argument("--output", default="data")
    a = p.parse_args(argv)
    try:
        bbox = (a.bbox or (a.point and bbox_from_point(*a.point, a.size_km)) or (a.area and bbox_from_file(a.area))
                or (a.place and bbox_from_place(a.place)) or None)
        if a.clip and not bbox:
            p.error("--clip needs --bbox, --point, --area or --place")
        if a.item:
            chosen = [get_item(a.item)]
        elif bbox and a.start and a.end:
            found = search(bbox, a.start, a.end, a.cloud)
            print(f"{len(found)} scenes")
            for item in found:
                print(f"{item['id']}  cloud {item['properties']['eo:cloud_cover']:5.1f}%  "
                      f"covers {item['coverage']:5.1f}% of the area")
            chosen = found[:a.download]
        else:
            p.error("give an area with --start and --end, or --item")
        for item in chosen:
            download(item, a.assets, a.output, bbox if a.clip else None)
    except urllib.error.HTTPError as error:
        sys.exit(f"error: the server answered {error.code} for {error.url}")
    except (OSError, ValueError, rasterio.errors.RasterioError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
