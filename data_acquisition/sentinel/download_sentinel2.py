"""Find and download Sentinel-2 L2A bands. No account needed; uses only standard Python.

List scenes:   python data_acquisition/sentinel/download_sentinel2.py --bbox 75.8 22.65 75.95 22.8 \\
                   --start 2026-11-01 --end 2026-11-30 --cloud 20
Download one:  add  --item S2C_T43QEF_20261129T053940_L2A --assets red nir scl --output data

Data comes from Earth Search (https://earth-search.aws.element84.com/v1).
Reflectance is value * 0.0001 - 0.1 for these files; item.json holds the exact numbers.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-c1-l2a"


def get_json(url):
    with urllib.request.urlopen(url, timeout=60) as reply:
        return json.load(reply)


def search(bbox, start, end, cloud=100, limit=50):
    """Scenes with at most this cloud percentage, clearest first."""
    if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        raise ValueError("bbox must be west south east north")
    query = urllib.parse.urlencode({"collections": COLLECTION, "bbox": ",".join(map(str, bbox)), "limit": limit,
                                    "datetime": f"{start}T00:00:00Z/{end}T23:59:59Z"})
    items = get_json(f"{API}/search?{query}")["features"]
    items = [i for i in items if i["properties"]["eo:cloud_cover"] <= cloud]
    return sorted(items, key=lambda i: i["properties"]["eo:cloud_cover"])


def fetch(url, path, checksum=None):
    """Download a file, continue it if interrupted, and compare its SHA-256."""
    part = path.with_name(path.name+".part")
    done = part.stat().st_size if part.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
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


def download(item_id, assets, output):
    """Save the chosen assets and item.json in output/<item id>. Existing files are kept."""
    item = get_json(f"{API}/collections/{COLLECTION}/items/{urllib.parse.quote(item_id)}")
    unknown = [a for a in assets if a not in item["assets"]]
    if unknown:
        raise ValueError(f"Not available: {unknown}. Choose from {sorted(item['assets'])}")
    folder = Path(output)/item["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"item.json").write_text(json.dumps(item, indent=2))
    for name in assets:
        asset = item["assets"][name]
        path = folder/(name+Path(urllib.parse.urlparse(asset["href"]).path).suffix)
        checksum = asset.get("file:checksum", "")
        if not path.exists():
            fetch(asset["href"], path, checksum[4:] if checksum.startswith("1220") else None)
        print(path)
    return folder


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    p.add_argument("--start", help="YYYY-MM-DD")
    p.add_argument("--end", help="YYYY-MM-DD")
    p.add_argument("--cloud", type=float, default=100, help="Highest cloud cover in percent")
    p.add_argument("--item", help="Download this scene")
    p.add_argument("--assets", nargs="+", default=["red", "green", "blue", "nir", "scl"])
    p.add_argument("--output", default="data")
    a = p.parse_args(argv)
    if a.item:
        download(a.item, a.assets, a.output)
    elif a.bbox and a.start and a.end:
        for item in search(a.bbox, a.start, a.end, a.cloud):
            print(f"{item['id']}  cloud {item['properties']['eo:cloud_cover']:.1f}%")
    else:
        sys.exit("Give --item, or --bbox with --start and --end")


if __name__ == "__main__":
    main()
