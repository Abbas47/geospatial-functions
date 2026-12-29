"""Find Sentinel-1 and Sentinel-2 products in the Copernicus Data Space and download them.

Searching needs no account:
  python data_acquisition/sentinel/download_copernicus.py S1-GRD --point 75.86 22.72 --start 2026-11-01 --end 2026-11-30

Downloading needs a free account (https://dataspace.copernicus.eu):
  ... --polarisation VV+VH --orbit descending --download 1 --output data

The login is asked for when it is needed, or read from the environment variables CDSE_USERNAME
and CDSE_PASSWORD. Never write it into a script. Products are whole scenes, often 1 to 2 GB.

For Sentinel-2 bands without an account, or only a small area, use download_sentinel2.py.
"""
import argparse
import datetime
import getpass
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from shapely.geometry import box, shape

from download_sentinel2 import AGENT, bbox_from_file, bbox_from_place, bbox_from_point, get_json

CATALOGUE = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
DOWNLOAD = "https://download.dataspace.copernicus.eu/odata/v1/Products"
LOGIN = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
HOME = ".dataspace.copernicus.eu"
PRODUCTS = {  # name: collection, product type
    "S1-GRD": ("SENTINEL-1", "IW_GRDH_1S"),
    "S1-SLC": ("SENTINEL-1", "IW_SLC__1S"),
    "S1-GRD-EW": ("SENTINEL-1", "EW_GRDM_1S"),
    "S2-L1C": ("SENTINEL-2", "S2MSI1C"),
    "S2-L2A": ("SENTINEL-2", "S2MSI2A"),
}


# Search ------------------------------------------------------------------

def _attribute(name, value, kind="String", compare="eq"):
    value = f"'{value}'" if kind == "String" else value
    field = f"OData.CSC.{kind}Attribute"
    return f"Attributes/{field}/any(att:att/Name eq '{name}' and att/{field}/Value {compare} {value})"


def build_query(product, bbox, start, end, orbit=None, polarisation=None, cloud=None):
    """Address of the search. Both dates are included."""
    collection, product_type = PRODUCTS[product]
    first = datetime.date.fromisoformat(start)
    last = datetime.date.fromisoformat(end)+datetime.timedelta(days=1)
    if first >= last:
        raise ValueError("--end is before --start")
    west, south, east, north = bbox
    ring = ",".join(f"{x:.6f} {y:.6f}" for x, y in
                    [(west, south), (east, south), (east, north), (west, north), (west, south)])
    rules = [f"Collection/Name eq '{collection}'", _attribute("productType", product_type),
             f"OData.CSC.Intersects(area=geography'SRID=4326;POLYGON(({ring}))')",
             f"ContentDate/Start ge {first}T00:00:00.000Z", f"ContentDate/Start lt {last}T00:00:00.000Z"]
    if collection == "SENTINEL-1":
        if cloud is not None:
            raise ValueError("Cloud cover does not apply to radar")
        if orbit:
            rules.append(_attribute("orbitDirection", orbit.upper()))
        if polarisation:
            rules.append(_attribute("polarisationChannels", polarisation.replace("+", "&")))
    else:
        if orbit or polarisation:
            raise ValueError("Orbit direction and polarisation are for Sentinel-1 only")
        if cloud is not None:
            rules.append(_attribute("cloudCover", f"{cloud:.2f}", "Double", "le"))
    options = {"$filter": " and ".join(rules), "$expand": "Attributes",
               "$orderby": "ContentDate/Start desc", "$top": 100}
    return CATALOGUE+"?"+urllib.parse.urlencode(options, quote_via=urllib.parse.quote)


def search(url, bbox):
    """Every product found, the newest first, with the share of the area that each covers."""
    area, found = box(*bbox), {}
    while url:
        page = get_json(url)
        for item in page["value"]:
            item["attributes"] = {a["Name"]: a["Value"] for a in item.get("Attributes", [])}
            footprint = shape(item["GeoFootprint"]).buffer(0)
            item["coverage"] = 100*footprint.intersection(area).area/area.area
            found[item["Id"]] = item
        url = page.get("@odata.nextLink") if page["value"] else None
    return list(found.values())


# Download ----------------------------------------------------------------

class SameService(urllib.request.HTTPRedirectHandler):
    """Follow redirects only inside the Copernicus Data Space, so the login token stays there."""

    def redirect_request(self, request, reply, code, message, headers, address):
        target = urllib.parse.urlsplit(address)
        if target.scheme != "https" or not (target.hostname or "").endswith(HOME):
            raise OSError(f"The server pointed to another site ({target.hostname}); stopped")
        return super().redirect_request(request, reply, code, message, headers, address)


def get_token(username, password):
    form = {"client_id": "cdse-public", "grant_type": "password", "username": username, "password": password}
    request = urllib.request.Request(LOGIN, urllib.parse.urlencode(form).encode(), AGENT)
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return json.load(reply)["access_token"]
    except urllib.error.HTTPError as error:
        if error.code in (400, 401):
            raise OSError("Copernicus did not accept the login. This script cannot use an account "
                          "with two-factor authentication.") from None
        raise


def download(item, token, output):
    """Save the product as <name>.zip. Returns the path and whether the MD5 matches.

    The archive is always tested by reading it through. A different MD5 alone is only reported,
    because the service may pack a product again.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output/(Path(item["Name"]).name.removesuffix(".SAFE")+".zip")
    if path.exists():
        return path, None
    if shutil.disk_usage(output).free < item["ContentLength"]+500e6:
        raise OSError(f"Not enough disk space for {path.name} ({item['ContentLength']/1e9:.1f} GB)")
    part = path.with_name(path.name+".part")
    request = urllib.request.Request(f"{DOWNLOAD}({item['Id']})/$value",
                                     headers={**AGENT, "Authorization": f"Bearer {token}"})
    digest = hashlib.md5()
    with urllib.request.build_opener(SameService).open(request, timeout=120) as reply, open(part, "wb") as out:
        while block := reply.read(1 << 20):
            out.write(block)
            digest.update(block)
    try:
        with zipfile.ZipFile(part) as archive:
            damaged = archive.testzip()
    except zipfile.BadZipFile:
        damaged = "the archive"
    if damaged:
        part.unlink()
        raise OSError(f"{path.name} is damaged ({damaged}); run the command again")
    os.replace(part, path)
    listed = {c["Algorithm"]: c["Value"].lower() for c in item.get("Checksum", []) if c.get("Algorithm")}
    return path, digest.hexdigest() == listed["MD5"] if "MD5" in listed else None


def describe(item):
    a = item["attributes"]
    parts = [item["Name"], f"{item['ContentLength']/1e9:.1f} GB", f"covers {item['coverage']:.0f}%"]
    if "polarisationChannels" in a:
        parts += [a["polarisationChannels"].replace("&", "+"), a.get("orbitDirection", "").lower(),
                  f"track {a.get('relativeOrbitNumber')}"]
    if "cloudCover" in a:
        parts.append(f"cloud {a['cloudCover']:.1f}%")
    if not item.get("Online", True):
        parts.append("in the archive, not ready for download")
    return "  ".join(parts)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("product", choices=PRODUCTS)
    where = p.add_mutually_exclusive_group(required=True)
    where.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"))
    where.add_argument("--point", type=float, nargs=2, metavar=("LONGITUDE", "LATITUDE"))
    where.add_argument("--area", help="Vector file; its outer limits are used")
    where.add_argument("--place", help='Name, for example "Indore, India"')
    p.add_argument("--size-km", type=float, default=10, help="Width of the square around --point")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD, included")
    p.add_argument("--orbit", choices=["ascending", "descending"], help="Sentinel-1 only")
    p.add_argument("--polarisation", choices=["VV+VH", "HH+HV", "VV", "HH"], help="Sentinel-1 only")
    p.add_argument("--cloud", type=float, help="Highest cloud cover in percent, Sentinel-2 only")
    p.add_argument("--download", type=int, default=0, metavar="N", help="Download the N newest products")
    p.add_argument("--output", default="data")
    a = p.parse_args(argv)
    try:
        bbox = (a.bbox or (a.point and bbox_from_point(*a.point, a.size_km))
                or (a.area and bbox_from_file(a.area)) or bbox_from_place(a.place))
        found = search(build_query(a.product, bbox, a.start, a.end, a.orbit, a.polarisation, a.cloud), bbox)
        print(len(found), "products")
        for item in found:
            print(describe(item))
        chosen = [item for item in found if item.get("Online", True)][:a.download]
        if chosen:
            username = os.environ.get("CDSE_USERNAME") or input("Copernicus user name (email): ")
            password = os.environ.get("CDSE_PASSWORD") or getpass.getpass("Password: ")
        for item in chosen:
            # A token lasts about ten minutes, so each product gets a new one.
            path, same = download(item, get_token(username, password), a.output)
            print("Saved", path, "" if same is None else "(MD5 matches)" if same else "(MD5 differs; the archive is intact)")
    except urllib.error.HTTPError as error:
        sys.exit(f"error: the server answered {error.code} {error.reason}")
    except (OSError, ValueError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
