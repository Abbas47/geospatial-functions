"""Sentinel-1 GRD products to calibrated, terrain-corrected GeoTIFFs, using ESA SNAP.

python data_preprocessing/SAR/sentinel1_grd.py S1A_IW_GRDH_1SDV_....zip output/ --bbox 75.7 22.6 76.0 22.8

Writes one file per polarisation, in decibels, on a UTM grid. Needs ESA SNAP 10 to 14
(https://step.esa.int). SNAP downloads the orbit file and the elevation model itself.

The steps, their order and their settings follow the help pages of the SNAP operators:
orbit file, GRD border noise, thermal noise, calibration to sigma0, optional subset,
optional speckle filter, range-Doppler terrain correction. Decibels are calculated here
and not in SNAP, so that zero and negative values become no data.
"""
import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from shapely.geometry import Polygon, box

FILTERS = ["Boxcar", "Median", "Frost", "Gamma Map", "Lee", "Refined Lee", "Lee Sigma"]


def read_footprint(product):
    """[(longitude, latitude), ...] from manifest.safe in a .zip file or .SAFE folder."""
    product = Path(product)
    if product.is_dir():
        text = (product/"manifest.safe").read_text()
    else:
        with zipfile.ZipFile(product) as archive:
            names = [n for n in archive.namelist() if n.endswith("manifest.safe")]
            if not names:
                raise ValueError(f"{product.name} has no manifest.safe")
            text = archive.read(names[0]).decode()
    found = re.search(r"<gml:coordinates>([^<]+)</gml:coordinates>", text)
    if not found:
        raise ValueError(f"{product.name} has no footprint")
    pairs = [pair.split(",") for pair in found[1].split()]
    return [(float(lon), float(lat)) for lat, lon in pairs]


def check_bbox(product, bbox):
    """Stop early if the area is not west south east north, or is outside the product."""
    if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
        raise ValueError("bbox must be west south east north")
    footprint = Polygon(read_footprint(product))
    west, south, east, north = footprint.bounds
    # A product across the date line has longitudes near -180 and 180, so its outline is not usable here.
    if east-west <= 180 and not footprint.intersects(box(*bbox)):
        raise ValueError(f"bbox is outside {Path(product).name}, which covers about "
                         f"{west:.2f} {south:.2f} {east:.2f} {north:.2f} (west south east north)")


def check_memory(value):
    """Memory limit in the form that Java takes, for example 4G or 3500M."""
    if not re.fullmatch(r"[1-9]\d*[MG]", value):
        raise ValueError(f"max memory must look like 4G or 3500M, not {value}")
    return value


def utm_epsg(longitude, latitude):
    """EPSG code of the UTM zone. Ignores the special zones of Norway and Svalbard."""
    return (32600 if latitude >= 0 else 32700)+min(int((longitude+180)//6)+1, 60)


def choose_epsg(product, bbox=None):
    """UTM zone of the centre of the area that is processed."""
    if bbox:
        return utm_epsg((bbox[0]+bbox[2])/2, (bbox[1]+bbox[3])/2)
    longitudes, latitudes = zip(*read_footprint(product))
    if max(longitudes)-min(longitudes) > 180:
        raise ValueError("The product crosses the date line; give --epsg")
    return utm_epsg((min(longitudes)+max(longitudes))/2, (min(latitudes)+max(latitudes))/2)


def build_graph(product, target, epsg, pixel_size=10, bbox=None, speckle_filter=None, orbit="precise",
                keep_sea=False):
    """SNAP processing graph as XML."""
    product = Path(product).resolve()
    steps = [
        ("Read", {"file": product/"manifest.safe" if product.is_dir() else product}),
        ("Apply-Orbit-File", {"orbitType": f"Sentinel {orbit.capitalize()} (Auto Download)",
                              "continueOnFail": "false"}),
        # Before thermal noise removal, as the operator help asks.
        ("Remove-GRD-Border-Noise", {}),
        ("ThermalNoiseRemoval", {"removeThermalNoise": "true"}),
        ("Calibration", {"outputSigmaBand": "true", "outputImageScaleInDb": "false"}),
    ]
    if bbox:
        west, south, east, north = bbox
        ring = [(west, south), (east, south), (east, north), (west, north), (west, south)]
        steps.append(("Subset", {"geoRegion": "POLYGON((" + ", ".join(f"{x} {y}" for x, y in ring) + "))",
                                 "copyMetadata": "true"}))
    if speckle_filter:
        steps.append(("Speckle-Filter", {"filter": speckle_filter}))
    steps += [
        ("Terrain-Correction", {"demName": "Copernicus 30m Global DEM", "pixelSpacingInMeter": float(pixel_size),
                                "mapProjection": f"EPSG:{epsg}", "nodataValueAtSea": str(not keep_sea).lower()}),
        ("Write", {"file": Path(target).resolve(), "formatName": "BEAM-DIMAP"}),
    ]
    graph = ET.Element("graph", id="sentinel1-grd")
    ET.SubElement(graph, "version").text = "1.0"
    previous = None
    for operator, parameters in steps:
        node = ET.SubElement(graph, "node", id=operator)
        ET.SubElement(node, "operator").text = operator
        sources = ET.SubElement(node, "sources")
        if previous:
            ET.SubElement(sources, "sourceProduct", refid=previous)
        values = ET.SubElement(node, "parameters")
        for name, value in parameters.items():
            ET.SubElement(values, name).text = str(value)
        previous = operator
    ET.indent(graph)
    return ET.tostring(graph, encoding="unicode")


def to_decibels(source, target, epsg, linear=False):
    """One SNAP band to a compressed GeoTIFF. Values of zero or less become no data (NaN)."""
    valid = 0
    with rasterio.open(source) as src:
        # The coordinate system is the one that was asked for. SNAP's own header is not reliable for it.
        with rasterio.open(target, "w", driver="GTiff", width=src.width, height=src.height, count=1,
                           dtype="float32", crs=f"EPSG:{epsg}", transform=src.transform, nodata=np.nan,
                           tiled=True, compress="deflate", predictor=3, BIGTIFF="IF_SAFER") as dst:
            for _, window in dst.block_windows(1):
                data = src.read(1, window=window).astype("float64")
                good = np.isfinite(data) & (data > 0)
                data = np.where(good, data, np.nan)
                dst.write((data if linear else 10*np.log10(data)).astype("float32"), 1, window=window)
                valid += int(good.sum())
            dst.set_band_description(1, Path(source).stem + ("" if linear else "_dB"))
            dst.update_tags(units="linear power" if linear else "dB")
    if not valid:
        Path(target).unlink()
        raise RuntimeError(f"{Path(source).name} has no valid pixels; is --bbox inside the product?")
    return valid


def find_gpt(path=None):
    """SNAP's command-line program, gpt."""
    found = shutil.which(path or "gpt")
    if not found:
        raise FileNotFoundError("SNAP's gpt program was not found. Install SNAP, or give its path with --gpt, "
                                "for example --gpt ~/esa-snap/bin/gpt")
    return found


def preprocess(product, output_folder, epsg=None, pixel_size=10, bbox=None, speckle_filter=None, orbit="precise",
               keep_sea=False, linear=False, gpt=None, memory=None, scratch=None, max_memory=None):
    """Process one product. Returns {polarisation: file}."""
    product, output_folder = Path(product), Path(output_folder)
    if "_GRD" not in product.name:
        raise ValueError(f"{product.name} is not a Sentinel-1 GRD product")
    if bbox:
        check_bbox(product, bbox)
    limit = [f"-J-Xmx{check_memory(max_memory)}"] if max_memory else []
    program = find_gpt(gpt)
    epsg = epsg or choose_epsg(product, bbox)
    output_folder.mkdir(parents=True, exist_ok=True)
    name = product.name.removesuffix(".zip").removesuffix(".SAFE")
    with tempfile.TemporaryDirectory(dir=scratch or output_folder) as folder:
        graph = Path(folder)/"graph.xml"
        target = Path(folder)/"result.dim"
        graph.write_text(build_graph(product, target, epsg, pixel_size, bbox, speckle_filter, orbit, keep_sea))
        command = [program, str(graph), "-e"] + (["-c", memory] if memory else []) + limit
        if subprocess.run(command).returncode:
            raise RuntimeError("SNAP stopped with an error; its message is above")
        bands = sorted(Path(folder, "result.data").glob("Sigma0_*.img"))
        if not bands:
            raise RuntimeError("SNAP finished but wrote no sigma0 band")
        results = {}
        for band in bands:
            polarisation = band.stem.removeprefix("Sigma0_")
            path = output_folder/f"{name}_{polarisation}_sigma0{'' if linear else '_dB'}.tif"
            to_decibels(band, path, epsg, linear)
            results[polarisation] = path
    return results


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("product", help="Sentinel-1 GRD .zip file or .SAFE folder")
    p.add_argument("output_folder")
    p.add_argument("--bbox", type=float, nargs=4, metavar=("WEST", "SOUTH", "EAST", "NORTH"),
                   help="Area to process, in degrees; much faster than a whole product")
    p.add_argument("--pixel-size", type=float, default=10, help="Metres")
    p.add_argument("--epsg", type=int, help="Projected coordinate system in metres; the UTM zone by default")
    p.add_argument("--speckle-filter", choices=FILTERS, help="No filter by default")
    p.add_argument("--orbit", choices=["precise", "restituted"], default="precise",
                   help="Precise orbits are ready a few weeks after the image; use restituted before that")
    p.add_argument("--keep-sea", action="store_true", help="Keep areas without elevation, such as the sea")
    p.add_argument("--linear", action="store_true", help="Write linear power, not decibels")
    p.add_argument("--gpt", help="Path of SNAP's gpt program")
    p.add_argument("--max-memory",
                   help="Most memory that SNAP's Java may use, for example 4G; SNAP's own setting by default")
    p.add_argument("--memory", help="SNAP tile cache, a part of that memory, for example 1G")
    p.add_argument("--scratch", help="Folder for large temporary files")
    p.add_argument("--print-graph", action="store_true", help="Show the SNAP graph and stop")
    a = p.parse_args(argv)
    try:
        if a.print_graph:
            epsg = a.epsg or choose_epsg(a.product, a.bbox)
            print(build_graph(a.product, "result.dim", epsg, a.pixel_size, a.bbox, a.speckle_filter, a.orbit,
                              a.keep_sea))
            return
        for path in preprocess(a.product, a.output_folder, a.epsg, a.pixel_size, a.bbox, a.speckle_filter, a.orbit,
                               a.keep_sea, a.linear, a.gpt, a.memory, a.scratch, a.max_memory).values():
            print(path)
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
