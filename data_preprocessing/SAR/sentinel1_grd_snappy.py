"""Sentinel-1 GRD products to calibrated, terrain-corrected GeoTIFFs, using ESA SNAP from Python.

python data_preprocessing/SAR/sentinel1_grd_snappy.py products/ output/ --bbox 75.7 22.6 76.0 22.8

Same steps, settings and output files as sentinel1_grd.py, which runs SNAP's gpt program instead.
This one needs SNAP's Python interface: esa_snappy, or snappy in older versions. Use it to work with
the SNAP products inside Python; use sentinel1_grd.py if the Python interface is not set up.
"""
import argparse
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from sentinel1_grd import FILTERS, build_graph, check_bbox, check_memory, choose_epsg, to_decibels


def load_snappy(max_memory=None):
    """SNAP's Python interface. The memory limit works only before SNAP is first loaded in a Python session."""
    if max_memory:
        limit = f"-Xmx{check_memory(max_memory)}"
        if "esa_snappy" in sys.modules or "snappy" in sys.modules:
            raise RuntimeError("SNAP is already loaded; set max_memory before that")
        # SNAP starts Java with the limit in its own settings file; Java lets this variable overrule it.
        os.environ["_JAVA_OPTIONS"] = f"{os.environ.get('_JAVA_OPTIONS', '')} {limit}".strip()
    try:
        import esa_snappy as snappy
    except ImportError:
        try:
            import snappy
        except ImportError:
            raise RuntimeError("SNAP's Python interface (esa_snappy or snappy) was not found. "
                               "Set it up, or use sentinel1_grd.py") from None
    if not hasattr(snappy, "GPF"):
        raise RuntimeError("The installed snappy is the compression library, not SNAP's Python interface")
    return snappy


def read_steps(graph):
    """[(operator, parameters), ...] of a graph, without reading and writing."""
    steps = []
    for node in ET.fromstring(graph).findall("node"):
        if node.get("id") in ("Read", "Write"):
            continue
        parameters = {}
        for item in node.find("parameters"):
            value = item.text
            if value in ("true", "false"):
                value = value == "true"
            elif item.tag == "pixelSpacingInMeter":
                value = float(value)
            parameters[item.tag] = value
        steps.append((node.get("id"), parameters))
    return steps


def run_steps(snappy, source, steps):
    """Pass a SNAP product through the operators. Returns the last SNAP product."""
    for operator, parameters in steps:
        values = snappy.HashMap()
        for name, value in parameters.items():
            values.put(name, value)
        source = snappy.GPF.createProduct(operator, values, source)
    return source


def preprocess(product, output_folder, epsg=None, pixel_size=10, bbox=None, speckle_filter=None, orbit="precise",
               keep_sea=False, linear=False, scratch=None, snappy=None):
    """Process one product. Returns {polarisation: file}."""
    product, output_folder = Path(product), Path(output_folder)
    if "_GRD" not in product.name:
        raise ValueError(f"{product.name} is not a Sentinel-1 GRD product")
    if bbox:
        check_bbox(product, bbox)
    snappy = snappy or load_snappy()
    epsg = epsg or choose_epsg(product, bbox)
    output_folder.mkdir(parents=True, exist_ok=True)
    name = product.name.removesuffix(".zip").removesuffix(".SAFE")
    steps = read_steps(build_graph(product, "result.dim", epsg, pixel_size, bbox, speckle_filter, orbit, keep_sea))
    with tempfile.TemporaryDirectory(dir=scratch or output_folder) as folder:
        source = snappy.ProductIO.readProduct(str(product/"manifest.safe" if product.is_dir() else product))
        if source is None:
            raise RuntimeError(f"SNAP could not read {product.name}")
        try:
            result = run_steps(snappy, source, steps)
            # Not ProductIO.writeProduct: when SNAP runs out of memory, that leaves holes and gives no error.
            snappy.GPF.writeProduct(result, snappy.File(str(Path(folder)/"result.dim")), "BEAM-DIMAP", False,
                                    snappy.ProgressMonitor.NULL)
            result.dispose()
        finally:
            source.dispose()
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


def find_products(path):
    """The product itself, or every GRD .zip file and .SAFE folder in a folder."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist")
    if path.is_file() or path.name.endswith(".SAFE"):
        return [path]
    found = sorted(p for p in path.iterdir() if "_GRD" in p.name and p.suffix in (".zip", ".SAFE"))
    if not found:
        raise FileNotFoundError(f"No Sentinel-1 GRD products in {path}")
    return found


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("products", help="Sentinel-1 GRD .zip file or .SAFE folder, or a folder of them")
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
    p.add_argument("--max-memory",
                   help="Most memory that SNAP's Java may use, for example 4G; SNAP's own setting by default")
    p.add_argument("--scratch", help="Folder for large temporary files")
    a = p.parse_args(argv)
    failed = []
    try:
        products = find_products(a.products)
        snappy = load_snappy(a.max_memory)
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"error: {error}")
    for product in products:
        try:
            for path in preprocess(product, a.output_folder, a.epsg, a.pixel_size, a.bbox, a.speckle_filter, a.orbit,
                                   a.keep_sea, a.linear, a.scratch, snappy).values():
                print(path)
        except (OSError, ValueError, RuntimeError) as error:  # SNAP's own errors arrive as RuntimeError
            print(f"error: {product.name}: {error}", file=sys.stderr)
            failed.append(product)
    if failed:
        sys.exit(f"{len(failed)} of {len(products)} products failed")


if __name__ == "__main__":
    main()
