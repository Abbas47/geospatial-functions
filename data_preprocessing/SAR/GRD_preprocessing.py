"""Sentinel-1 GRD to terrain-corrected backscatter in decibels, one GeoTIFF per polarisation.

python data_preprocessing/SAR/GRD_preprocessing.py products/ output/ --pixel-size 10

Needs ESA SNAP with its Python interface (esa_snappy, or snappy in older versions).
Steps: orbit file, thermal noise removal, calibration to sigma0, Lee speckle filter,
terrain correction with SRTM, optional subset, decibels.

The step functions build on the public script by wajuqi:
https://github.com/wajuqi/Sentinel-1-preprocessing-using-Snappy
"""
import argparse
from pathlib import Path


def load_snappy():
    try:
        import esa_snappy as snappy
    except ImportError:
        try:
            import snappy
        except ImportError:
            raise SystemExit("ESA SNAP with its Python interface is not installed") from None
    return snappy


def run_step(snappy, operator, source, **parameters):
    """Run one SNAP operator."""
    values = snappy.HashMap()
    for name, value in parameters.items():
        values.put(name, value)
    return snappy.GPF.createProduct(operator, values, source)


def polarisations(product):
    """Polarisations with an intensity band, for example ["VH", "VV"]."""
    names = list(product.getBandNames())
    return [p for p in ("VH", "VV", "HH", "HV") if f"Intensity_{p}" in names]


def preprocess(snappy, product, polarisation, pixel_size=10.0, projection="WGS84(DD)", subset_wkt=None):
    """All steps for one polarisation."""
    data = run_step(snappy, "Apply-Orbit-File", product, orbitType="Sentinel Precise (Auto Download)")
    data = run_step(snappy, "ThermalNoiseRemoval", data, removeThermalNoise=True)
    data = run_step(snappy, "Calibration", data, outputSigmaBand=True, outputImageScaleInDb=False,
                    sourceBands=f"Intensity_{polarisation}", selectedPolarisations=polarisation)
    data = run_step(snappy, "Speckle-Filter", data, filter="Lee", filterSizeX=5, filterSizeY=5)
    data = run_step(snappy, "Terrain-Correction", data, demName="SRTM 3Sec",
                    demResamplingMethod="BILINEAR_INTERPOLATION", imgResamplingMethod="BILINEAR_INTERPOLATION",
                    pixelSpacingInMeter=float(pixel_size), mapProjection=projection,
                    nodataValueAtSea=False, saveSelectedSourceBand=True)
    if subset_wkt:
        data = run_step(snappy, "Subset", data, geoRegion=subset_wkt)
    return run_step(snappy, "LinearToFromdB", data)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input_folder", help="Folder with Sentinel-1 GRD .zip files")
    p.add_argument("output_folder")
    p.add_argument("--pixel-size", type=float, default=10, help="Metres")
    p.add_argument("--subset", help="Area to keep, as WKT in longitude and latitude")
    a = p.parse_args(argv)
    files = sorted(Path(a.input_folder).glob("*.zip"))
    if not files:
        raise SystemExit("No .zip files in the input folder")
    snappy = load_snappy()
    for path in files:
        product = snappy.ProductIO.readProduct(str(path))
        for polarisation in polarisations(product):
            folder = Path(a.output_folder)/polarisation
            folder.mkdir(parents=True, exist_ok=True)
            result = preprocess(snappy, product, polarisation, a.pixel_size, subset_wkt=a.subset)
            target = folder/f"{path.stem}_{polarisation}_sigma0_dB"
            snappy.ProductIO.writeProduct(result, str(target), "GeoTIFF")
            print(target)
        product.dispose()


if __name__ == "__main__":
    main()
