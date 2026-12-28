# Geospatial functions

[![Tests](https://github.com/Abbas47/geospatial-functions/actions/workflows/tests.yml/badge.svg)](https://github.com/Abbas47/geospatial-functions/actions/workflows/tests.yml)

Python functions and command-line scripts for everyday satellite image work: download, check, convert, cut
into tiles, join, label and measure.

![North Indore in near infrared and red, Sentinel-2, 29 November 2026](docs/indore.jpg)

*North Indore, India, in near infrared and red. Made with `convert_tiff_to_img.py`; vegetation is red.
Contains modified Copernicus Sentinel data 2026.*

## Install

Python 3.11 or 3.12:

```bash
git clone https://github.com/Abbas47/geospatial-functions.git
cd geospatial-functions
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q
```

## Scripts

Each script shows its options with `--help`.

| Task | Script |
|---|---|
| Find and download Sentinel-2 bands, no account needed | `data_acquisition/sentinel/download_sentinel2.py` |
| Stack the bands of a Sentinel-2 `.SAFE` folder into one GeoTIFF | `data_acquisition/sentinel/convert_jp2_to_tiff.py` |
| Download Sentinel-2, Landsat 8 or MODIS from Google Earth Engine | `data_acquisition/GEE/gee_catalogue_data_download.ipynb` |
| Check a GeoTIFF for common problems | `data_check/check_raster.py` |
| Sentinel-1 GRD to backscatter in decibels, with ESA SNAP | `data_preprocessing/SAR/GRD_preprocessing.py` |
| Cut a GeoTIFF into tiles that keep their position | `data_slicing/slicing_rasterio.py` |
| Cut an image into equal arrays | `data_slicing/slicing_numpy.py` |
| Join tiles again | `data_stitching/stitch.py` |
| GeoTIFF to PNG or JPEG | `data_annotation/convert_tiff_to_img/convert_tiff_to_img.py` |
| Boxes in pixels to polygons on the ground | `data_annotation/pixel_to_latlon/pixel_to_latlon.py` |
| Labelled polygons to a mask | `data_annotation/shp_to_tiff/shp_to_TiffMask.py` |
| COCO annotations to masks | `data_annotation/cocoJSON_to_PNG_JPEG/cocojson_to_PngJpegMask.py` |

Example: from a `.SAFE` folder to tiles.

```bash
python data_acquisition/sentinel/convert_jp2_to_tiff.py product.SAFE bands.tif --bands B02 B03 B04 B08
python data_check/check_raster.py bands.tif
python data_slicing/slicing_rasterio.py bands.tif tiles --size 256 --skip-incomplete
```

## Functions

Import them from `geospatial_helper.py`:

| Function | What it does |
|---|---|
| `normalized_difference` | NDVI, NDWI and similar indices, with scale and offset |
| `clip_raster` | Cut a raster to polygons |
| `extract_polygonvalue` | Count, min, max, mean, median, std and majority per polygon |
| `sample_points` | Raster values under points |
| `mask_to_polygons` | Class raster to polygons |
| `reproject_raster`, `get_extent` | Change or read the coordinate system |
| `extract_band`, `raster`, `image_to_pandas` | Read bands |
| `normalize_band`, `scale_image`, `stretch` | Scale values to 0-1 or 8 bits, ignoring no data |
| `create_shp`, `buffer`, `dms_to_dd` | Points from CSV, buffers in metres, coordinate conversion |
| `s3_upload`, `s3_download` | Copy files to and from Amazon S3 (needs `boto3`) |

```python
from geospatial_helper import normalized_difference, extract_polygonvalue

# Band 4 is near infrared, band 3 is red. Check scale and offset in the product metadata.
normalized_difference("bands.tif", "ndvi.tif", 4, 3, scale=0.0001, offset=-0.1)
extract_polygonvalue("ndvi.tif", "fields.gpkg", "fields_ndvi.gpkg")
```

## What was tested

| Part | Test |
|---|---|
| Helper, check, slicing, stitching, tiff, labels and mask scripts | Automated tests with known answers, and runs on a real Sentinel-2 scene of Indore |
| `.SAFE` conversion | Automated tests on small L1C and L2A folders, and real Indore bands arranged as a `.SAFE` folder; not a complete ESA product |
| COCO masks, S3 | Automated tests only; S3 with a stand-in, not a real bucket |
| Sentinel-2 download | Automated tests with local files; the search address was checked against the live service |
| Sentinel-1 preprocessing | Order and settings of the steps only. **It was not run in SNAP** |
| Earth Engine notebook | Syntax only. **It was not run**, because it needs an account |

## Limits

- Most functions read whole bands into memory. For very large images, cut them into tiles first.
- Label masks hold class numbers from 1 to 254; 0 is background and 255 is no data.
- JPEG output is for viewing only. Class masks are always PNG or GeoTIFF.

## Credit

The Sentinel-1 steps build on
[Sentinel-1-preprocessing-using-Snappy](https://github.com/wajuqi/Sentinel-1-preprocessing-using-Snappy) by wajuqi.
This version was prepared with AI assistance.
