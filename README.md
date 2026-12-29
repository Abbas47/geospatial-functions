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
| Find Sentinel-1 and Sentinel-2 products in the Copernicus Data Space; download with a free account | `data_acquisition/sentinel/download_copernicus.py` |
| Stack the bands of a Sentinel-2 `.SAFE` folder into one GeoTIFF | `data_acquisition/sentinel/convert_jp2_to_tiff.py` |
| Download Sentinel-2, Landsat 8 or MODIS from Google Earth Engine | `data_acquisition/GEE/gee_catalogue_data_download.ipynb` |
| Check a GeoTIFF for common problems | `data_check/check_raster.py` |
| Copy only the usable tiles of a folder, with a report | `data_check/select_tiles.py` |
| Sentinel-1 GRD to terrain-corrected backscatter in decibels, with ESA SNAP's `gpt` program | `data_preprocessing/SAR/sentinel1_grd.py` |
| The same through SNAP's Python interface, for one product or a folder | `data_preprocessing/SAR/sentinel1_grd_snappy.py` |
| Cut a GeoTIFF into tiles that keep their position | `data_slicing/slicing_rasterio.py` |
| Cut an image into equal arrays | `data_slicing/slicing_numpy.py` |
| Join tiles again | `data_stitching/stitch.py` |
| GeoTIFF to PNG or JPEG | `data_annotation/convert_tiff_to_img/convert_tiff_to_img.py` |
| GeoTIFF to JPEG 2000 | `data_conversion/tiff_to_jp2.py` |
| Phone photos (HEIC) to JPEG, and their GPS positions to points | `data_conversion/photos_to_jpeg.py` |
| Boxes in pixels to polygons on the ground | `data_annotation/pixel_to_latlon/pixel_to_latlon.py` |
| Labelled polygons to a mask | `data_annotation/shp_to_tiff/shp_to_TiffMask.py` |
| COCO annotations to masks | `data_annotation/cocoJSON_to_PNG_JPEG/cocojson_to_PngJpegMask.py` |
| Draw COCO boxes on their images, to check labels | `data_annotation/draw_boxes/draw_boxes.py` |
| Cover areas with square cells of a fixed size | `vector_tools/grid_over_area.py` |
| Records (ships, vehicles, readings) taken near the time and place of an image | `vector_tools/points_at_image_time.py` |
| Each shapefile, with all its parts, into its own zip | `vector_tools/zip_shapefiles.py` |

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
| `trim_nodata`, `fill_nodata_value` | Cut empty edges; give missing pixels one value |
| `reproject_raster`, `get_extent` | Change or read the coordinate system |
| `extract_band`, `extract_bands`, `raster`, `image_to_pandas` | Read or copy bands |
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
| Tile selection, JPEG 2000, trimming, grid | Automated tests with known answers, and runs on part of the Indore scene |
| COCO masks, box drawing, photos, records near an image, shapefile zips, S3 | Automated tests only; S3 with a stand-in, not a real bucket |
| Sentinel-2 download | Automated tests with a local server; clipped pixels compared with a full tile; and a live run for Indore from the public archive with `--place` and `--clip` |
| Copernicus Data Space | Every product type searched in the live catalogue; the download tested with a stand-in. **No product has been downloaded with an account yet** |
| Sentinel-1 preprocessing | Setting names compared with ESA's source code for SNAP 10 to 14, and automated tests of both scripts with stand-ins for SNAP. Both also run in SNAP 8 on part of a real scene of southern Thailand (22 December 2022), with SRTM elevation: identical outputs. On a scene with known pixel values, calibration was within 0.001 dB and positions within 2 m of the expected ones. **Not yet run with SNAP 10 to 14 or with the Copernicus elevation model** |
| Earth Engine notebook | Syntax only. **It was not run**, because it needs an account |

## Limits

- Most functions read whole bands into memory. For very large images, cut them into tiles first.
- Label masks hold class numbers from 1 to 254; 0 is background and 255 is no data.
- JPEG output is for viewing only. Class masks are always PNG or GeoTIFF.

## Download Sentinel-2

```bash
# List the scenes over a place, the best first
python data_acquisition/sentinel/download_sentinel2.py --place "Indore, India" --start 2026-11-01 --end 2026-11-30

# Download 10 x 10 km around a point from the best scene with at most 20% cloud
python data_acquisition/sentinel/download_sentinel2.py --point 75.86 22.72 --size-km 10 \
  --start 2026-11-01 --end 2026-11-30 --cloud 20 --download 1 --clip --assets red nir scl
```

- **No account.** Images come from [Earth Search](https://earth-search.aws.element84.com/v1).
- **`--clip` reads only your area.** The second example reads 13 MB instead of 481 MB. Pixels are not changed, and bands
  of 10, 20 and 60 m line up.
- **Area:** `--bbox`, `--point`, `--area` with a vector file, or `--place` with a name from OpenStreetMap.
- **Whole tiles** continue after an interruption and are checked against the checksum of the archive.
- The cloud percentage is for the whole tile. Use the `scl` band to check your own area.

## Sentinel-1

![Sentinel-1 backscatter around Pattani, Thailand, in VV and VH, 22 December 2022](docs/sentinel1_pattani.png)

*Pattani, Thailand, 22 December 2022: a real GRD scene after the steps below, 22 x 16 km at 10 m, with the Lee filter and
SRTM elevation, in SNAP 8. The town and port are bright, calm water is dark. Both scripts gave identical pixels.
Contains modified Copernicus Sentinel data 2022.*

Find and download the images:

```bash
python data_acquisition/sentinel/download_copernicus.py S1-GRD --point 75.86 22.72 --start 2026-11-01 --end 2026-11-30 \
  --polarisation VV+VH --download 1
```

Searching needs no account. Downloading needs a free one from the
[Copernicus Data Space](https://dataspace.copernicus.eu); the script asks for the login and does not store it. Accounts
with two-factor authentication do not work with this script.

Then process them:

```bash
python data_preprocessing/SAR/sentinel1_grd.py S1A_IW_GRDH_1SDV_....zip output --bbox 75.7 22.6 76.0 22.8
```

This needs [ESA SNAP](https://step.esa.int), a free program. The script writes a SNAP processing graph and runs it
with SNAP's command-line tool, `gpt`. The steps and their order follow ESA's help pages:

1. Apply the orbit file
2. Remove GRD border noise, before thermal noise as ESA asks
3. Remove thermal noise
4. Calibrate to sigma0
5. Cut to the area of `--bbox`, and filter speckle if `--speckle-filter` is given
6. Terrain correction with the Copernicus 30 m elevation model

The script itself converts to decibels. SNAP's own step writes values of zero or less as about 0 dB, which looks like
a very bright target; here they become no data. `--print-graph` shows the graph without running SNAP.

There are two scripts with the same steps, settings and output names:

| Script | Runs SNAP through | Choose it when |
|---|---|---|
| `sentinel1_grd.py` | The `gpt` command-line program | You want the simplest setup |
| `sentinel1_grd_snappy.py` | The Python interface, `esa_snappy` (`snappy` in older versions) | You want a whole folder in one run, or the SNAP products inside Python |

```bash
python data_preprocessing/SAR/sentinel1_grd_snappy.py products/ output --bbox 75.7 22.6 76.0 22.8 --speckle-filter Lee
```

SNAP can use most of a computer's memory. On a computer with 16 GB, set a limit with `--max-memory 4G`, in either script,
and process a part of the scene with `--bbox`. `--memory` in `sentinel1_grd.py` sets only SNAP's tile cache.

## Provenance

This version was prepared with AI assistance.

## License

MIT, see [LICENSE](LICENSE).
