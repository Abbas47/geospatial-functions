import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin
from shapely.geometry import Point, box

import geospatial_helper as gh
from check_raster import check_raster
from cocojson_to_PngJpegMask import coco_to_masks
from convert_jp2_to_tiff import safe_to_tiff
from convert_tiff_to_img import tiff_to_image
from pixel_to_latlon import boxes_to_polygons
from shp_to_TiffMask import polygons_to_mask
from slicing_numpy import slice_scene
from slicing_rasterio import slice_raster
from stitch import stitch_rasters, stitch_tiles
import download_sentinel2
import GRD_preprocessing

X, Y = 500000, 2500000


def write(path, data, size=10, nodata=0, driver="GTiff", **options):
    data = np.atleast_3d(data.T).T if data.ndim == 2 else data
    with rasterio.open(path, "w", driver=driver, width=data.shape[2], height=data.shape[1], count=len(data),
                       dtype=data.dtype, crs="EPSG:32643", transform=from_origin(X, Y, size, size),
                       nodata=nodata, **options) as dst:
        dst.write(data)
    return path


def read(path, band=1):
    with rasterio.open(path) as src:
        return src.read(band)


def vector(path, shapes, **columns):
    gpd.GeoDataFrame(columns, geometry=shapes, crs="EPSG:32643").to_file(path)
    return path


@pytest.fixture
def scene(tmp_path):
    data = np.arange(1, 1+3*30*40, dtype="uint16").reshape(3, 30, 40)
    data[:, :2, :2] = 0
    return write(tmp_path/"scene.tif", data), data


# helper ------------------------------------------------------------------

def test_dms_sign():
    assert gh.dms_to_dd(-75, 30, 0) == -75.5
    assert gh.dms_to_dd(0, 30, 0, "S") == -0.5
    assert gh.dms_to_dd(22, 43, 12) == pytest.approx(22.72)
    with pytest.raises(ValueError):
        gh.dms_to_dd(1, 0, 0, "north")


def test_points_and_buffer_area(tmp_path):
    (tmp_path/"p.csv").write_text("name,lon,lat\nIndore,75.86,22.72\n")
    gh.create_shp(tmp_path/"p.csv", tmp_path/"p.gpkg", "EPSG:4326", "lon", "lat")
    gh.buffer(tmp_path/"p.gpkg", 3, tmp_path/"b.gpkg", 100, "EPSG:4326")
    result = gpd.read_file(tmp_path/"b.gpkg")
    assert result.crs.to_epsg() == 4326
    assert result.to_crs(32643).area[0] == pytest.approx(200*200, rel=0.001)


def test_reproject_extent_and_extract_band(tmp_path, scene):
    path, data = scene
    gh.reproject_raster("EPSG:4326", path, tmp_path/"r.tif")
    with rasterio.open(tmp_path/"r.tif") as src:
        assert src.crs.to_epsg() == 4326 and src.count == 3
        assert src.bounds == pytest.approx(gh.get_extent(path, "EPSG:4326"), abs=2e-4)
    gh.extract_band(path, tmp_path/"b.tif", 2)
    np.testing.assert_array_equal(gh.raster(tmp_path/"b.tif", 1)[0], data[1])


def test_normalize_and_stretch_ignore_nodata(tmp_path, scene):
    path, data = scene
    gh.normalize_band(path, tmp_path/"n.tif")
    result = read(tmp_path/"n.tif")
    assert np.isnan(result[:2, :2]).all() and np.nanmin(result) == 0 and np.nanmax(result) == 1
    gh.scale_image(path, tmp_path/"s.tif")
    result = read(tmp_path/"s.tif")
    assert (result[:2, :2] == 0).all() and result[2:].min() >= 1 and result.max() == 255
    with pytest.raises(ValueError):
        gh.normalize_band(write(tmp_path/"flat.tif", np.ones((4, 4), "uint8")), tmp_path/"x.tif")


def test_normalized_difference_uses_offset(tmp_path):
    path = write(tmp_path/"i.tif", np.array([[[2700, 1100, 0]], [[1300, 900, 1300]]], "uint16"))
    gh.normalized_difference(path, tmp_path/"v.tif", 1, 2, 0.0001, -0.1)
    result = read(tmp_path/"v.tif")[0]
    assert result[0] == pytest.approx((.17-.03)/(.17+.03))
    assert np.isnan(result[1:]).all()  # negative reflectance, and no data


def test_clip(tmp_path, scene):
    path, data = scene
    area = vector(tmp_path/"a.gpkg", [box(X+100, Y-200, X+200, Y-100)])
    gh.clip_raster(path, area, tmp_path/"c.tif")
    np.testing.assert_array_equal(read(tmp_path/"c.tif"), data[0, 10:20, 10:20])


def test_polygon_statistics(tmp_path, scene):
    path, data = scene
    areas = vector(tmp_path/"a.gpkg", [box(X, Y-30, X+40, Y), box(X+9000, Y, X+9100, Y+100)])
    result = gh.extract_polygonvalue(path, areas, tmp_path/"o.gpkg")
    values = data[0, :3, :4][data[0, :3, :4] > 0]
    assert result["count"].tolist() == [8, 0]
    assert result["mean"][0] == pytest.approx(values.mean()) and result["std"][0] == pytest.approx(values.std())
    assert np.isnan(result["mean"][1])
    assert len(gpd.read_file(tmp_path/"o.gpkg")) == 2


def test_sample_points(tmp_path, scene):
    path, data = scene
    points = vector(tmp_path/"p.gpkg", [Point(X+55, Y-75), Point(X+5, Y-5), Point(X-50, Y)])
    result = gh.sample_points(path, points, tmp_path/"o.gpkg")
    assert result.band_2[0] == data[1, 7, 5]
    assert np.isnan(result.band_1[1:]).all()


def test_mask_to_polygons_and_back(tmp_path):
    mask = np.zeros((20, 20), "uint8")
    mask[2:6, 3:9], mask[10:15, 10:12] = 1, 7
    path = write(tmp_path/"m.tif", mask, nodata=None)
    result = gh.mask_to_polygons(path, tmp_path/"m.gpkg")
    assert dict(zip(result.value, result.area)) == {1: 2400, 7: 1000}
    polygons_to_mask(tmp_path/"m.gpkg", path, tmp_path/"back.tif", "value")
    np.testing.assert_array_equal(read(tmp_path/"back.tif"), mask)


def test_image_to_pandas():
    table = gh.image_to_pandas(np.arange(12).reshape(2, 2, 3))
    assert table.shape == (4, 3) and table.Blue_Channel.tolist() == [2, 5, 8, 11]


class FakeS3:
    def __init__(self, keys=()):
        self.keys, self.sent = keys, []

    def upload_file(self, Filename, Bucket, Key):
        self.sent.append((Bucket, Key))

    def get_paginator(self, _):
        pages = [{"Contents": [{"Key": k}]} for k in self.keys]
        return SimpleNamespace(paginate=lambda **_: pages)

    def download_file(self, bucket, key, target):
        Path(target).write_text(key)


def test_s3(tmp_path):
    (tmp_path/"a.tif").write_text("x")
    (tmp_path/".hidden").write_text("x")
    client = FakeS3()
    gh.s3_upload("bucket", str(tmp_path), "raw", client)
    assert client.sent == [("bucket", "raw/a.tif")]
    saved = gh.s3_download("bucket", "raw/", str(tmp_path/"in"), FakeS3(["raw/", "raw/a.tif", "raw/x/b.tif"]))
    assert [Path(s).relative_to((tmp_path/"in").resolve()).as_posix() for s in saved] == ["a.tif", "x/b.tif"]
    with pytest.raises(ValueError):
        gh.s3_download("bucket", "raw/", str(tmp_path/"in"), FakeS3(["raw/../../evil"]))


# scripts -----------------------------------------------------------------

def test_check_raster(tmp_path, scene):
    good = check_raster(scene[0])
    assert good["problems"] == [] and good["band_statistics"][0]["nodata_percent"] == pytest.approx(4/12, abs=.001)
    data = np.zeros((2, 10, 10), "uint8")
    data[1, 0] = 5
    problems = " ".join(check_raster(write(tmp_path/"bad.tif", data))["problems"])
    assert "Band 1 has no valid pixels" in problems and "Band 2 has one value" in problems and "90% no data" in problems


@pytest.mark.parametrize("shape,step", [((200, 200), 100), ((150, 170, 3), 100), ((150, 170), 50)])
def test_array_tiles_round_trip(shape, step):
    image = (np.arange(np.prod(shape)) % 60000).reshape(shape).astype("uint16")
    tiles = slice_scene(image, (100, 100), (step, step))
    result = stitch_tiles(tiles, shape, (100, 100), (step, step))
    assert result.dtype == image.dtype
    np.testing.assert_array_equal(result, image)
    with pytest.raises(ValueError):
        stitch_tiles(tiles[1:], shape, (100, 100), (step, step))


def test_raster_tiles_round_trip(tmp_path, scene):
    path, data = scene
    tiles = slice_raster(path, tmp_path/"t", 16, 16)
    assert len(tiles) == 6
    stitch_rasters(tiles, tmp_path/"joined.tif")
    with rasterio.open(tmp_path/"joined.tif") as src:
        np.testing.assert_array_equal(src.read(), data)
        assert src.transform == from_origin(X, Y, 10, 10)
    # The first tile holds no data, and the others at the edges are too small.
    assert [t.name for t in slice_raster(path, tmp_path/"u", 16, 16, True)] == ["scene_0_16.tif"]


def test_tiff_to_image(tmp_path, scene):
    tiff_to_image(scene[0], tmp_path/"i.png", (3, 2, 1))
    image = np.asarray(Image.open(tmp_path/"i.png"))
    assert image.shape == (30, 40, 3) and (image[:2, :2] == 0).all() and image.max() == 255


def test_boxes_use_pixel_edges(tmp_path, scene):
    label = {"annotation": {"coord": {"x": 1, "y": 2, "width": 3, "height": 4}}}
    (tmp_path/"l.json").write_text(json.dumps({"objects": [label]}))
    result = boxes_to_polygons(tmp_path/"l.json", scene[0], tmp_path/"b.gpkg")
    assert result.total_bounds.tolist() == [X+10, Y-60, X+40, Y-20]
    assert boxes_to_polygons(tmp_path/"l.json", scene[0], tmp_path/"b.geojson", "EPSG:4326").crs.to_epsg() == 4326


def test_polygon_mask_keeps_grid_and_input(tmp_path, scene):
    before = hashlib.sha256(scene[0].read_bytes()).digest()
    areas = vector(tmp_path/"a.gpkg", [box(X, Y-50, X+100, Y)])
    mask = polygons_to_mask(areas, scene[0], tmp_path/"m.tif")
    assert mask.shape == (30, 40) and (mask == 1).sum() == 46 and (mask == 255).sum() == 4
    assert hashlib.sha256(scene[0].read_bytes()).digest() == before


def test_coco_masks_keep_every_object(tmp_path):
    def note(i, category, x):
        return {"id": i, "image_id": 1, "category_id": category, "iscrowd": 0, "area": 16, "bbox": [x, 2, 4, 4],
                "segmentation": [[x, 2, x+4, 2, x+4, 6, x, 6]]}
    (tmp_path/"c.json").write_text(json.dumps({
        "images": [{"id": 1, "file_name": "one.jpg", "width": 20, "height": 10},
                   {"id": 2, "file_name": "two.jpg", "width": 5, "height": 5}],
        "categories": [{"id": 4, "name": "tree"}, {"id": 9, "name": "water"}],
        "annotations": [note(1, 9, 1), note(2, 4, 8), note(3, 4, 14)]}))
    written, values = coco_to_masks(tmp_path/"c.json", tmp_path/"m", ["tree", "water"])
    mask = np.asarray(Image.open(written[0]))
    assert values == {"tree": 1, "water": 2} and len(written) == 2
    assert (mask == 1).sum() == 32 and (mask == 2).sum() == 16
    assert np.asarray(Image.open(written[1])).max() == 0
    written, _ = coco_to_masks(tmp_path/"c.json", tmp_path/"b", binary=True)
    assert set(np.unique(np.asarray(Image.open(written[0])))) == {0, 255}


@pytest.mark.parametrize("layout", ["L1C", "L2A"])
def test_safe_folder(tmp_path, layout):
    images = tmp_path/"p.SAFE/GRANULE/L/IMG_DATA"
    red = np.random.default_rng(0).integers(1000, 5000, (240, 240)).astype("uint16")
    swir = np.full((120, 120), 2000, "uint16")
    for band, size, data in (("B04", 10, red), ("B11", 20, swir)):
        folder = images if layout == "L1C" else images/f"R{size}m"
        folder.mkdir(parents=True, exist_ok=True)
        ending = "" if layout == "L1C" else f"_{size}m"
        write(folder/f"T43QEF_20261129T053201_{band}{ending}.jp2", data, size, None, "JP2OpenJPEG",
              QUALITY="100", REVERSIBLE="YES")
    assert safe_to_tiff(tmp_path/"p.SAFE", tmp_path/"o.tif") == ["B04", "B11"]
    with rasterio.open(tmp_path/"o.tif") as src:
        assert src.descriptions == ("B04", "B11") and src.res == (10, 10) and src.shape == (240, 240)
        np.testing.assert_array_equal(src.read(1), red)
        assert (src.read(2) == 2000).all()
    with pytest.raises(ValueError, match="B08"):
        safe_to_tiff(tmp_path/"p.SAFE", tmp_path/"x.tif", ["B08"])


def test_sentinel2_search_and_download(tmp_path, monkeypatch):
    source = tmp_path/"B04.tif"
    source.write_bytes(b"abc"*1000)
    good = "1220"+hashlib.sha256(source.read_bytes()).hexdigest()
    item = {"id": "S2", "assets": {"red": {"href": source.as_uri(), "file:checksum": good}}}
    scenes = {"features": [{"id": n, "properties": {"eo:cloud_cover": c}} for n, c in (("a", 9), ("b", 60), ("c", 1))]}
    monkeypatch.setattr(download_sentinel2, "get_json", lambda url: scenes if "/search?" in url else item)
    assert [i["id"] for i in download_sentinel2.search([75, 22, 76, 23], "2026-11-01", "2026-11-30", 20)] == ["c", "a"]
    folder = download_sentinel2.download("S2", ["red"], tmp_path/"d")
    assert (folder/"red.tif").read_bytes() == source.read_bytes()
    item["assets"]["red"]["file:checksum"] = "1220"+"0"*64
    with pytest.raises(OSError, match="damaged"):
        download_sentinel2.download("S2", ["red"], tmp_path/"e")
    with pytest.raises(ValueError, match="Not available"):
        download_sentinel2.download("S2", ["nope"], tmp_path/"d")


def test_sar_steps_order_and_parameters():
    """Checks the calls made to SNAP with a stand-in. It does not run SNAP."""
    calls = []

    class Map(dict):
        put = dict.__setitem__

    def create(operator, values, source):
        calls.append((operator, dict(values)))
        return operator
    snappy = SimpleNamespace(HashMap=Map, GPF=SimpleNamespace(createProduct=create))
    GRD_preprocessing.preprocess(snappy, "product", "VV", 40)
    assert [c[0] for c in calls] == ["Apply-Orbit-File", "ThermalNoiseRemoval", "Calibration", "Speckle-Filter",
                                     "Terrain-Correction", "LinearToFromdB"]
    assert calls[2][1]["sourceBands"] == "Intensity_VV" and calls[4][1]["pixelSpacingInMeter"] == 40


def test_notebook_is_valid_python():
    path = Path(__file__).parents[1]/"data_acquisition/GEE/gee_catalogue_data_download.ipynb"
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
