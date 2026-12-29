import ast
import hashlib
import http.server
import io
import json
import subprocess
import sys
import threading
import xml.etree.ElementTree as ET
import zipfile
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
import download_copernicus
import download_sentinel2
import sentinel1_grd
import sentinel1_grd_snappy
from draw_boxes import draw_boxes
from grid_over_area import grid_over_area
from photos_to_jpeg import photos_to_jpeg
from points_at_image_time import points_at_image_time, time_from_name
from select_tiles import select_tiles
from tiff_to_jp2 import tiff_to_jp2
from zip_shapefiles import zip_shapefiles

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


def scene_item(name, cloud, area):
    return {"id": name, "properties": {"eo:cloud_cover": cloud}, "geometry": box(*area).__geo_interface__}


def test_sentinel2_search_reads_every_page_and_sorts(monkeypatch):
    whole = (74, 21, 77, 24)
    pages = {"first": {"features": [scene_item("half", 0, (74, 21, 75.5, 24)), scene_item("cloudy", 60, whole)],
                       "links": [{"rel": "next", "href": "second"}]},
             "second": {"features": [scene_item("fair", 9, whole), scene_item("clear", 1, whole),
                                     scene_item("away", 0, (10, 10, 11, 11))], "links": []}}
    asked = []

    def answer(url):
        asked.append(url)
        return pages["second" if url == "second" else "first"]
    monkeypatch.setattr(download_sentinel2, "get_json", answer)
    found = download_sentinel2.search([75, 22, 76, 23], "2026-11-01", "2026-11-30", 20)
    assert [(i["id"], i["coverage"]) for i in found] == [("clear", 100), ("fair", 100), ("half", 50)]
    assert len(asked) == 2 and "2026-11-01T00%3A00%3A00Z%2F2026-11-30T23%3A59%3A59Z" in asked[0]
    for bad in ([76, 22, 75, 23], [75, 22, 76, 95]):
        with pytest.raises(ValueError):
            download_sentinel2.search(bad, "2026-11-01", "2026-11-30")
    with pytest.raises(ValueError, match="after"):
        download_sentinel2.search([75, 22, 76, 23], "2026-12-01", "2026-11-30")


def test_sentinel2_areas(tmp_path, monkeypatch):
    west, south, east, north = download_sentinel2.bbox_from_point(75.86, 22.72, 10)
    square = gpd.GeoSeries([box(west, south, east, north)], crs=4326).to_crs(32643)
    assert square.area[0] == pytest.approx(1e8, rel=0.01)
    vector(tmp_path/"a.gpkg", [box(X, Y, X+1000, Y+1000)])
    assert download_sentinel2.bbox_from_file(tmp_path/"a.gpkg")[0] == pytest.approx(75, abs=0.01)
    monkeypatch.setattr(download_sentinel2, "get_json", lambda url: [
        {"boundingbox": ["22.5", "22.9", "75.7", "76.0"], "display_name": "Indore"}] if "Indore" in url else [])
    assert download_sentinel2.bbox_from_place("Indore") == [75.7, 22.5, 76.0, 22.9]
    with pytest.raises(ValueError, match="not found"):
        download_sentinel2.bbox_from_place("Nowhere")


class RangeServer(http.server.BaseHTTPRequestHandler):
    """Serves the files of a folder and supports partial requests, as Amazon S3 does."""
    folder = None
    ranges = []

    def log_message(self, *_):
        pass

    def do_HEAD(self):
        self.do_GET(False)

    def do_GET(self, body=True):
        path = self.folder/self.path.strip("/")
        if not path.is_file():
            self.send_error(404)
            return
        data, wanted = path.read_bytes(), self.headers.get("Range")
        total = len(data)
        if wanted:
            first, last = wanted.removeprefix("bytes=").split("-")
            first, last = int(first), min(int(last) if last else total-1, total-1)
            self.ranges.append((path.name, first))
            data = data[first:last+1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {first}-{last}/{total}")
        else:
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if body:
            self.wfile.write(data)


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    RangeServer.folder, RangeServer.ranges = tmp_path, []
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeServer) as running:
        threading.Thread(target=running.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{running.server_port}"
        running.shutdown()


def test_sentinel2_download_continues_and_checks(tmp_path, server):
    content = bytes(range(256))*4000
    (tmp_path/"B04.tif").write_bytes(content)
    red = {"href": f"{server}/B04.tif", "file:size": len(content),
           "file:checksum": "1220"+hashlib.sha256(content).hexdigest()}
    item = {"id": "S2", "assets": {"red": red}}
    (tmp_path/"d/S2").mkdir(parents=True)
    (tmp_path/"d/S2/red.tif.part").write_bytes(content[:1000])
    saved, = download_sentinel2.download(item, ["red"], tmp_path/"d")
    assert saved.read_bytes() == content and RangeServer.ranges == [("B04.tif", 1000)]
    # A complete but damaged leftover is replaced.
    (tmp_path/"e/S2").mkdir(parents=True)
    (tmp_path/"e/S2/red.tif.part").write_bytes(b"x"*len(content))
    assert download_sentinel2.download(item, ["red"], tmp_path/"e")[0].read_bytes() == content
    red["file:checksum"] = "1220"+"0"*64
    with pytest.raises(OSError, match="damaged"):
        download_sentinel2.download(item, ["red"], tmp_path/"f")
    assert not list((tmp_path/"f/S2").glob("red*"))
    red["file:size"] = 10**18
    with pytest.raises(OSError, match="disk space"):
        download_sentinel2.download(item, ["red"], tmp_path/"g")
    with pytest.raises(ValueError, match="Not available: nope"):
        download_sentinel2.download(item, ["nope"], tmp_path/"d")


def test_sentinel2_clip_lines_up_and_copies_pixels(tmp_path, server):
    random = np.random.default_rng(0)
    fine = random.integers(1000, 9000, (600, 600)).astype("uint16")
    coarse = random.integers(1, 11, (300, 300)).astype("uint8")
    write(tmp_path/"B04.tif", fine, 10, tiled=True, blockxsize=256, blockysize=256)
    write(tmp_path/"SCL.tif", coarse, 20, tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(tmp_path/"B04.tif", "r+") as src:
        src.scales, src.offsets = (0.0001,), (-0.1,)
    item = {"id": "S2", "assets": {"red": {"href": f"{server}/B04.tif"}, "scl": {"href": f"{server}/SCL.tif"}}}
    area = gpd.GeoSeries([box(X+1005, Y-3005, X+2995, Y-2005)], crs=32643).to_crs(4326).total_bounds.tolist()
    red, scl = download_sentinel2.download(item, ["red", "scl"], tmp_path/"d", area)
    with rasterio.open(red) as r, rasterio.open(scl) as c:
        assert r.bounds == c.bounds and r.scales == (0.0001,) and r.offsets == (-0.1,)
        left, bottom, right, top = r.bounds
        assert left <= X+1005 and right >= X+2995 and top >= Y-2005 and bottom <= Y-3005
        assert (left-X) % 60 == (Y-top) % 60 == 0
        row, column = int((Y-top)/10), int((left-X)/10)
        np.testing.assert_array_equal(r.read(1), fine[row:row+r.height, column:column+r.width])
        np.testing.assert_array_equal(c.read(1), coarse[row//2:row//2+c.height, column//2:column//2+c.width])
    with pytest.raises(ValueError, match="outside"):
        download_sentinel2.clip(f"{server}/B04.tif", tmp_path/"x.tif", [70, 10, 70.1, 10.1])


# A stand-in for SNAP's gpt program. It reads the graph and writes a small result in the layout
# and with the header text that SNAP uses (EnviHeader.java in ESA's snap-engine).
FAKE_GPT = r"""#!{python}
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
graph = ET.parse(sys.argv[1]).getroot()
nodes = {{n.get("id"): n for n in graph.findall("node")}}
if nodes["Read"].find("parameters/file").text.count("broken"):
    sys.exit(1)
target = Path(nodes["Write"].find("parameters/file").text)
folder = target.with_suffix(".data")
folder.mkdir()
target.write_text("<Dimap_Document/>")
values = np.array([[0.1, 1.0, 0.0], [-0.02, 0.01, 10.0]])
for band, factor in (("Sigma0_VH", 0.1), ("Sigma0_VV", 1.0)):
    (values*factor).astype(">f4").tofile(folder/(band+".img"))
    (folder/(band+".hdr")).write_text("ENVI\ndescription = {{" + band + "}}\nsamples = 3\nlines = 2\nbands = 1\n"
        "header offset = 0\nfile type = ENVI Standard\ndata type = 4\ninterleave = bsq\nbyte order = 1\n"
        "map info = {{UTM,1.0,1.0,580000.0,2520000.0,10.0,10.0,43,North,World Geodetic System 1984,units=Meters}}\n")
"""


@pytest.fixture
def grd(tmp_path):
    path = tmp_path/"S1A_IW_GRDH_1SDV_20261129T003000_TEST.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("X.SAFE/manifest.safe", "<a><gml:coordinates>22.0,74.5 22.4,77.0 23.9,76.7 23.5,74.2"
                                                 "</gml:coordinates></a>")
    return path


@pytest.fixture
def gpt(tmp_path):
    path = tmp_path/"gpt"
    path.write_text(FAKE_GPT.format(python=sys.executable))
    path.chmod(0o755)
    return str(path)


def test_utm_zone(grd):
    assert sentinel1_grd.utm_epsg(75.86, 22.72) == 32643
    assert sentinel1_grd.utm_epsg(-70.6, -33.4) == 32719
    assert sentinel1_grd.utm_epsg(180, 10) == 32660
    assert sentinel1_grd.choose_epsg(grd) == 32643
    assert sentinel1_grd.choose_epsg(grd, [78.1, 22, 78.3, 23]) == 32644


def test_sar_graph_order_and_settings(grd):
    # Names and choices taken from the @Parameter lines of the operators in ESA's microwave-toolbox.
    known = {"Read": {"file"}, "Write": {"file", "formatName"}, "Remove-GRD-Border-Noise": set(),
             "Apply-Orbit-File": {"orbitType", "continueOnFail"}, "ThermalNoiseRemoval": {"removeThermalNoise"},
             "Calibration": {"outputSigmaBand", "outputImageScaleInDb"}, "Subset": {"geoRegion", "copyMetadata"},
             "Speckle-Filter": {"filter"},
             "Terrain-Correction": {"demName", "pixelSpacingInMeter", "mapProjection", "nodataValueAtSea"}}
    text = sentinel1_grd.build_graph(grd, "out.dim", 32643, 20, [75.7, 22.6, 76, 22.8], "Refined Lee")
    nodes = ET.fromstring(text).findall("node")
    assert [n.get("id") for n in nodes] == [
        "Read", "Apply-Orbit-File", "Remove-GRD-Border-Noise", "ThermalNoiseRemoval", "Calibration", "Subset",
        "Speckle-Filter", "Terrain-Correction", "Write"]
    for before, node in zip([None, *nodes], nodes):
        assert {p.tag for p in node.find("parameters")} == known[node.get("id")]
        links = [s.get("refid") for s in node.find("sources")]
        assert links == ([before.get("id")] if before is not None else [])
    assert nodes[1].find("parameters/orbitType").text == "Sentinel Precise (Auto Download)"
    assert nodes[7].find("parameters/mapProjection").text == "EPSG:32643"
    assert nodes[7].find("parameters/nodataValueAtSea").text == "true"
    short = ET.fromstring(sentinel1_grd.build_graph(grd, "out.dim", 32643)).findall("node")
    assert len(short) == 7


@pytest.mark.skipif(sys.platform == "win32", reason="The stand-in program is a script")
def test_sar_run_with_stand_in(tmp_path, grd, gpt):
    results = sentinel1_grd.preprocess(grd, tmp_path/"out", gpt=gpt)
    assert sorted(results) == ["VH", "VV"]
    with rasterio.open(results["VV"]) as src:
        data = src.read(1)
        assert src.crs.to_epsg() == 32643 and src.transform == from_origin(580000, 2520000, 10, 10)
        assert src.tags()["units"] == "dB"
    np.testing.assert_allclose(data, [[-10, 0, np.nan], [np.nan, -20, 10]], atol=1e-5)
    np.testing.assert_allclose(read(results["VH"])[0, :2], [-20, -10], atol=1e-5)
    assert sorted(p.name for p in (tmp_path/"out").iterdir()) == sorted(p.name for p in results.values())
    linear = sentinel1_grd.preprocess(grd, tmp_path/"lin", gpt=gpt, linear=True)
    assert read(linear["VV"])[1, 2] == 10


def test_sar_errors(tmp_path, grd, gpt):
    broken = grd.rename(tmp_path/"broken_GRDH.zip")
    with pytest.raises(RuntimeError, match="SNAP stopped"):
        sentinel1_grd.preprocess(broken, tmp_path/"o", gpt=gpt)
    with pytest.raises(ValueError, match="not a Sentinel-1 GRD"):
        sentinel1_grd.preprocess("S1A_IW_SLC__1SDV.zip", tmp_path/"o", gpt=gpt)
    with pytest.raises(FileNotFoundError, match="Install SNAP"):
        sentinel1_grd.preprocess(broken, tmp_path/"o", gpt=str(tmp_path/"nothing"))


# bands and no data --------------------------------------------------------

def test_extract_bands_keeps_order_and_pixels(tmp_path, scene):
    path, data = scene
    gh.extract_bands(path, tmp_path/"rgb.tif", [3, 1])
    with rasterio.open(tmp_path/"rgb.tif") as src:
        assert np.array_equal(src.read(), data[[2, 0]]) and src.nodata == 0
        assert src.transform == from_origin(X, Y, 10, 10)


def test_fill_nodata_value(tmp_path):
    data = np.array([[1, np.nan, 3], [-9, 5, np.inf]], "float32")
    write(tmp_path/"a.tif", data, nodata=-9)
    gh.fill_nodata_value(tmp_path/"a.tif", tmp_path/"b.tif", -1)
    assert read(tmp_path/"b.tif").tolist() == [[1, -1, 3], [-1, 5, -1]]
    with pytest.raises(ValueError, match="real value"):
        gh.fill_nodata_value(tmp_path/"a.tif", tmp_path/"c.tif", 5)
    write(tmp_path/"bytes.tif", np.ones((2, 2), "uint8"))
    with pytest.raises(ValueError, match="does not fit"):
        gh.fill_nodata_value(tmp_path/"bytes.tif", tmp_path/"d.tif", -1)


def test_trim_nodata_moves_the_corner(tmp_path):
    data = np.zeros((2, 6, 8), "uint16")
    data[0, 2, 3], data[1, 4, 5] = 7, 8
    write(tmp_path/"a.tif", data)
    gh.trim_nodata(tmp_path/"a.tif", tmp_path/"b.tif")
    with rasterio.open(tmp_path/"b.tif") as src:
        assert np.array_equal(src.read(), data[:, 2:5, 3:6])
        assert (src.bounds.left, src.bounds.top) == (X+30, Y-20)
    write(tmp_path/"empty.tif", np.zeros((3, 3), "uint8"))
    with pytest.raises(ValueError, match="no valid pixels"):
        gh.trim_nodata(tmp_path/"empty.tif", tmp_path/"c.tif")


def test_select_tiles(tmp_path):
    folder = tmp_path/"tiles"
    folder.mkdir()
    good = np.arange(1, 101, dtype="float32").reshape(10, 10)
    one_missing, nan = good.copy(), good.copy()
    one_missing[0, 0], nan[:5] = 0, np.nan
    for name, data in dict(good=good, one_missing=one_missing, nan=nan, flat=good*0+5, small=good[:, :6]).items():
        write(folder/f"{name}.tif", data)
    result = select_tiles(folder, tmp_path/"strict", 10)
    assert result == {"good.tif": None, "one_missing.tif": "no data 1.0%", "nan.tif": "no data 50.0%",
                      "flat.tif": "one value only", "small.tif": "size 6 x 10"}
    assert [p.name for p in (tmp_path/"strict").iterdir()] == ["good.tif"]
    assert len(list(folder.iterdir())) == 5  # nothing is deleted
    assert select_tiles(folder, tmp_path/"loose", 10, max_nodata=1)["one_missing.tif"] is None
    with pytest.raises(ValueError, match="different"):
        select_tiles(folder, folder)


# conversion ---------------------------------------------------------------

def test_jp2(tmp_path):
    rng = np.random.default_rng(0)
    data = (rng.integers(1, 3000, (3, 8, 8), "uint16")).repeat(16, 1).repeat(16, 2)
    path = write(tmp_path/"a.tif", data)
    tiff_to_jp2(path, tmp_path/"same.jp2")
    with rasterio.open(tmp_path/"same.jp2") as src:
        assert src.driver == "JP2OpenJPEG" and np.array_equal(src.read(), data)
        assert src.crs.to_epsg() == 32643 and src.transform.almost_equals(from_origin(X, Y, 10, 10))
    tiff_to_jp2(path, tmp_path/"small.jp2", quality=5)
    assert (tmp_path/"small.jp2").stat().st_size < (tmp_path/"same.jp2").stat().st_size
    with pytest.raises(ValueError, match="Quality"):
        tiff_to_jp2(path, tmp_path/"b.jp2", quality=32650)
    with pytest.raises(ValueError, match="float32"):
        tiff_to_jp2(write(tmp_path/"f.tif", np.ones((4, 4), "float32")), tmp_path/"f.jp2")


def test_photos_keep_position_and_stand_upright(tmp_path):
    folder = tmp_path/"photos"
    folder.mkdir()
    exif = Image.Exif()
    exif[274] = 6  # the camera was held sideways
    exif.get_ifd(34853).update({1: "S", 2: (22.0, 43.0, 12.0), 3: "W", 4: (75.0, 51.0, 36.0)})
    Image.new("RGB", (40, 20), "red").save(folder/"a.jpg", exif=exif)
    Image.new("RGB", (40, 20)).save(folder/"b.JPG")
    count, points = photos_to_jpeg(folder, tmp_path/"out")
    assert count == 2 and list(points["photo"]) == ["a.jpg"]
    assert points.geometry.iloc[0].coords[0] == pytest.approx((-75.86, -22.72))
    with Image.open(tmp_path/"out"/"a.jpg") as image:
        assert image.size == (20, 40) and image.getexif().get(274, 1) == 1


def test_heic_photo(tmp_path):
    heif = pytest.importorskip("pillow_heif")
    heif.register_heif_opener()
    folder = tmp_path/"photos"
    folder.mkdir()
    exif = Image.Exif()
    exif.get_ifd(34853).update({1: "N", 2: (22.0, 43.0, 12.0), 3: "E", 4: (75.0, 51.0, 36.0)})
    Image.new("RGB", (64, 32), "blue").save(folder/"IMG_1.HEIC", format="HEIF", exif=exif.tobytes())
    count, points = photos_to_jpeg(folder, tmp_path/"out")
    assert count == 1 and points.geometry.iloc[0].coords[0] == pytest.approx((75.86, 22.72))


def test_draw_boxes(tmp_path):
    Image.new("RGB", (100, 60), "white").save(tmp_path/"a.jpg")
    coco = {"images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "gone.jpg"}, {"id": 3, "file_name": "x.jpg"}],
            "categories": [{"id": 5, "name": "ship"}],
            "annotations": [{"image_id": 1, "category_id": 5, "bbox": [20, 30, 40, 20]},
                            {"image_id": 2, "category_id": 5, "bbox": [0, 0, 5, 5]}]}
    (tmp_path/"c.json").write_text(json.dumps(coco))
    written, missing = draw_boxes(tmp_path/"c.json", tmp_path, tmp_path/"out")
    assert [p.name for p in written] == ["a_boxes.png"] and missing == ["gone.jpg"]
    image = np.asarray(Image.open(written[0])).astype(int)
    orange = (abs(image-[0xE6, 0x9F, 0]).sum(axis=2) == 0)
    assert orange[50, 20:61].all() and orange[30:51, 60].all() and not orange[40, 40] and not orange[52:].any()


# vector tools -------------------------------------------------------------

def test_grid(tmp_path):
    vector(tmp_path/"a.gpkg", [box(X, Y, X+2000, Y+1000), box(X+5500, Y+100, X+5900, Y+200)], name=["one", "two"])
    grid = grid_over_area(tmp_path/"a.gpkg", 1000)
    assert list(grid["name"]) == ["one", "one", "two"] and list(grid["cell"]) == [1, 2, 1]
    assert grid.geometry.iloc[0].equals(box(X, Y, X+1000, Y+1000))
    assert grid["centre"].iloc[2].coords[0] == (X+5500, Y+500)
    far = grid_over_area(tmp_path/"a.gpkg", 1000, "EPSG:4326")
    assert far.crs.to_epsg() == 4326 and far.to_crs(32643).area.iloc[0] == pytest.approx(1e6, rel=1e-6)
    with pytest.raises(ValueError):
        grid_over_area(tmp_path/"a.gpkg", 0)


def test_points_at_image_time(tmp_path):
    image = write(tmp_path/"S1D_IW_GRDH_1SDV_20261124T005315_20261124T005340_x.tif", np.ones((100, 100), "uint8"))
    inside = gpd.GeoSeries([Point(X+500, Y-500)], crs=32643).to_crs(4326).iloc[0]
    rows = [("A", "2026-11-24 00:50:15", inside.x), ("A", "2026-11-24T00:54:15Z", inside.x),
            ("B", "2026-11-24T06:23:15+05:30", inside.x), ("C", "2026-11-23 00:53:15", inside.x),
            ("D", "2026-11-24 00:53:15", inside.x+1), ("E", "unknown", inside.x)]
    (tmp_path/"t.csv").write_text("ship,time,lon,lat\n"+"".join(f"{s},{t},{x},{inside.y}\n" for s, t, x in rows))
    every = points_at_image_time(tmp_path/"t.csv", image, "time", "lon", "lat", 5)
    assert list(every["ship"]) == ["A", "A", "B"]  # C is a day early, D is outside
    assert list(every["minutes_from_image"]) == [-3, 1, 0]
    closest = points_at_image_time(tmp_path/"t.csv", image, "time", "lon", "lat", 5, "ship")
    assert dict(zip(closest["ship"], closest["minutes_from_image"])) == {"A": 1, "B": 0}
    with pytest.raises(ValueError, match="--image-time"):
        time_from_name("scene.tif")


def test_zip_shapefiles(tmp_path):
    folder = tmp_path/"in"
    folder.mkdir()
    for name in ("ships", "ships_2"):
        vector(folder/f"{name}.shp", [Point(X, Y)], id=[1])
    paths = zip_shapefiles(folder, tmp_path/"out")
    assert [p.name for p in paths] == ["ships.zip", "ships_2.zip"]
    assert all(n.startswith("ships.") for n in zipfile.ZipFile(paths[0]).namelist())
    assert len(gpd.read_file(paths[1])) == 1 and (folder/"ships.shp").exists()
    (folder/"ships.dbf").unlink()
    with pytest.raises(ValueError, match="incomplete"):
        zip_shapefiles(folder, tmp_path/"out")


# Copernicus Data Space ----------------------------------------------------

AREA = [75.8, 22.6, 75.95, 22.8]


def product(number, content=b"", **more):
    return {"Id": str(number), "Name": f"S1D_{number}.SAFE", "ContentLength": len(content), "Online": True,
            "ContentDate": {"Start": "2026-11-24T00:53:15Z"}, "GeoFootprint": box(75.8, 22.6, 75.875, 22.8).__geo_interface__,
            "Checksum": [{"Algorithm": "MD5", "Value": hashlib.md5(content).hexdigest()}],
            "Attributes": [{"Name": "polarisationChannels", "Value": "VV&VH"}], **more}


def test_copernicus_query():
    url = download_copernicus.build_query("S1-GRD", AREA, "2026-11-01", "2026-11-30", "descending", "VV+VH")
    query = download_copernicus.urllib.parse.parse_qs(url.split("?")[1])
    text = query["$filter"][0]
    assert "'IW_GRDH_1S'" in text and "'DESCENDING'" in text and "'VV&VH'" in text  # & is part of the value
    assert "Start ge 2026-11-01T00" in text and "Start lt 2026-12-01T00" in text  # the last day is included
    assert "POLYGON((75.800000 22.600000," in text and "+" not in url
    cloudy = download_copernicus.build_query("S2-L2A", AREA, "2026-11-01", "2026-11-30", cloud=20)
    assert "'cloudCover' and att/OData.CSC.DoubleAttribute/Value le 20.00" in download_copernicus.urllib.parse.unquote(cloudy)
    for wrong in (dict(product="S1-GRD", cloud=20), dict(product="S2-L2A", orbit="ascending")):
        with pytest.raises(ValueError):
            download_copernicus.build_query(bbox=AREA, start="2026-11-01", end="2026-11-30", **wrong)


def test_copernicus_search_reads_every_page(monkeypatch):
    pages = {"first": {"value": [product(1)], "@odata.nextLink": "second"}, "second": {"value": [product(1), product(2)]}}
    monkeypatch.setattr(download_copernicus, "get_json", pages.get)
    found = download_copernicus.search("first", AREA)
    assert [i["Id"] for i in found] == ["1", "2"] and found[0]["coverage"] == pytest.approx(50)
    assert "VV+VH" in download_copernicus.describe(found[0])


@pytest.fixture
def archive(monkeypatch):
    """Stand-in for the download service. Keeps the headers it received."""
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as file:
        file.writestr("S1D_1.SAFE/manifest.safe", "test "*1000)
    seen = {"content": memory.getvalue(), "headers": []}

    class Opener:
        def open(self, request, timeout):
            seen["headers"].append((request.full_url, request.get_header("Authorization")))
            return io.BytesIO(seen["content"])
    monkeypatch.setattr(download_copernicus.urllib.request, "build_opener", lambda *a: Opener())
    return seen


def test_copernicus_download(tmp_path, archive):
    item = product(1, archive["content"])
    path, same = download_copernicus.download(item, "secret", tmp_path)
    assert path.name == "S1D_1.zip" and same and zipfile.is_zipfile(path)
    assert archive["headers"] == [("https://download.dataspace.copernicus.eu/odata/v1/Products(1)/$value", "Bearer secret")]
    assert download_copernicus.download(item, "secret", tmp_path)[0] == path and len(archive["headers"]) == 1
    archive["content"] = archive["content"][:-100]
    with pytest.raises(OSError, match="damaged"):
        download_copernicus.download(product(2), "secret", tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["S1D_1.zip"]


@pytest.mark.parametrize("address, allowed", [
    ("https://download.dataspace.copernicus.eu/x", True), ("https://example.com/x", False),
    ("https://dataspace.copernicus.eu.example.com/x", False), ("http://download.dataspace.copernicus.eu/x", False)])
def test_copernicus_login_stays_on_the_service(address, allowed):
    request = download_copernicus.urllib.request.Request("https://download.dataspace.copernicus.eu/a",
                                                         headers={"Authorization": "Bearer secret"})
    follow = lambda: download_copernicus.SameService().redirect_request(request, None, 302, "", {}, address)
    if allowed:
        assert follow().full_url == address
    else:
        with pytest.raises(OSError, match="another site"):
            follow()


class FakeSnappy:
    """A stand-in for SNAP's Python interface. It records the calls and writes with the stand-in for gpt."""
    def __init__(self, gpt):
        self.calls, self.write_error, outer = [], None, self
        self.File, self.ProgressMonitor = str, SimpleNamespace(NULL=None)

        class HashMap(dict):
            put = dict.__setitem__

        class Product:
            def dispose(self):
                pass

        class GPF:
            @staticmethod
            def createProduct(operator, values, source):
                outer.calls.append((operator, dict(values)))
                return Product()

            @staticmethod
            def writeProduct(product, path, file_format, incremental, monitor):
                assert file_format == "BEAM-DIMAP"
                if outer.write_error:
                    raise RuntimeError(outer.write_error)
                graph = Path(path).with_name("fake.xml")
                graph.write_text(f"<graph><node id='Read'><parameters><file>x</file></parameters></node>"
                                 f"<node id='Write'><parameters><file>{path}</file></parameters></node></graph>")
                subprocess.run([gpt, str(graph)], check=True)

        class ProductIO:
            @staticmethod
            def readProduct(path):
                return None if "broken" in path else Product()
        self.HashMap, self.GPF, self.ProductIO = HashMap, GPF, ProductIO


@pytest.mark.skipif(sys.platform == "win32", reason="The stand-in program is a script")
def test_sar_snappy_gives_the_same_files_as_gpt(tmp_path, grd, gpt):
    fake = FakeSnappy(gpt)
    options = dict(bbox=[75.7, 22.6, 76, 22.8], speckle_filter="Lee", pixel_size=20)
    with_gpt = sentinel1_grd.preprocess(grd, tmp_path/"a", gpt=gpt, **options)
    with_python = sentinel1_grd_snappy.preprocess(grd, tmp_path/"b", snappy=fake, **options)
    assert [p.name for p in with_gpt.values()] == [p.name for p in with_python.values()]
    for polarisation, path in with_gpt.items():
        np.testing.assert_array_equal(read(path), read(with_python[polarisation]))
    assert [c[0] for c in fake.calls] == ["Apply-Orbit-File", "Remove-GRD-Border-Noise", "ThermalNoiseRemoval",
                                          "Calibration", "Subset", "Speckle-Filter", "Terrain-Correction"]
    assert fake.calls[2][1] == {"removeThermalNoise": True}
    assert fake.calls[3][1] == {"outputSigmaBand": True, "outputImageScaleInDb": False}
    assert fake.calls[6][1] == {"demName": "Copernicus 30m Global DEM", "pixelSpacingInMeter": 20.0,
                                "mapProjection": "EPSG:32643", "nodataValueAtSea": True}


@pytest.mark.skipif(sys.platform == "win32", reason="The stand-in program is a script")
def test_sar_snappy_folder_and_errors(tmp_path, grd, gpt, monkeypatch, capsys):
    folder = tmp_path/"products"
    folder.mkdir()
    (folder/"notes.txt").write_text("x")
    with pytest.raises(FileNotFoundError, match="No Sentinel-1 GRD"):
        sentinel1_grd_snappy.find_products(folder)
    good = grd.rename(folder/grd.name)
    (folder/"broken_GRDH.zip").write_bytes(good.read_bytes())
    monkeypatch.setattr(sentinel1_grd_snappy, "load_snappy", lambda max_memory=None: FakeSnappy(gpt))
    with pytest.raises(SystemExit, match="1 of 2 products failed"):
        sentinel1_grd_snappy.main([str(folder), str(tmp_path/"out")])
    assert "could not read broken_GRDH.zip" in capsys.readouterr().err
    assert len(list((tmp_path/"out").iterdir())) == 2
    monkeypatch.undo()
    monkeypatch.setitem(sys.modules, "esa_snappy", None)
    monkeypatch.setitem(sys.modules, "snappy", None)
    with pytest.raises(RuntimeError, match="was not found"):
        sentinel1_grd_snappy.load_snappy()
    monkeypatch.setitem(sys.modules, "snappy", SimpleNamespace())
    with pytest.raises(RuntimeError, match="compression library"):
        sentinel1_grd_snappy.load_snappy()


def test_sar_bbox_outside_product(tmp_path, grd, gpt, monkeypatch):
    sentinel1_grd.check_bbox(grd, [75.7, 22.6, 76, 22.8])
    sentinel1_grd.check_bbox(grd, [76.5, 23, 79, 25])  # partly inside
    for run in (lambda b: sentinel1_grd.preprocess(grd, tmp_path/"o", bbox=b, gpt=gpt),
                lambda b: sentinel1_grd_snappy.preprocess(grd, tmp_path/"o", bbox=b, snappy=FakeSnappy(gpt))):
        with pytest.raises(ValueError, match="bbox is outside .* 74.20 22.00 77.00 23.90"):
            run([1, 50, 1.2, 50.2])
        with pytest.raises(ValueError, match="west south east north"):
            run([76, 22.6, 75.7, 22.8])
    # Inside the bounding rectangle, but beside the tilted outline
    with pytest.raises(ValueError, match="outside"):
        sentinel1_grd.check_bbox(grd, [74.21, 22.01, 74.25, 22.05])
    monkeypatch.setattr(sentinel1_grd, "read_footprint", lambda p: [(179, 0), (-179, 0), (-179, 2), (179, 2)])
    sentinel1_grd.check_bbox(grd, [179.2, 0.5, 179.8, 1])


def test_sar_snappy_out_of_memory_leaves_no_file(tmp_path, grd, gpt):
    fake = FakeSnappy(gpt)
    fake.write_error = "Java heap space"
    with pytest.raises(RuntimeError, match="Java heap space"):
        sentinel1_grd_snappy.preprocess(grd, tmp_path/"o", snappy=fake)
    assert list((tmp_path/"o").iterdir()) == []


def test_sar_memory_limit(tmp_path, grd, gpt, monkeypatch):
    commands, run = [], subprocess.run
    monkeypatch.setattr(sentinel1_grd.subprocess, "run", lambda c, **k: commands.append(c) or run(c, **k))
    sentinel1_grd.preprocess(grd, tmp_path/"a", gpt=gpt, max_memory="4G", memory="1G")
    sentinel1_grd.preprocess(grd, tmp_path/"b", gpt=gpt)
    assert commands[0][2:] == ["-e", "-c", "1G", "-J-Xmx4G"] and commands[1][2:] == ["-e"]
    for wrong in ("4", "4 GB", "0G", "lots"):
        with pytest.raises(ValueError, match="must look like"):
            sentinel1_grd.preprocess(grd, tmp_path/"c", gpt=gpt, max_memory=wrong)
    fake = SimpleNamespace(GPF=None)
    monkeypatch.setenv("_JAVA_OPTIONS", "-Dx=1")
    monkeypatch.setitem(sys.modules, "snappy", fake)
    with pytest.raises(RuntimeError, match="already loaded"):
        sentinel1_grd_snappy.load_snappy("4G")
    monkeypatch.delitem(sys.modules, "snappy")
    monkeypatch.syspath_prepend(tmp_path)
    (tmp_path/"esa_snappy.py").write_text("GPF = None")
    assert sentinel1_grd_snappy.load_snappy("4G").GPF is None
    assert sentinel1_grd_snappy.os.environ["_JAVA_OPTIONS"] == "-Dx=1 -Xmx4G"
    del sys.modules["esa_snappy"]


def test_notebook_is_valid_python():
    path = Path(__file__).parents[1]/"data_acquisition/GEE/gee_catalogue_data_download.ipynb"
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
