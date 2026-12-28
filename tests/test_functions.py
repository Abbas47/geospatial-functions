import ast
import hashlib
import http.server
import json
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
import download_sentinel2
import sentinel1_grd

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


def test_notebook_is_valid_python():
    path = Path(__file__).parents[1]/"data_acquisition/GEE/gee_catalogue_data_download.ipynb"
    for cell in json.loads(path.read_text())["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == []
