"""Small helper functions for raster and vector data. Import what you need."""
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, geometry_window, shapes
from rasterio.mask import mask as raster_mask
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from rasterio.windows import Window
from shapely.geometry import shape

CAP_STYLES = {1: "round", 2: "flat", 3: "square"}


# Vector -------------------------------------------------------------------

def dms_to_dd(d, m, s, direction=None):
    """Degrees, minutes, seconds to decimal degrees. South and west are negative.

    Give the sign on the degrees, or direction "N", "S", "E" or "W". Use direction for
    values between 0 and -1 degree, because -0 has no sign.
    """
    value = abs(d) + float(m)/60 + float(s)/3600
    if direction is None:
        return -value if d < 0 else value
    if direction.upper() not in ("N", "S", "E", "W"):
        raise ValueError("direction must be N, S, E or W")
    return -value if direction.upper() in ("S", "W") else value


def create_shp(csv_path, output_path, dst_crs, longitude, latitude):
    """Point file from a CSV; longitude and latitude are the names of its columns."""
    table = pd.read_csv(csv_path)
    points = gpd.points_from_xy(table[longitude], table[latitude])
    gpd.GeoDataFrame(table, geometry=points, crs=dst_crs).to_file(output_path)


def buffer(shp_path, buffer_shp, output_path, buffer_radius, dst_crs):
    """Buffer features by a radius in metres. buffer_shp: 1 round, 2 flat, 3 square.

    The distance is measured in the UTM zone of the data, whatever its location.
    """
    data = gpd.read_file(shp_path)
    metric = data.to_crs(data.estimate_utm_crs())
    metric["geometry"] = metric.buffer(buffer_radius, cap_style=CAP_STYLES[buffer_shp])
    metric.to_crs(dst_crs).to_file(output_path)


# Raster: read and describe ------------------------------------------------

def raster(path, band):
    """One band as an array, with the metadata of the file."""
    with rasterio.open(path) as src:
        return src.read(band), src.meta


def get_extent(raster_path, dst_crs):
    """(xmin, ymin, xmax, ymax) of a raster in another coordinate system."""
    with rasterio.open(raster_path) as src:
        return transform_bounds(src.crs, dst_crs, *src.bounds, densify_pts=21)


def image_to_pandas(image):
    """Table with one row per pixel from a rows x columns x 3 image."""
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Expected an array of rows x columns x 3 bands")
    return pd.DataFrame({name: image[:, :, i].ravel() for i, name in
                         enumerate(["Red_Channel", "Green_Channel", "Blue_Channel"])})


# Raster: write a new file -------------------------------------------------

def reproject_raster(dst_crs, raster_path, output_path, resampling="nearest"):
    """Reproject every band. Use "nearest" for classes, "bilinear" for measurements."""
    with rasterio.open(raster_path) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds)
        profile = src.profile
        profile.update(driver="GTiff", crs=dst_crs, transform=transform, width=width, height=height)
        for key in ("blockxsize", "blockysize", "tiled"):
            profile.pop(key, None)
        with rasterio.open(output_path, "w", **profile) as dst:
            for i in range(1, src.count+1):
                reproject(rasterio.band(src, i), rasterio.band(dst, i), resampling=Resampling[resampling])


def extract_band(raster_path, output_path, band):
    """Copy one band to a new file."""
    with rasterio.open(raster_path) as src:
        profile = src.profile
        profile.update(driver="GTiff", count=1)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(src.read(band), 1)


def extract_bands(raster_path, output_path, bands):
    """Copy several bands to a new file in the order given, for example [4, 3, 2]."""
    with rasterio.open(raster_path) as src:
        profile = {k: src.profile[k] for k in ("crs", "transform", "width", "height", "dtype", "nodata")}
        with rasterio.open(output_path, "w", driver="GTiff", count=len(bands), compress="deflate", **profile) as dst:
            for number, band in enumerate(bands, 1):
                dst.write(src.read(band), number)
                dst.set_band_description(number, src.descriptions[band-1] or f"band {band}")


def fill_nodata_value(raster_path, output_path, nodata):
    """Give every missing pixel (no data, NaN or infinite) one value and record it as no data."""
    with rasterio.open(raster_path) as src:
        dtype = np.dtype(src.dtypes[0])
        if not np.issubdtype(dtype, np.floating) and not np.iinfo(dtype).min <= nodata <= np.iinfo(dtype).max:
            raise ValueError(f"{nodata} does not fit in {dtype}")
        data = src.read()
        missing = (src.read_masks() == 0) | ~np.isfinite(data)
        if not np.isnan(nodata) and (data[~missing] == nodata).any():
            raise ValueError(f"{nodata} is a real value in this image; choose another number")
        data[missing] = nodata
        profile = {k: src.profile[k] for k in ("crs", "transform", "width", "height", "count", "dtype")}
        with rasterio.open(output_path, "w", driver="GTiff", nodata=nodata, compress="deflate", **profile) as dst:
            dst.write(data)


def trim_nodata(raster_path, output_path):
    """Cut away rows and columns at the edges that hold no data in every band."""
    with rasterio.open(raster_path) as src:
        valid = ((src.read_masks() > 0) & np.isfinite(src.read())).any(axis=0)
        if not valid.any():
            raise ValueError("The image has no valid pixels")
        rows, columns = np.flatnonzero(valid.any(axis=1)), np.flatnonzero(valid.any(axis=0))
        window = Window(columns[0], rows[0], columns[-1]-columns[0]+1, rows[-1]-rows[0]+1)
        profile = {k: src.profile[k] for k in ("crs", "count", "dtype", "nodata")}
        with rasterio.open(output_path, "w", driver="GTiff", width=window.width, height=window.height,
                           transform=src.window_transform(window), compress="deflate", **profile) as dst:
            dst.write(src.read(window=window))


def _write_float(output_path, array, profile):
    profile = {k: profile[k] for k in ("crs", "transform", "width", "height")}
    with rasterio.open(output_path, "w", driver="GTiff", count=1, dtype="float32", nodata=np.nan,
                       compress="deflate", **profile) as dst:
        dst.write(array.astype("float32"), 1)


def normalize_band(raster_path, output_path, band=1):
    """Scale one band to 0-1 by its valid minimum and maximum. No data becomes NaN."""
    with rasterio.open(raster_path) as src:
        data = src.read(band, masked=True).astype("float64")
        low, high = data.min(), data.max()
        if data.count() == 0 or low == high:
            raise ValueError("The band has no valid range to normalize")
        _write_float(output_path, ((data-low)/(high-low)).filled(np.nan), src.profile)


def scale_image(raster_path, output_path, percentiles=(2, 98)):
    """Stretch every band to 8 bits (1-255) between two percentiles. No data becomes 0."""
    with rasterio.open(raster_path) as src:
        profile = src.profile
        profile.update(driver="GTiff", dtype="uint8", nodata=0)
        with rasterio.open(output_path, "w", **profile) as dst:
            for i in range(1, src.count+1):
                dst.write(stretch(src.read(i, masked=True), percentiles), i)


def stretch(band, percentiles=(2, 98)):
    """Masked array to uint8: valid values become 1-255, masked ones 0."""
    band = np.ma.masked_invalid(band)
    if band.count() == 0:
        return np.zeros(band.shape, "uint8")
    low, high = np.percentile(band.compressed(), percentiles)
    scaled = (band.astype("float64")-low)/max(high-low, 1e-12)
    return np.ma.filled(1+np.clip(scaled, 0, 1)*254, 0).round().astype("uint8")


def normalized_difference(raster_path, output_path, band_a, band_b, scale=1.0, offset=0.0):
    """(a - b) / (a + b), for example NDVI with a = near infrared and b = red.

    Reflectance is value * scale + offset. An offset changes the result: Sentinel-2 data
    since January 2022 normally needs scale=0.0001, offset=-0.1.
    """
    with rasterio.open(raster_path) as src:
        a, b = (src.read(i, masked=True).astype("float64")*scale+offset for i in (band_a, band_b))
        bad = np.ma.getmaskarray(a) | np.ma.getmaskarray(b) | (a.data < 0) | (b.data < 0) | (a.data+b.data <= 0)
        total = np.where(bad, 1, a.data+b.data)
        _write_float(output_path, np.where(bad, np.nan, (a.data-b.data)/total), src.profile)


def clip_raster(raster_path, vector_path, output_path):
    """Cut a raster to the features of a vector file. Pixels outside become no data."""
    with rasterio.open(raster_path) as src:
        features = gpd.read_file(vector_path).to_crs(src.crs)
        nodata = src.nodata if src.nodata is not None else 0
        data, transform = raster_mask(src, features.geometry, crop=True, nodata=nodata)
        profile = src.profile
        profile.update(driver="GTiff", height=data.shape[1], width=data.shape[2], transform=transform, nodata=nodata)
        for key in ("blockxsize", "blockysize", "tiled"):
            profile.pop(key, None)
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(data)


# Raster and vector together -----------------------------------------------

def extract_polygonvalue(raster_path, shp_path, output_shp, band=1):
    """Statistics of the valid pixels whose centre is inside each polygon.

    Adds count, min, max, mean, median, std and majority to the polygons and saves them.
    """
    polygons = gpd.read_file(shp_path)
    rows = []
    with rasterio.open(raster_path) as src:
        for geometry in polygons.to_crs(src.crs).geometry:
            try:
                window = geometry_window(src, [geometry])
            except rasterio.errors.WindowError:  # outside the raster
                rows.append({"count": 0})
                continue
            data = np.ma.masked_invalid(src.read(band, window=window, masked=True))
            outside = geometry_mask([geometry], data.shape, src.window_transform(window))
            values = data[~outside].compressed()
            if not values.size:
                rows.append({"count": 0})
                continue
            unique, times = np.unique(values, return_counts=True)
            rows.append({"count": values.size, "min": values.min(), "max": values.max(),
                         "mean": values.mean(dtype="float64"), "median": np.median(values),
                         "std": values.std(dtype="float64"), "majority": unique[times.argmax()]})
    columns = ["count", "min", "max", "mean", "median", "std", "majority"]
    statistics = pd.DataFrame(rows, columns=columns, index=polygons.index).astype(float)
    result = polygons.join(statistics)
    result.to_file(output_shp)
    return result


def sample_points(raster_path, points_path, output_path):
    """Add the raster value under each point, one column per band (band_1, band_2, ...)."""
    points = gpd.read_file(points_path)
    with rasterio.open(raster_path) as src:
        places = points.to_crs(src.crs).geometry
        values = np.ma.stack(list(src.sample(zip(places.x, places.y), masked=True)))
        inside = ((places.x >= src.bounds.left) & (places.x < src.bounds.right)
                  & (places.y > src.bounds.bottom) & (places.y <= src.bounds.top)).to_numpy()
    for i in range(values.shape[1]):
        column = values[:, i].astype("float64").filled(np.nan)
        points[f"band_{i+1}"] = np.where(inside, column, np.nan)
    points.to_file(output_path)
    return points


def mask_to_polygons(raster_path, output_path, band=1, background=0):
    """Polygons with a "value" column from a class raster, leaving out the background."""
    with rasterio.open(raster_path) as src:
        data = src.read(band)
        if data.dtype.name not in ("uint8", "int16", "uint16", "int32", "float32"):
            data = data.astype("int32")
        keep = (data != background) & (src.read_masks(band) > 0)
        found = [(shape(geometry), value) for geometry, value in shapes(data, keep, transform=src.transform)]
        crs = src.crs
    result = gpd.GeoDataFrame({"value": [v for _, v in found]}, geometry=[g for g, _ in found], crs=crs)
    result.to_file(output_path)
    return result


# Amazon S3 (needs boto3 and your own AWS configuration) -------------------

def s3_upload(bucket_name, local_path, drive_path, client=None):
    """Upload a file, or every visible file directly inside a folder."""
    if client is None:
        import boto3
        client = boto3.client("s3")
    names = [local_path] if os.path.isfile(local_path) else [
        os.path.join(local_path, f) for f in sorted(os.listdir(local_path)) if not f.startswith(".")]
    for name in names:
        if os.path.isfile(name):
            client.upload_file(Filename=name, Bucket=bucket_name,
                               Key="/".join([drive_path.strip("/"), os.path.basename(name)]).lstrip("/"))


def s3_download(bucket_name, prefix, local_path, client=None):
    """Download everything under a prefix into local_path. Returns the file paths."""
    if client is None:
        import boto3
        client = boto3.client("s3")
    root, saved = os.path.realpath(local_path), []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket_name, Prefix=prefix):
        for item in page.get("Contents", []):
            if item["Key"].endswith("/"):
                continue
            target = os.path.realpath(os.path.join(root, os.path.relpath(item["Key"], os.path.dirname(prefix) or ".")))
            if os.path.commonpath([root, target]) != root:
                raise ValueError(f"Unsafe object name: {item['Key']}")
            os.makedirs(os.path.dirname(target), exist_ok=True)
            client.download_file(bucket_name, item["Key"], target)
            saved.append(target)
    return saved
