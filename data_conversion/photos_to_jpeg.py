"""Phone photos (HEIC) to JPEG, and their GPS positions to a point file.

python data_conversion/photos_to_jpeg.py photos/ jpeg/ --points photos.gpkg

Needs: python -m pip install pillow-heif
Date, position and other details stay in the JPEG. Remove them before you share private photos.
"""
import argparse
from pathlib import Path

import geopandas as gpd
from PIL import ExifTags, Image, ImageOps

ENDINGS = {".heic", ".heif", ".jpg", ".jpeg"}


def position(exif):
    """(longitude, latitude) from the photo details, or None."""
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    tag = ExifTags.GPS
    if not {tag.GPSLatitude, tag.GPSLatitudeRef, tag.GPSLongitude, tag.GPSLongitudeRef} <= set(gps):
        return None

    def degrees(value, side):
        d, m, s = (float(v) for v in value)
        return (d+m/60+s/3600)*(-1 if side in ("S", "W") else 1)
    return (degrees(gps[tag.GPSLongitude], gps[tag.GPSLongitudeRef]),
            degrees(gps[tag.GPSLatitude], gps[tag.GPSLatitudeRef]))


def photos_to_jpeg(folder, output_folder, quality=92):
    """Convert every photo. Returns a table with one point per photo that has a position."""
    folder, output_folder = Path(folder), Path(output_folder)
    if folder.resolve() == output_folder.resolve():
        raise ValueError("The two folders must be different")
    photos = sorted(p for p in folder.iterdir() if p.suffix.lower() in ENDINGS)
    if any(p.suffix.lower() in (".heic", ".heif") for p in photos):
        import pillow_heif
        pillow_heif.register_heif_opener()
    output_folder.mkdir(parents=True, exist_ok=True)
    rows, taken = [], set()
    for path in photos:
        name = path.stem+".jpg" if path.stem not in taken else f"{path.stem}_{path.suffix[1:].lower()}.jpg"
        taken.add(path.stem)
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image)  # turn the picture upright
            exif = image.getexif()
            image.convert("RGB").save(output_folder/name, quality=quality, exif=exif)
        place = position(exif)
        rows.append({"photo": name, "taken": str(exif.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal, "")),
                     "longitude": place and place[0], "latitude": place and place[1]})
    table = gpd.GeoDataFrame(rows, columns=["photo", "taken", "longitude", "latitude"])
    points = table.dropna(subset=["longitude"])
    return len(rows), gpd.GeoDataFrame(points, crs="EPSG:4326",
                                       geometry=gpd.points_from_xy(points["longitude"], points["latitude"]))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("output_folder")
    p.add_argument("--quality", type=int, default=92)
    p.add_argument("--points", help="Write the photo positions, for example photos.gpkg")
    a = p.parse_args(argv)
    count, points = photos_to_jpeg(a.folder, a.output_folder, a.quality)
    print(count, "photos converted,", len(points), "with a position")
    if a.points and len(points):
        points.to_file(a.points)


if __name__ == "__main__":
    main()
