"""Pack each shapefile of a folder, with all its parts, into its own zip file.

python vector_tools/zip_shapefiles.py results/ zipped/
"""
import argparse
import zipfile
from pathlib import Path

NEEDED = (".shx", ".dbf")
PARTS = {".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".sbn", ".sbx", ".qix", ".shp.xml"}


def zip_shapefiles(folder, output_folder):
    """One <name>.zip per shapefile. Returns the paths. The originals stay where they are."""
    folder, output_folder = Path(folder), Path(output_folder)
    files = [f for f in sorted(folder.iterdir()) if f.is_file()]
    jobs = []
    for shp in (f for f in files if f.suffix.lower() == ".shp"):
        parts = [f for f in files if f.name[:len(shp.stem)] == shp.stem and f.name[len(shp.stem):].lower() in PARTS]
        missing = set(NEEDED)-{f.suffix.lower() for f in parts}
        if missing:
            raise ValueError(f"{shp.name} is incomplete: {', '.join(sorted(missing))} missing")
        jobs.append((shp.stem, parts))
    output_folder.mkdir(parents=True, exist_ok=True)
    written = []
    for name, parts in jobs:
        path = output_folder/f"{name}.zip"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
            for part in parts:
                archive.write(part, part.name)
        written.append(path)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("output_folder")
    a = p.parse_args(argv)
    print(len(zip_shapefiles(a.folder, a.output_folder)), "zip files written")


if __name__ == "__main__":
    main()
