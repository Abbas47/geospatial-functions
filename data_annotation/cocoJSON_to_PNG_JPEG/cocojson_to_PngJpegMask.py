"""COCO annotations to one PNG mask per image.

python data_annotation/cocoJSON_to_PNG_JPEG/cocojson_to_PngJpegMask.py annotations.json masks/ --classes tree water

Pixel values follow the order of --classes: tree = 1, water = 2. With --binary all are 255.
Masks are PNG only: JPEG changes pixel values, which corrupts classes.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools.coco import COCO


def coco_to_masks(json_path, output_folder, classes=None, binary=False):
    """Write <image name>_mask.png for every image. A later annotation covers an earlier one."""
    coco = COCO(str(json_path))
    names = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
    classes = list(classes or [names[i] for i in sorted(names)])
    unknown = set(classes)-set(names.values())
    if unknown:
        raise ValueError(f"Classes not in the file: {sorted(unknown)}")
    if len(classes) > 255:
        raise ValueError("At most 255 classes fit in an 8-bit mask")
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    written = []
    for image in coco.loadImgs(coco.getImgIds()):
        mask = np.zeros((image["height"], image["width"]), "uint8")
        for annotation in coco.loadAnns(coco.getAnnIds(imgIds=image["id"])):
            name = names[annotation["category_id"]]
            if name in classes:
                mask[coco.annToMask(annotation) > 0] = 255 if binary else classes.index(name)+1
        path = output_folder/f"{Path(image['file_name']).stem}_mask.png"
        Image.fromarray(mask).save(path)
        written.append(path)
    return written, {name: 255 if binary else i+1 for i, name in enumerate(classes)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json")
    p.add_argument("output_folder")
    p.add_argument("--classes", nargs="+", help="Class names in order; all classes by default")
    p.add_argument("--binary", action="store_true")
    a = p.parse_args(argv)
    written, values = coco_to_masks(a.json, a.output_folder, a.classes, a.binary)
    print(len(written), "masks written. Pixel values:", values)


if __name__ == "__main__":
    main()
