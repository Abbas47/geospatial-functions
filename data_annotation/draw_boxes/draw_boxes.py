"""Draw the boxes of a COCO file on its images, to check the labels by eye.

python data_annotation/draw_boxes/draw_boxes.py annotations.json images/ checked/
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]


def draw_boxes(json_path, image_folder, output_folder):
    """Write <image name>_boxes.png for every image that has boxes. Returns the paths and missing images."""
    with open(json_path) as file:
        coco = json.load(file)
    names = {c["id"]: c["name"] for c in coco["categories"]}
    colours = {key: COLOURS[i % len(COLOURS)] for i, key in enumerate(sorted(names))}
    boxes = {}
    for item in coco["annotations"]:
        if item.get("bbox"):
            boxes.setdefault(item["image_id"], []).append(item)
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    written, missing = [], []
    for record in coco["images"]:
        if record["id"] not in boxes:
            continue
        source = Path(image_folder)/record["file_name"]
        if not source.exists():
            missing.append(record["file_name"])
            continue
        with Image.open(source) as image:
            image = image.convert("RGB")
        draw, line = ImageDraw.Draw(image), max(1, round(max(image.size)/400))
        for item in boxes[record["id"]]:
            x, y, width, height = item["bbox"]  # x and y are the top left corner
            colour = colours[item["category_id"]]
            draw.rectangle([x, y, x+width, y+height], outline=colour, width=line)
            name = names[item["category_id"]]
            place = draw.textbbox((x+line+1, max(0, y-12)), name)
            draw.rectangle([place[0]-1, place[1]-1, place[2]+1, place[3]+1], fill=colour)
            draw.text((x+line+1, max(0, y-12)), name, fill="black")
        path = output_folder/f"{source.stem}_boxes.png"
        image.save(path)
        written.append(path)
    return written, missing


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json")
    p.add_argument("image_folder")
    p.add_argument("output_folder")
    a = p.parse_args(argv)
    written, missing = draw_boxes(a.json, a.image_folder, a.output_folder)
    print(len(written), "images written")
    if missing:
        print(len(missing), "images not found, for example", missing[0])


if __name__ == "__main__":
    main()
