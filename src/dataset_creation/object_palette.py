import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

from PIL import Image
from tqdm import tqdm

from dataset_creation.segment import SAM3Segmenter
from dataset_creation.utils import (
    DATA_FOLDER,
    get_image_palette_with_mask,
    get_images_in_folder,
)


def extract_objects_palette(set_name: str) -> None:
    """Extract each object segmentation and extract their palette."""
    segmenter = SAM3Segmenter()

    images = get_images_in_folder(os.path.join(DATA_FOLDER, f"quantized_{set_name}"))

    for img_path in tqdm(images):
        json_path = Path(
            img_path.replace("quantized_", "json_prompts_", 1)
        ).with_suffix(".json")

        with open(json_path, "r", encoding="utf-8") as f:
            prompt = json.load(f)

        obj_descrs: List[str] = []
        for obj in prompt.get("objects", []):
            descr = obj.get("description")
            if descr:
                obj_descrs.append(descr)

        descr_to_palette: Dict[str, List[str]] = {}

        if obj_descrs:
            with Image.open(img_path) as img:
                img = img.convert("RGB")

                # Process all images objects in a single batch
                all_masks = segmenter.segment(
                    images=[img.copy() for _ in range(len(obj_descrs))],
                    prompts=obj_descrs,
                )

                for i, mask in enumerate(all_masks):
                    descr_to_palette[obj_descrs[i]] = get_image_palette_with_mask(
                        img=img, binary_mask=mask
                    )

        output_path = str(json_path).replace("json_prompts_", "objects_palettes_", 1)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(descr_to_palette, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-sn",
        "--set_name",
        default="pexels_images",
        type=str,
    )
    args = parser.parse_args()

    extract_objects_palette(set_name=args.set_name)
