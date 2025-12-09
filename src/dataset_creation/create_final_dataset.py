import json
import logging
import os
import shutil
from pathlib import Path
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

from dataset_creation.utils import DATA_FOLDER, get_images_in_folder


def create_final_dataset(final_dir_path: str = os.path.join(DATA_FOLDER, "dataset_v1")):
    """Create the final dataset that the FIBO fine-tuning will take as input."""
    # Get all quantized images
    set_names = ("pexels_images", "coco-colors", "publicis_photography")
    images: List[str] = []
    for name in set_names:
        images.extend(
            get_images_in_folder(
                folder_path=os.path.join(DATA_FOLDER, f"quantized_{name}")
            )
        )

    os.makedirs(final_dir_path, exist_ok=True)

    rows: List[Dict[str, str]] = []

    for img_path in tqdm(images):
        # Get prompt and palette
        json_path = Path(
            img_path.replace("quantized_", "json_prompts_", 1)
        ).with_suffix(".json")
        palette_path = Path(img_path.replace("quantized_", "palettes_", 1)).with_suffix(
            ".json"
        )
        objects_palette_path = Path(
            img_path.replace("quantized_", "objects_palettes_", 1)
        ).with_suffix(".json")

        if not json_path.exists():
            logging.warning("Image %s has no corresponding json prompt", img_path)
            continue

        if not palette_path.exists():
            logging.warning("Image %s has no corresponding palette json", img_path)
            continue

        if not objects_palette_path.exists():
            logging.warning(
                "Image %s has no corresponding object palette json", img_path
            )
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            json_prompt = json.load(f)

        with open(palette_path, "r", encoding="utf-8") as f:
            palette = json.load(f)

        with open(objects_palette_path, "r", encoding="utf-8") as f:
            objects_palette = json.load(f)

        # Integrate the palettes into the prompt
        json_prompt["aesthetics"]["color_palette"] = palette

        for obj in json_prompt.get("objects", []):
            descr = obj.get("description")
            palette = objects_palette.get(descr, [])
            obj["object_color_palette"] = palette

        # Copy the image into the final dir
        shutil.copy(img_path, os.path.join(final_dir_path, Path(img_path).name))

        # Add the row to the csv
        rows.append(
            {"file_name": Path(img_path).name, "caption": json.dumps(json_prompt)}
        )

    # Save CSV
    df = pd.DataFrame(rows, columns=["file_name", "caption"])
    df.to_csv(os.path.join(final_dir_path, "metadata.csv"), index=False)


if __name__ == "__main__":
    create_final_dataset()
