import argparse
import glob
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from random import randint

import albumentations as A
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from dataset_creation.quantize_image import quantize_image
from dataset_creation.utils import DATA_FOLDER, rgb_to_hex


def transform_image(
    path: str,
    q_img_path: str,
    palette_path: str,
    min_colors: int = 3,
    max_colors: int = 15,
) -> None:
    """Quantizes an image, and saves the result and the resulting palette."""
    # Resize img so that min size is 1024
    resize_augm = A.SmallestMaxSize(max_size=1024, interpolation=cv2.INTER_CUBIC)

    with Image.open(path) as img:
        img = Image.fromarray(
            resize_augm(image=np.asarray(img), force_apply=True)["image"]
        )

    q_img = quantize_image(image=img, n_colors=randint(min_colors, max_colors))

    colors = q_img.getpalette()

    if colors is not None:
        rgb_colors = [
            (colors[i], colors[i + 1], colors[i + 2]) for i in range(0, len(colors), 3)
        ]
    else:
        # Fallback if getpalette fails
        rgb_colors = list(set(q_img.getdata()))

    hex_colors = [rgb_to_hex(rgb=rgb) for rgb in rgb_colors]

    q_img.save(q_img_path)
    with open(palette_path, "w", encoding="utf-8") as f:
        json.dump(hex_colors, f)


def main(set_name: str, min_colors: int = 3, max_colors: int = 15) -> None:
    """Main function to process all images in the set."""
    images_paths = glob.glob(os.path.join(DATA_FOLDER, set_name, "*"))

    os.makedirs(os.path.join(DATA_FOLDER, f"quantized_{set_name}"), exist_ok=True)
    os.makedirs(os.path.join(DATA_FOLDER, f"palettes_{set_name}"), exist_ok=True)

    num_cpus = multiprocessing.cpu_count()

    with ProcessPoolExecutor(max_workers=num_cpus) as executor:
        futures = [
            executor.submit(
                transform_image,
                path=img_path,
                q_img_path=img_path.replace(set_name, f"quantized_{set_name}", 1),
                palette_path=img_path.replace(
                    set_name, f"palettes_{set_name}", 1
                ).replace(Path(img_path).suffix, ".json"),
                min_colors=min_colors,
                max_colors=max_colors,
            )
            for img_path in images_paths
        ]

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Processing fonts"
        ):
            future.result()  # Trigger exceptions if any occurred


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-sn",
        "--set_name",
        default="pexels_images",
        type=str,
    )
    parser.add_argument(
        "-min",
        "--min_colors",
        default=3,
        type=int,
    )
    parser.add_argument(
        "-max",
        "--max_colors",
        default=15,
        type=int,
    )
    args = parser.parse_args()

    main(set_name=args.set_name, min_colors=args.min_colors, max_colors=args.max_colors)
