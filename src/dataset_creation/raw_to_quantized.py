import argparse
import json
import multiprocessing
import os
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from random import randint
from typing import List

import albumentations as A  # type: ignore[import]
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

from dataset_creation.quantize_image import quantize_image
from dataset_creation.utils import DATA_FOLDER, get_image_palette, get_images_in_folder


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
    hex_colors = get_image_palette(img=q_img)

    os.makedirs(Path(q_img_path).parent, exist_ok=True)
    os.makedirs(Path(palette_path).parent, exist_ok=True)

    q_img.save(q_img_path)
    with open(palette_path, "w", encoding="utf-8") as f:
        json.dump(hex_colors, f)


def main(set_name: str, min_colors: int = 3, max_colors: int = 15) -> None:
    """Main function to process all images in the set."""
    images_paths = get_images_in_folder(folder_path=os.path.join(DATA_FOLDER, set_name))

    num_cpus = multiprocessing.cpu_count()

    with ProcessPoolExecutor(max_workers=num_cpus) as executor:
        futures: List[Future[None]] = []
        for img_path in images_paths:
            # Save as a png to preserve palette
            q_img_path = Path(
                img_path.replace(set_name, f"quantized_{set_name}", 1)
            ).with_suffix(".png")

            palette_path = Path(
                img_path.replace(set_name, f"palettes_{set_name}", 1)
            ).with_suffix(".json")

            futures.append(
                executor.submit(
                    transform_image,
                    path=img_path,
                    q_img_path=str(q_img_path),
                    palette_path=str(palette_path),
                    min_colors=min_colors,
                    max_colors=max_colors,
                )
            )

        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Processing images"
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
