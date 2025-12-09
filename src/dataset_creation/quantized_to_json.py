import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Union

from dotenv import load_dotenv
from fibo_inference.vlm.common import DEFAULT_SAMPLING  # type: ignore[import]
from fibo_inference.vlm.gemini_api import json_promptify  # type: ignore[import]
from google import genai
from PIL import Image
from tqdm import tqdm

from dataset_creation.utils import DATA_FOLDER, get_images_in_folder


def process_image(
    img_path: Union[str, Path], output_path: Union[str, Path], engine: genai.Client
) -> None:
    """Process a single image and save its JSON description."""
    with Image.open(img_path) as img:
        json_data = json.loads(
            json_promptify(
                image=img,
                client=engine,
                top_p=DEFAULT_SAMPLING.top_p,
                temperature=DEFAULT_SAMPLING.temperature,
                max_tokens=DEFAULT_SAMPLING.max_tokens,
                model_id="gemini-2.5-flash",
            )
        )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save JSON data
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f)


def main(set_name: str = "pexels_images") -> None:
    """Main function to process all quantized images."""
    load_dotenv()

    engine = genai.Client()

    quantized_folder = os.path.join(DATA_FOLDER, f"quantized_{set_name}")

    # Get all image paths
    image_paths = get_images_in_folder(folder_path=quantized_folder)

    # Process images in threads
    with ThreadPoolExecutor() as executor:
        futures = [
            executor.submit(
                process_image,
                engine=engine,
                img_path=img_path,
                output_path=Path(
                    img_path.replace("quantized_", "json_prompts_", 1)
                ).with_suffix(".json"),
            )
            for img_path in image_paths
        ]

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
    args = parser.parse_args()

    main(set_name=args.set_name)
