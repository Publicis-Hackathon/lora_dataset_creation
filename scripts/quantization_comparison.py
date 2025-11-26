import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
from PIL import Image

from dataset_creation.quantize_image import quantize_image, quantize_image_pil
from dataset_creation.utils import DATA_FOLDER


def plot_quantization_comparison(
    image: Image.Image, n_colors_list: List[int], save_path: str
) -> None:
    """
    Plot a comparison of different quantization methods for various numbers of colors.

    Args:
        image (Image.Image): Input image.
        n_colors_list (list[int]): List of numbers of colors to quantize to.
    """
    # Store quantized image with time taken as tuple
    methods_to_image: Dict[str, List[Tuple[Image.Image, float]]] = defaultdict(list)

    for n_colors in n_colors_list:
        t0 = time.time()
        methods_to_image["Kmeans"].append(
            (quantize_image(image=image, n_colors=n_colors), time.time() - t0)
        )

        for method in Image.Quantize:
            if method == Image.Quantize.LIBIMAGEQUANT:
                # requires another dependency
                continue

            t0 = time.time()
            methods_to_image[method.name].append(
                (
                    quantize_image_pil(image=image, n_colors=n_colors, method=method),
                    time.time() - t0,
                )
            )

    n_rows = len(n_colors_list) + 1
    n_cols = len(methods_to_image)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(40, 40))

    # Plot original image
    for ax in axes[0, :]:
        ax.imshow(image)
        ax.axis("off")
    axes[0, 0].set_title("Original")

    for j, (method_name, method_results) in enumerate(methods_to_image.items()):
        for i, (result_img, time_taken) in enumerate(method_results, start=1):
            axes[i, j].imshow(result_img)
            axes[i, j].axis("off")
            axes[i, j].set_title(
                f"{method_name}\n{n_colors_list[i - 1]} colors\n{time_taken:.2f} sec"
            )

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


if __name__ == "__main__":
    img_path = os.path.join(DATA_FOLDER, "pexels_images", "advertising_15.jpg")

    os.makedirs("visualizations", exist_ok=True)

    with Image.open(img_path) as img:
        plot_quantization_comparison(
            image=img,
            n_colors_list=[3, 5, 8, 10, 15],
            save_path=os.path.join(
                "visualizations", f"{Path(img_path).stem}_quantization_comparison.png"
            ),
        )
