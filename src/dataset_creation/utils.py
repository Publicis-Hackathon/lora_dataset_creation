import os
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

DATA_FOLDER = os.path.join("/fibo_hackathon", "data")


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    """
    Convert an RGB color tuple to a hexadecimal color code.

    Args:
        rgb (Tuple[int, int, int]): A tuple containing the red, green, and blue values of the color.

    Returns:
        str: The hexadecimal color code.
    """
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    """
    Convert a hexadecimal color code to an RGB tuple.

    Args:
        hex_color: A string representing the hexadecimal color code.

    Returns:
        A tuple of integers representing the RGB values.
    """
    hex_color = hex_color.lstrip("#")
    return (int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16))


def get_image_palette(img: Image.Image) -> List[str]:
    """Returns the image palette as a list of hexcodes."""
    colors = img.getpalette()

    if colors is not None:
        rgb_colors = [
            (colors[i], colors[i + 1], colors[i + 2]) for i in range(0, len(colors), 3)
        ]
    else:
        # Fallback if getpalette fails
        rgb_colors = list(set(img.getdata()))

    return [rgb_to_hex(rgb=rgb) for rgb in rgb_colors]


def get_image_palette_with_mask(
    img: Image.Image, binary_mask: np.typing.NDArray[np.bool_], threshold: float = 0.05
) -> List[str]:
    """Returns the image palette as a list of hexcodes, excluding transparent pixels.

    Args:
        img: The image.
        binary_mask: The binary mask as a boolean numpy array. Only pixels where the array is True
            will be kept.
        threshold: The discard threshold. Colors that are accounting for less than this value
            multiplied by the number of pixels in the mask will be discarded.

    Returns:
        List[str]: The colors as hexcodes.
    """
    alpha_im = Image.fromarray(binary_mask.astype(np.uint8), mode="1")
    img = img.copy()  # Copy to keep the original image unchanged
    img.putalpha(alpha_im)

    img_arr = np.array(img)

    # Filter out transparent pixels
    non_transparent_pixels = img_arr[img_arr[..., 3] != 0][..., :3]

    # Get unique colors
    color_count = Counter(tuple(color) for color in non_transparent_pixels)

    discard_threshold = non_transparent_pixels.shape[0] * threshold

    # Convert to hex
    return [
        rgb_to_hex(rgb=color)
        for color, freq in color_count.items()
        if freq >= discard_threshold
    ]


def recolor_palette_image(
    img: Image.Image, color_mapping: Dict[Tuple[int, int, int], Tuple[int, int, int]]
) -> Image.Image:
    """Returns the image recolored given a RGB to RGB mapping."""
    arr = np.array(img)

    # Vectorized recoloring
    for src, dst in color_mapping.items():
        mask = np.all(arr == src, axis=-1)
        arr[mask] = dst

    return Image.fromarray(arr)
