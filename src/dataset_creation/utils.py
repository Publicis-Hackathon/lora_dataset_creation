import colorsys
import os
from collections import Counter
from typing import Dict, Generator, List, Literal, Tuple

import numpy as np
from PIL import Image

DATA_FOLDER = os.path.join("/fibo_hackathon", "data")


def get_images_in_folder(folder_path: str) -> List[str]:
    """
    Recursively scans a folder for image files.

    Args:
        folder_path (str): The path to the folder to scan.

    Returns:
        List[str]: A list of paths to image files.
    """

    def recursive_scan(path: str) -> Generator[str, None, None]:
        with os.scandir(path) as entries:
            for entry in entries:
                if entry.is_file() and entry.name.endswith(
                    (".png", ".jpg", ".jpeg", ".bmp", ".webp")
                ):
                    yield entry.path
                elif entry.is_dir():
                    yield from recursive_scan(entry.path)

    return list(recursive_scan(folder_path))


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


def hex_to_hsl(hex_colors: str) -> np.typing.NDArray[np.float32]:
    """Convert palette hex colors to HSL for plotting"""
    hsl_colors: List[Tuple[float, float, float]] = []
    for hex_color in hex_colors:
        # Convert hex to RGB
        rgb = np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)]) / 255.0
        # Convert RGB to LAB
        hsl = colorsys.rgb_to_hls(rgb[0], rgb[1], rgb[2])
        hsl_colors.append(hsl)

    return np.array(hsl_colors)


def get_image_palette(img: Image.Image) -> List[str]:
    """Returns the image palette as a list of hexcodes."""
    colors = img.getpalette()

    if colors is not None:
        rgb_colors = [
            (colors[i], colors[i + 1], colors[i + 2]) for i in range(0, len(colors), 3)
        ]
    else:
        # Fallback if getpalette fails
        rgb_colors: List[Tuple[int, int, int]] = list(img.getdata())  # type: ignore[arg-type]

    # Count occurrences of each color
    color_count = Counter(rgb_colors)

    # Sort colors by frequency
    sorted_colors = sorted(color_count.items(), key=lambda x: x[1], reverse=True)
    return [rgb_to_hex(color) for color, _ in sorted_colors]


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
    alpha_im = Image.fromarray((binary_mask * 255).astype(np.uint8), mode="L")
    img = img.copy()  # Copy to keep the original image unchanged
    img.putalpha(alpha_im)

    img_arr = np.array(img)

    # Filter out transparent pixels
    non_transparent_pixels = img_arr[img_arr[..., 3] != 0][..., :3]

    # Get unique colors
    color_count = Counter(tuple(color) for color in non_transparent_pixels)

    discard_threshold = non_transparent_pixels.shape[0] * threshold

    # Convert to hex and sort by frequence (most frequent first)
    return [
        rgb_to_hex(rgb=color)
        for color, freq in sorted(color_count.items(), reverse=True, key=lambda x: x[1])
        if freq >= discard_threshold
    ]


def recolor(
    img: Image.Image, color_mapping: Dict[Tuple[int, int, int], Tuple[int, int, int]]
) -> Image.Image:
    """Recolors an image using a given mapping.

    Args:
        img: Input PIL Image (RGB).
        color_mapping: Mapping from old colors (RGB tuples) to new.

    Returns:
        The recolored PIL image.
    """
    img_arr = np.array(img, dtype=np.uint8)

    recolored_arr = img_arr.copy()
    for old_color, new_color in color_mapping.items():
        old_np = np.array(old_color, dtype=np.uint8)
        new_np = np.array(new_color, dtype=np.uint8)
        mask = np.all(img_arr == old_np, axis=2)
        recolored_arr[mask] = new_np

    return Image.fromarray(recolored_arr)


def recolor_by_nearest(
    img: Image.Image,
    old_palette: List[Tuple[int, int, int]],
    new_palette: List[Tuple[int, int, int]],
    metric: Literal["L1", "L2"] = "L2",
) -> Tuple[Image.Image, List[Tuple[int, int, int]]]:
    """Recolors an image using a nearest-color mapping between `old_palette` and `new_palette`.

    The resulting image might only use a subset of the `new_palette`.

    Args:
        img: Input PIL Image (RGB).
        old_palette: List of RGB tuples of the old palette.
        new_palette: List of RGB tuples of the new palette.
        metric: Whether to use L1 or L2 metric.

    Returns:
        A tuple with the recolored PIL image as first element and the used subset of `new_palette`.
    """
    img_arr = np.array(img)
    old_palette_arr = np.array(old_palette, dtype=float)
    new_palette_arr = np.array(new_palette, dtype=float)

    # Step 1: Compute nearest new_palette color for each old_palette color
    if metric == "L2":
        dists = np.sqrt(
            ((old_palette_arr[:, None, :] - new_palette_arr[None, :, :]) ** 2).sum(
                axis=2
            )
        )
    else:
        dists = np.abs(old_palette_arr[:, None, :] - new_palette_arr[None, :, :]).sum(
            axis=2
        )

    nearest_idx = np.argmin(dists, axis=1)  # which new color each old color maps to
    mapped_colors = new_palette_arr[nearest_idx]

    # Step 2: Recolor image by mapping each pixel
    recolored_arr = img_arr.copy()
    for old_color, new_color in zip(
        old_palette_arr.astype(np.uint8), mapped_colors.astype(np.uint8)
    ):
        mask = np.all(img_arr == old_color, axis=2)
        recolored_arr[mask] = new_color

    # Get unique RGB tuples in the recolored image
    unique_colors = np.unique(recolored_arr.reshape(-1, 3), axis=0)
    used_palette_subset = [(int(r), int(g), int(b)) for r, g, b in unique_colors]

    return Image.fromarray(recolored_arr.astype(np.uint8), "RGB"), used_palette_subset


def recolor_to_palette(
    img: Image.Image, palette: List[Tuple[int, int, int]]
) -> Image.Image:
    """
    Remap every pixel in an RGB(A) PIL image to the nearest color in `palette`.

    Args:
        img: The PIL Image (RGB or RGBA or others)
        palette: List of target colors (R,G,B) with 0-255 ints

    Returns:
        Recolored PIL Image in mode "RGB" or "RGBA" (if alpha preserved)
    """
    rgb_img = img.convert("RGB")
    pixels_rgb = np.asarray(rgb_img, dtype=np.uint8)

    # Palette array (N, 3)
    palette_arr = np.array(palette, dtype=np.uint8)
    if palette_arr.ndim != 2 or palette_arr.shape[1] != 3:
        raise ValueError("palette must be an iterable of (R,G,B) tuples")

    # Upcast to signed integer to avoid uint8 wrapping on subtraction:
    pixels_i = pixels_rgb.astype(np.int16)  # (H, W, 3)
    palette_i = palette_arr.astype(np.int16)  # (N, 3)

    # Compute squared distances using broadcasting:
    # pixels_i -> (H, W, 1, 3)
    # palette_i -> (1, 1, N, 3)
    diff = pixels_i[:, :, None, :] - palette_i[None, None, :, :]
    # sum of squares (use int32 to be safe)
    dist2 = np.sum(diff.astype(np.int32) ** 2, axis=-1)  # (H, W, N)

    # Index of closest palette color (H, W)
    nearest = np.argmin(dist2, axis=-1)

    # Map pixels to palette -> (H, W, 3)
    recolored_rgb = palette_arr[nearest]

    return Image.fromarray(recolored_rgb.astype(np.uint8), "RGB")
