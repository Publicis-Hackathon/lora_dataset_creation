import os
from typing import Tuple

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
