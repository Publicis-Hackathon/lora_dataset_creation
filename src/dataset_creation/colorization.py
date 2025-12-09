import colorsys
from typing import Literal, Optional, Tuple

import numpy as np
from PIL import Image
from skimage import color


def sample_color_hsl(
    distribution: Literal["uniform", "normal", "lognormal", "triangular"] = "uniform",
    param1: Tuple[float, float] = (0, 360),  # hue degrees
    param2: Tuple[float, float] = (0, 1),  # saturation
    param3: Tuple[float, float] = (0, 1),  # lightness
    reject_out_of_gamut: bool = True,
    max_iter: int = 50,
) -> np.ndarray:
    """Randomly sample an HSL color and return RGB in [0,1].

    H: 0–360° hue
    S: 0–1 saturation
    L: 0–1 lightness
    """
    # pick distribution
    if distribution == "uniform":
        dist = np.random.uniform
    elif distribution == "normal":
        dist = np.random.normal
    elif distribution == "lognormal":
        dist = np.random.lognormal
    elif distribution == "triangular":
        dist = np.random.triangular
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    for _ in range(max_iter):
        H = dist(*param1)
        S = dist(*param2)
        L = dist(*param3)

        # normalize hue to 0–1 for colorsys
        H_norm = (H % 360) / 360

        # clamp S and L somewhat (in case distribution overshoots)
        S_clamped = np.clip(S, 0, 1)
        L_clamped = np.clip(L, 0, 1)

        r, g, b = colorsys.hls_to_rgb(H_norm, L_clamped, S_clamped)

        rgb = np.array([r, g, b])

        if reject_out_of_gamut:
            if (rgb < 0).any() or (rgb > 1).any():
                continue  # theoretically should never happen

        return rgb

    # fallback
    return np.clip(rgb, 0, 1)


def sample_color_lab(
    distribution: Literal["uniform", "normal", "lognormal", "triangular"] = "uniform",
    param1: Tuple[float, float] = (0, 100),
    param2: Tuple[float, float] = (-127, 127),
    param3: Tuple[float, float] = (-127, 127),
    reject_out_of_gamut: bool = True,
    max_iter: int = 50,
) -> np.ndarray:
    """Randomly sample a perceptually valid LAB color.

    L from 0 to 100 -> lightness
    a from -127 to 127 -> green to red
    b from -127 to 127 -> blue to yellow

    L_params=(25, 75) # for low contrast
    a_params=(-30, 30), b_params=(-30, 30), # for low saturation
    a_params=(-80, 80), b_params=(-80, 80), # for vibrant colors
    a_params=(20, 80), b_params=(0, 60) # for warm colors
    """

    if distribution == "uniform":
        dist = np.random.uniform
    elif distribution == "normal":
        dist = np.random.normal
    elif distribution == "lognormal":
        dist = np.random.lognormal
    elif distribution == "triangular":
        dist = np.random.triangular
    else:
        raise ValueError(f"Unknown distribution: {distribution}")

    for _ in range(max_iter):
        L = dist(*param1)
        a = dist(*param2)
        b = dist(*param3)
        lab = np.array([[[L, a, b]]])

        rgb = color.lab2rgb(lab)

        if reject_out_of_gamut:
            if (rgb < 0).any() or (rgb > 1).any():
                continue  # reject invalid colors

        return rgb[0, 0]  # return 1x3 RGB

    # fallback
    return np.clip(rgb[0, 0], 0, 1)


def recolorize(
    img: Image.Image,
    distribution: Literal["uniform", "normal", "lognormal", "triangular"] = "uniform",
    param1: Optional[Tuple[float, float]] = None,
    param2: Optional[Tuple[float, float]] = None,
    param3: Optional[Tuple[float, float]] = None,
    color_map_name: Literal["hsl", "lab"] = "hsl",
) -> Image.Image:
    """Replace all colors with new random colors."""

    # Convert PIL Image to numpy array
    img_array = np.array(img) / 255.0
    h, w = img_array.shape[:2]

    # Handle grayscale images
    if len(img_array.shape) == 2:
        h, w = img_array.shape
        # Convert grayscale to RGB by repeating the single channel
        img_array = np.repeat(img_array[:, :, np.newaxis], 3, axis=2)

    # Flatten for easier processing
    reshaped = img_array.reshape(-1, 3)

    # Identify unique colors
    unique_colors, inverse_idx = np.unique(reshaped, axis=0, return_inverse=True)

    # Randomly generate a new color for each palette entry
    if color_map_name == "hsl":
        func = sample_color_hsl
        if param1 is None:
            param1 = (0, 360)
        if param2 is None:
            param2 = (0, 1)
        if param3 is None:
            param3 = (0, 1)

    elif color_map_name == "lab":
        func = sample_color_lab
        if param1 is None:
            param1 = (0, 100)
        if param2 is None:
            param2 = (-127, 127)
        if param3 is None:
            param3 = (-127, 127)
    else:
        raise ValueError(f"Unknown color_map_name: {color_map_name}")

    new_colors = []
    for _ in range(len(unique_colors)):
        color = func(
            distribution=distribution,
            param1=param1,
            param2=param2,
            param3=param3,
        )
        new_colors.append(color)

    new_colors = np.array(new_colors)

    # Map back
    remapped_flat = new_colors[inverse_idx]
    remapped = remapped_flat.reshape(h, w, -1)

    # Convert to PIL Image and return
    return Image.fromarray((remapped * 255).astype(np.uint8))
