from typing import Union

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from sklearn.cluster import KMeans


def quantize_image(
    image: Union[Image.Image, NDArray[np.uint8]], n_colors: int = 8
) -> Image.Image:
    """
    Quantize the colors in an image using KMeans clustering.

    Args:
        image (Union[Image.Image, np.ndarray]): Input image.
        n_colors (int): Number of colors to quantize to.

    Returns:
        Image.Image: Quantized image.
    """
    # Convert PIL Image to numpy array if needed
    if not isinstance(image, np.ndarray):
        image = np.array(image)
    h, w, c = image.shape
    flat_img = image.reshape(-1, c)

    kmeans = KMeans(n_clusters=n_colors, random_state=0, n_init="auto")
    labels = kmeans.fit_predict(flat_img)  # type: ignore[arg-type]
    quantized_flat = kmeans.cluster_centers_[labels].astype(np.uint8)  # type: ignore[arg-type]
    quantized_img = quantized_flat.reshape(h, w, c)
    return Image.fromarray(quantized_img)


def quantize_image_pil(
    image: Image.Image,
    n_colors: int = 8,
    method: Image.Quantize = Image.Quantize.MEDIANCUT,
) -> Image.Image:
    """
    Quantize the colors in an image using PIL quantize method.

    Args:
        image (Image.Image): Input image.
        n_colors (int): Number of colors to quantize to.

    Returns:
        Image.Image: Quantized image.
    """
    return image.quantize(colors=n_colors, method=method)
