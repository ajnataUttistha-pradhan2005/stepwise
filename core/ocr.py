"""Image validation and preprocessing used by the upload and vision flows."""

from __future__ import annotations

import io
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP"}


def validate_and_preprocess_image(image_bytes: bytes) -> tuple[Image.Image | None, str | None]:
    """Validate an uploaded image and return an orientation-correct RGB copy."""
    if not image_bytes:
        return None, "The uploaded image is empty."
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return None, "The image is larger than the 8 MB upload limit."

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(image_bytes)) as source:
                if source.format not in SUPPORTED_FORMATS:
                    return None, "Use a PNG, JPG, JPEG, or WEBP image."
                source.verify()

            with Image.open(io.BytesIO(image_bytes)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.load()
                return image, None
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        return None, "The image could not be read. Try another PNG, JPG, JPEG, or WEBP file."
