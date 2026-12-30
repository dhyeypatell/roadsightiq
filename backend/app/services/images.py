"""Turn untrusted upload bytes into pixels, or explain why that is not possible."""

import io
import struct
import warnings
import zlib
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.app.config import Settings
from backend.app.errors import ApiError

# Ultralytics replaces Image.open when it loads, and its version looks for an extra package when a
# file is not an image. Keep Pillow's own function; ml.inference loads Ultralytics only later.
open_image = Image.open

# What Pillow raises for damaged or hostile files.
DECODE_ERRORS = (OSError, SyntaxError, ValueError, EOFError, struct.error, zlib.error)
TOO_MANY_PIXELS = (Image.DecompressionBombError, Image.DecompressionBombWarning)


def decode(data: bytes, settings: Settings) -> np.ndarray[Any, Any]:
    """Return upright BGR pixels, the channel order the detector expects.

    The content decides the format; the file name and declared type are ignored. The size is read
    from the header and checked before any pixel is decoded, because a tiny file can describe an
    enormous image. Metadata such as GPS position is not kept.
    """
    if not data:
        raise ApiError(400, "empty_file", "The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        limit = settings.max_upload_bytes / 1e6
        raise ApiError(413, "too_large", f"The image must be at most {limit:g} MB.")
    too_big = ApiError(
        413,
        "too_many_pixels",
        f"The image must be at most {settings.max_pixels / 1e6:g} megapixels and "
        f"{settings.max_side} pixels on its longest side.",
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            image = open_image(io.BytesIO(data), formats=("JPEG", "PNG"))
    except TOO_MANY_PIXELS:
        raise too_big from None
    except DECODE_ERRORS:
        raise ApiError(415, "unsupported_image", "Upload a valid JPEG or PNG image.") from None

    with image:
        width, height = image.size
        if width * height > settings.max_pixels or max(width, height) > settings.max_side:
            raise too_big
        if min(width, height) < settings.min_side:
            raise ApiError(
                422, "too_small", f"Each side must be at least {settings.min_side} pixels."
            )
        if image.mode.startswith(("I", "F")):
            # Converting these to 8 bits clips almost every pixel to white.
            raise ApiError(415, "unsupported_image", "16-bit grayscale images are not supported.")
        try:
            upright = ImageOps.exif_transpose(image).convert("RGB")
        except DECODE_ERRORS:
            raise ApiError(422, "corrupt_image", "The image is damaged or incomplete.") from None
    return np.ascontiguousarray(np.asarray(upright)[:, :, ::-1])
