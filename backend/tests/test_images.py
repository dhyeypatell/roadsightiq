import io
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from backend.app.config import Settings
from backend.app.errors import ApiError
from backend.app.services.images import decode
from backend.tests.conftest import picture


def code_for(data: bytes, settings: Settings) -> str:
    with pytest.raises(ApiError) as error:
        decode(data, settings)
    return error.value.code


def png_header(width: int, height: int) -> bytes:
    """A few bytes that claim to be a very large image."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        checksum = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + checksum

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(b"\0"))


@pytest.mark.parametrize("kind", ["JPEG", "PNG", "MPO"])  # many phones save JPEG photos as MPO
def test_supported_formats_become_bgr(kind: str, settings: Settings) -> None:
    pixels = decode(picture(kind), settings)
    assert pixels.shape == (32, 64, 3)
    assert pixels.dtype == np.uint8
    assert np.abs(pixels[16, 32].astype(int) - [10, 30, 200]).max() <= 4


def test_orientation_tag_is_applied(settings: Settings) -> None:
    image = Image.new("RGB", (64, 32), "black")
    image.paste("white", (0, 0, 16, 32))  # left edge
    exif = Image.Exif()
    exif[0x0112] = 6  # display it rotated 90 degrees clockwise
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    pixels = decode(buffer.getvalue(), settings)
    assert pixels.shape == (64, 32, 3)
    assert pixels[4].mean() > 200  # the left edge is now the top
    assert pixels[-4].mean() < 50


@pytest.mark.parametrize("mode", ["L", "RGBA", "P", "1", "CMYK"])
def test_other_color_modes_are_converted(mode: str, settings: Settings) -> None:
    buffer = io.BytesIO()
    Image.new(mode, (40, 40)).save(buffer, "JPEG" if mode == "CMYK" else "PNG")
    assert decode(buffer.getvalue(), settings).shape == (40, 40, 3)


def test_unsupported_files(settings: Settings) -> None:
    assert code_for(picture("GIF"), settings) == "unsupported_image"
    assert code_for(b"\xff\xd8\xff", settings) == "unsupported_image"
    buffer = io.BytesIO()
    Image.new("I;16", (40, 40)).save(buffer, "PNG")
    assert code_for(buffer.getvalue(), settings) == "unsupported_image"


def test_truncated_image(settings: Settings) -> None:
    data = picture("JPEG", (640, 480))
    assert code_for(data[: len(data) // 2], settings) == "corrupt_image"


@pytest.mark.parametrize("size", [(50_000, 50_000), (12_000, 10_000), (1_001, 1_000), (2_001, 20)])
def test_size_is_checked_before_decoding(size: tuple[int, int], settings: Settings) -> None:
    assert code_for(png_header(*size), settings) == "too_many_pixels"


def test_limits_are_inclusive(settings: Settings) -> None:
    assert decode(picture("PNG", (1_000, 1_000)), settings).shape == (1_000, 1_000, 3)
    assert code_for(picture("PNG", (15, 400)), settings) == "too_small"
