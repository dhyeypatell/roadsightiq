"""Make a short test video by sliding over a still image. It is synthetic, not driving footage.

Usage: uv run python -m scripts.make_clip <output.mp4> [--image photo.jpg]
"""

import argparse
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
from PIL import Image

from scripts.make_fixture import FIXTURE

FPS = 10
FRAMES = 30


def write_clip(image: Path, output: Path) -> tuple[int, int]:
    """Write the clip and return its width and height."""
    with Image.open(image) as opened:
        picture = opened.convert("RGB")
    width, height = (side * 9 // 10 // 2 * 2 for side in picture.size)
    output.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(output), "w", format="mp4") as container:
        stream: Any = container.add_stream("libx264", rate=FPS)
        stream.codec_context.width, stream.codec_context.height = width, height
        stream.codec_context.pix_fmt = "yuv420p"
        for index in range(FRAMES):
            left = (picture.width - width) * index // (FRAMES - 1)
            part = picture.crop((left, 0, left + width, height))
            frame = av.VideoFrame.from_image(part)
            frame.pts, frame.time_base = index, Fraction(1, FPS)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    return width, height


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--image", type=Path, default=FIXTURE)
    args = parser.parse_args()
    width, height = write_clip(args.image, args.output)
    print(f"Wrote {args.output.name}: {FRAMES / FPS:g} s, {width} x {height}, synthetic")


if __name__ == "__main__":
    main()
