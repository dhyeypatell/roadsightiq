"""Cut a short demo clip from a dashcam recording and blur number plates and faces.

The picture is shrunk so that plates cannot be read. The plate area of every detected vehicle and
the head of every detected person are blurred as well. The detector misses objects, so look through
the result before publishing it.

Usage: uv run python -m scripts.make_demo_clip <recording.mp4> <output.mp4> --start 8.5 --end 18.2
"""

import argparse
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np

from ml.checkpoints import load_spec
from ml.inference import detect_pixels, load_model, resolve_device

WIDTH, HEIGHT, FPS = 640, 360, 30
VEHICLES = {"car", "truck", "bus"}
Pixels = np.ndarray[Any, Any]


def blur(picture: Pixels, x0: float, y0: float, x1: float, y1: float) -> None:
    """Blur one part of the picture in place. Coordinates are fractions of the picture."""
    left, right = int(max(x0, 0) * WIDTH), int(min(x1, 1) * WIDTH) + 1
    top, bottom = int(max(y0, 0) * HEIGHT), int(min(y1, 1) * HEIGHT) + 1
    part = picture[top:bottom, left:right]
    if part.size:
        picture[top:bottom, left:right] = cv2.GaussianBlur(part, (0, 0), 4)


def make_clip(source: Path, output: Path, start: float, end: float, device: str) -> int:
    """Write the clip without sound or metadata and return its number of frames."""
    spec = load_spec()
    model = load_model(spec)
    device, _ = resolve_device(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    with av.open(str(source)) as reader, av.open(str(output), "w", format="mp4") as writer:
        stream: Any = writer.add_stream("libx264", rate=FPS, options={"crf": "18"})
        stream.codec_context.width, stream.codec_context.height = WIDTH, HEIGHT
        stream.codec_context.pix_fmt = "yuv420p"
        for frame in reader.decode(video=0):
            if frame.time is None or frame.time < start:
                continue
            if frame.time >= end:
                break
            large = frame.to_ndarray(format="bgr24")
            small = cv2.resize(large, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
            for found in detect_pixels(model, large, spec, device)[0]:
                x0, y0, x1, y1 = found.box
                height = y1 - y0
                # A huge box is a wrong detection, such as the car's own hood.
                if found.confidence < 0.1 or x1 - x0 > 0.5:
                    continue
                if found.label in VEHICLES:
                    blur(small, x0, y0 + 0.4 * height, x1, y0 + 0.85 * height)
                elif found.label == "person":
                    blur(small, x0, y0 - 0.05 * height, x1, y0 + 0.3 * height)
            picture = av.VideoFrame.from_ndarray(small, format="bgr24")
            picture.pts, picture.time_base = frames, Fraction(1, FPS)
            writer.mux(stream.encode(picture))
            frames += 1
        writer.mux(stream.encode(None))
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float, default=30)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("the output would overwrite the recording")
    frames = make_clip(args.source, args.output, args.start, args.end, args.device)
    print(f"Wrote {frames} frames. Look through them before publishing the clip.")


if __name__ == "__main__":
    main()
