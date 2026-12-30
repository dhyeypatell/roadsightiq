"""Draw the committed synthetic test image. It is a drawing, not a road photograph."""

from pathlib import Path

from PIL import Image, ImageDraw

FIXTURE = Path(__file__).resolve().parents[1] / "ml" / "tests" / "fixtures" / "synthetic_scene.png"


def draw_scene() -> Image.Image:
    image = Image.new("RGB", (320, 180), (150, 190, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 100, 319, 179), fill=(90, 90, 90))
    draw.rectangle((60, 90, 140, 130), fill=(200, 40, 40))
    draw.ellipse((70, 122, 90, 142), fill=(20, 20, 20))
    draw.ellipse((110, 122, 130, 142), fill=(20, 20, 20))
    draw.text((5, 5), "SYNTHETIC TEST FIXTURE", fill=(0, 0, 0))
    return image


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    draw_scene().save(FIXTURE)
    print(f"Wrote {FIXTURE.name}")
