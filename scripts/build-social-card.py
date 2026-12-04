"""Render the text-only academic sharing card from the public identity data."""

import argparse
import json
import os
import subprocess
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font-dir", type=Path,
                        default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    parser.add_argument("--output", type=Path, default=ROOT / "public" / "academic-portfolio.jpg")
    args = parser.parse_args()
    records = json.loads(subprocess.check_output(
        ["node", str(ROOT / "scripts" / "professional-document-data.mjs")],
        cwd=ROOT, encoding="utf-8",
    ))
    identity = records["identity"]
    affiliation = identity["formerRole"].split(", ", 1)
    navy, ink, slate = "#18344D", "#28323B", "#536679"
    canvas = Image.new("RGB", (1200, 630), "#FFFFFF")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1199, 16), fill=navy)
    draw.rectangle((45, 58, 1154, 578), outline="#D7E0E7", width=2)
    draw.rectangle((88, 108, 160, 113), fill="#A18A60")
    draw.line((88, 475, 1112, 475), fill="#D7E0E7", width=2)

    def write(point, value, font, size, fill):
        face = ImageFont.truetype(str(args.font_dir / font), size)
        if point[0] + draw.textlength(value, font=face) > 1112:
            raise ValueError(f"Sharing card text does not fit: {value}")
        draw.text(point, value, font=face, fill=fill, anchor="lt")

    write((88, 158), identity["name"], "georgiab.ttf", 75, navy)
    write((91, 267), identity["subtitle"], "arialbd.ttf", 30, ink)
    write((91, 345), affiliation[0], "arial.ttf", 28, slate)
    write((91, 391), affiliation[1], "arial.ttf", 28, slate)
    write((91, 521), urlsplit(identity["website"]).netloc, "arial.ttf", 23, navy)
    canvas.save(args.output, "JPEG", quality=89, optimize=True, progressive=True)


if __name__ == "__main__":
    main()
