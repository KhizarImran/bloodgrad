"""Render `blood run bloodgrad.moons.main -- --frames` from stdin as a GIF."""

import sys

from PIL import Image, ImageDraw, ImageFont


CELL = 10
PAD = 40
TOP = 108
PAPER = "#111013"
TEXT = "#f9e9ed"
MUTED = "#c9aeb6"
REGION = {"+": "#481a2a", "-": "#142f3a"}
POINT = {"+": "#ff708a", "-": "#70d8de"}
TITLE = ImageFont.load_default(size=29)
LABEL = ImageFont.load_default(size=17)


def render(grid, bounds, samples, step, loss, correct):
    width, height = len(grid[0]) * CELL, len(grid) * CELL
    image = Image.new("RGB", (width + 2 * PAD, height + TOP + 79), PAPER)
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((1, 1, image.width - 2, image.height - 2), radius=18, outline="#48262f", width=2)
    draw.text((PAD, 23), "Two moons / decision boundary", fill=TEXT, font=TITLE)
    draw.text((PAD, 69), f"STEP {step:03}   LOSS {loss:.3f}   CORRECT {correct}/{len(samples)}", fill=MUTED, font=LABEL)

    for row, signs in enumerate(grid):
        y = TOP + row * CELL
        for col, sign in enumerate(signs):
            x = PAD + col * CELL
            draw.rectangle((x, y, x + CELL - 1, y + CELL - 1), fill=REGION[sign])
    for row, signs in enumerate(grid):
        y = TOP + row * CELL
        for col, sign in enumerate(signs):
            x = PAD + col * CELL
            if col and sign != signs[col - 1]:
                draw.line((x, y, x, y + CELL), fill=MUTED, width=2)
            if row and sign != grid[row - 1][col]:
                draw.line((x, y, x + CELL, y), fill=MUTED, width=2)

    left, right, bottom, top = bounds
    for x, y, sign in samples:
        px = PAD + (x - left) / (right - left) * width
        py = TOP + (top - y) / (top - bottom) * height
        draw.ellipse((px - 6, py - 6, px + 6, py + 6), fill=POINT[sign], outline=PAPER, width=2)

    legend = TOP + height + 27
    for x, sign in ((PAD, "+"), (PAD + 132, "-")):
        draw.ellipse((x, legend, x + 12, legend + 12), fill=POINT[sign])
        draw.text((x + 21, legend - 3), f"Moon {sign}1", fill=TEXT, font=LABEL)
    draw.text((image.width - PAD, legend - 3), "Shading = predicted class", fill=MUTED, font=LABEL, anchor="ra")
    return image


def main():
    lines = iter(sys.stdin)
    view, cols, rows, *extents = next(lines).split()
    if view != "view":
        raise ValueError("Expected a two-moons --frames trace on stdin")
    bounds = tuple(map(float, extents))
    samples, frames = [], []
    for line in lines:
        kind, a, b, c = line.split()
        if kind == "point":
            samples.append((float(a), float(b), c))
        elif kind == "frame":
            grid = [next(lines).strip() for _ in range(int(rows))]
            if any(len(row) != int(cols) for row in grid):
                raise ValueError(f"Wrong grid width at step {a}")
            frames.append(render(grid, bounds, samples, int(a), float(b), int(c)))
        else:
            raise ValueError(f"Unknown trace record: {kind}")

    output = sys.argv[1] if len(sys.argv) > 1 else "assets/two-moons.gif"
    durations = [220] * len(frames)
    durations[0], durations[-1] = 700, 1400
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations, loop=0)


if __name__ == "__main__":
    main()
