"""Image composition helpers (plain Python: numpy, pillow, opencv).
  python3 compose.py overlay <raw_rgba.png> <photo.jpg> <out.png> <label>
  python3 compose.py board <out.png>"""
import sys, os, glob
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def font(sz):
    for p in ('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf'):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def overlay(raw, photo, out, label, fill_alpha=0.45):
    r = np.array(Image.open(raw).convert('RGBA')).astype(float) / 255
    b = np.array(Image.open(photo).convert('RGB')).astype(float) / 255
    a = r[..., 3:4] * fill_alpha
    tint = np.array([1.0, 0.45, 0.1])
    o = b * (1 - a) + (r[..., :3] * 0.4 + tint * 0.6) * a
    m = (r[..., 3] > 0.5).astype(np.uint8)
    e = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    o[e] = (0.0, 0.75, 1.0)
    im = Image.fromarray((o * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    d.rectangle((0, 0, im.width, 34), fill=(0, 0, 0))
    d.text((10, 6), label, fill=(255, 255, 255), font=font(18))
    im.save(out)


def board(out):
    files = sorted(glob.glob(os.path.join(ROOT, 'references', 'photos', '*')))
    W = 600; tiles = []
    for f in files:
        im = Image.open(f).convert('RGB'); im = im.resize((W, int(im.height * W / im.width)))
        n = os.path.basename(f)
        tag = 'SCHEMATIC DRAWING (orthographic-like, not factory)' if 'blueprint' in n else 'PERSPECTIVE PHOTO - not orthographic'
        canvas = Image.new('RGB', (W, im.height + 52), 'white'); canvas.paste(im, (0, 52))
        d = ImageDraw.Draw(canvas); d.text((6, 4), n[:-4], fill=(0, 0, 0), font=font(15))
        d.text((6, 26), tag, fill=(200, 40, 0), font=font(14))
        tiles.append(canvas)
    cols = 3; rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    Hs = [max(t.height for t in r) for r in rows]
    B = Image.new('RGB', (cols * W + (cols + 1) * 10, sum(Hs) + 10 * (len(rows) + 1) + 60), (235, 236, 238))
    d = ImageDraw.Draw(B)
    d.text((10, 14), 'Toyota Prius XW50 (2016-18) - stage 00 reference board. Licences: references/../00_global/sources.json',
           fill=(0, 0, 0), font=font(20))
    y = 60
    for r, h in zip(rows, Hs):
        for i, t in enumerate(r):
            B.paste(t, (10 + i * (W + 10), y))
        y += h + 10
    B.save(out)


if __name__ == '__main__':
    if sys.argv[1] == 'overlay':
        overlay(*sys.argv[2:6])
    else:
        board(sys.argv[2])
