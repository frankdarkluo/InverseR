"""Top-down images (600 x 1024 px) of the playing end of a curling sheet, in the bench frame.

Bench frame: metres, x right, y up toward the back line, button at (0, 0); the delivery comes
from the hack at (0, -38.405), below the image. Stones are drawn to scale with their local number.
"""
from PIL import Image, ImageDraw, ImageFont

import curlsim as cs

W_PX, H_PX = 600, 1024
HOG, BACK, HALF = cs.HOG_Y - cs.TEE_Y, cs.BACK_Y - cs.TEE_Y, cs.HALF_W
Y_LO, Y_HI = HOG - 0.3, BACK + 0.6
SCALE = min(500 / (2 * HALF), 940 / (Y_HI - Y_LO))          # px per metre
X0, Y0 = (W_PX - 2 * HALF * SCALE) / 2 + 10, 40             # pixel of (-HALF, Y_HI)
COLOURS = {1: (214, 39, 40), 2: (242, 196, 15)}           # 1 = delivering team, 2 = opponent
HOUSE = [(1.829, (59, 125, 216)), (1.219, (255, 255, 255)), (0.610, (214, 39, 40)), (0.152, (255, 255, 255))]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def px(x, y):
    return X0 + (x + HALF) * SCALE, Y0 + (Y_HI - y) * SCALE


def render(stones, out_png, caption, paths=None, aim_x=None):
    """stones: (label, team, x, y) in the bench frame; NaN positions (out of play) are skipped.
    paths: optional (team, [(x, y), ...]) polylines drawn under the stones.
    aim_x: optional broom position on the tee line; draws the aim line from the hack."""
    img = Image.new("RGB", (W_PX, H_PX), (238, 238, 238))
    d = ImageDraw.Draw(img)
    small, mid = ImageFont.truetype(FONT, 11), ImageFont.truetype(FONT, 13)
    d.rectangle([px(-HALF, Y_HI), px(HALF, Y_LO)], fill=(238, 243, 247), outline=(60, 60, 60), width=2)
    for r, c in HOUSE:
        d.ellipse([px(-r, r), px(r, -r)], fill=c, outline=(85, 85, 85))
    d.line([px(0, Y_LO), px(0, Y_HI)], fill=(60, 60, 60), width=1)
    for y, w, c in ((0, 1, (50, 50, 50)), (BACK, 2, (50, 50, 50)), (HOG, 4, (176, 48, 48))):
        d.line([px(-HALF, y), px(HALF, y)], fill=c, width=w)
    d.text(px(0, HOG + 0.15), "HOG LINE", font=small, fill=(176, 48, 48), anchor="mm")
    d.text(px(0, BACK + 0.15), "BACK LINE", font=small, fill=(50, 50, 50), anchor="mm")
    for v in range(-2, 3):
        x, y = px(v, Y_LO)
        d.line([(x, y), (x, y + 5)], fill=(0, 0, 0))
        d.text((x, y + 7), str(v), font=small, fill=(0, 0, 0), anchor="mt")
    for v in range(-6, 3):
        x, y = px(-HALF, v)
        d.line([(x - 5, y), (x, y)], fill=(0, 0, 0))
        d.text((x - 7, y), str(v), font=small, fill=(0, 0, 0), anchor="rm")
    if aim_x is not None:
        f = (Y_LO + cs.TEE_Y) / cs.TEE_Y                       # aim line enters the image at y = Y_LO
        d.line([px(aim_x * f, Y_LO), px(aim_x, 0)], fill=(20, 120, 20), width=2)
        bx, by = px(aim_x, 0)
        d.ellipse([bx - 6, by - 6, bx + 6, by + 6], fill=(20, 120, 20))
        d.text((bx + 9, by - 18), "broom", font=small, fill=(20, 120, 20))
    for team, pts in paths or []:
        d.line([px(x, y) for x, y in pts if x == x], fill=COLOURS[team], width=1)
    for label, team, x, y in stones:
        if x != x:
            continue
        cx, cy = px(x, y)
        r = cs.R * SCALE
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(125, 125, 125), outline=(0, 0, 0), width=2)
        d.ellipse([cx - 0.7 * r, cy - 0.7 * r, cx + 0.7 * r, cy + 0.7 * r], fill=COLOURS[team])
        d.text((cx, cy), str(label), font=mid, fill=(255, 255, 255) if team == 1 else (0, 0, 0), anchor="mm")
    d.text((10, 8), "x right / y up toward back line; button (0, 0); sheet 4.572 m wide; "
           "delivery from hack (0, -38.405)", font=small, fill=(0, 0, 0))
    d.text((X0, H_PX - 22), caption, font=mid, fill=(0, 0, 0))
    img.save(out_png)
