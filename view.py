"""Data visualization. It reads recorded physics states and cannot generate actions."""

import math
from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
W, H = 1440, 900
INK = "#17263B"
DIM = "#54667B"
BLUE = "#285CE8"
GREEN = "#008567"
RED = "#BC471C"
PAPER = "#F2F5F9"
LINE = "#DCE3EE"
WHITE = "#FFFFFF"
X = (48, 734)
CARD = 658
BX = 18
BY = 205
BW = 622
BH = 400
SHAPE = np.float64(
    [[-60, 0], [60, 0], [60, 30], [15, 30], [15, 120], [-15, 120], [-15, 30], [-60, 30]]
)
BUTTONS = [
    (48, 162, "上一局"),
    (222, 162, "下一局"),
    (396, 164, "重新推演"),
    (572, 124, "重播"),
    (708, 126, "暂停"),
]
SCENES = [
    (
        "蓝色圆点推动 T 形积木，让两者分别对齐绿色轮廓。",
        "两边都在第 25 步达标。更频繁地观察，这一局没有省下步数。",
    ),
    (
        "开局前 5 步完全相同。留意两边的蓝点从哪里开始分开。",
        "右边第 25 步达标。左边继续推到第 50 步，仍然偏离目标。",
    ),
    (
        "这次蓝点需要绕到积木下方。观察它能否重新接触积木。",
        "两边都没能把积木推到位。多看几次也可能找不到正确的接触点。",
    ),
]


@lru_cache(maxsize=64)
def font(size, bold=False):
    path = ROOT / "fonts" / ("Semibold.otf" if bold else "Regular.otf")
    if path.exists():
        return ImageFont.truetype(str(path), size)
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size,
        index=2,
    )


def text(d, x, y, txt, size, color=INK, bold=False, anchor="lm"):
    d.text((x, y), str(txt), fill=color, font=font(size, bold), anchor=anchor)


def box(d, x, y, w, h, fill, rad=14, edge=None):
    d.rounded_rectangle(
        (x, y, x + w - 1, y + h - 1), radius=rad, fill=fill, outline=edge, width=1
    )


def circle(d, x, y, r, color, border=None):
    d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=border, width=2)


def tet(s):
    a = s[4]
    c = math.cos(a)
    sn = math.sin(a)
    return SHAPE @ np.array([[c, sn], [-sn, c]]) + np.array(s[2:4])


def pos(a):
    return tuple(np.rint(a).astype(int))


def dot(mat, p, r, fill, border=None, k=2):
    cv2.circle(mat, pos(p), r, fill, -1, cv2.LINE_AA)
    if border:
        cv2.circle(mat, pos(p), r, border, k, cv2.LINE_AA)


def loop(mat, v, color, width=2, dash=False):
    if not dash:
        cv2.polylines(
            mat, [np.rint(v).astype("int32")], True, color, width, cv2.LINE_AA
        )
        return
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        n = max(1, round(np.linalg.norm(a - b) / 14))
        for i in range(n):
            cv2.line(
                mat,
                pos(a + (b - a) * (i + 0.08) / n),
                pos(a + (b - a) * (i + 0.70) / n),
                color,
                width,
                cv2.LINE_AA,
            )


class View:
    def __init__(self, pair, idx=0, movie=False):
        self.pair = pair
        self.idx = idx
        self.case = pair[0]["case"]
        self.movie = movie
        self.limit = max(r["steps"] for r in pair) * 10
        self.goal = self.case["goal"]
        self.traces = [np.array(r["trace"], dtype=float) for r in pair]
        # Shared, fixed camera per comparison. Cropping is only for visualization.
        points = [tet(self.goal), np.array([self.goal[:2]])]
        for tr in self.traces:
            points.extend([tr[:, :2] + 16, tr[:, :2] - 16])
            points += [tet(s) for s in tr[::4]]
        stacked = np.vstack(points)
        lo, hi = stacked.min(0), stacked.max(0)
        self.k = min(
            (BW - 74) / max(hi[0] - lo[0], 1), (BH - 68) / max(hi[1] - lo[1], 1), 1.82
        )
        self.o = np.array([BW / 2, BH / 2]) - self.k * (lo + hi) / 2
        self.back = self.make_back()
        self.base = self.make_base()

    def make_back(self):
        img = np.full((BH, BW, 3), (247, 249, 252), dtype=np.uint8)
        for y in range(20, BH, 24):
            for x in range(11, BW, 24):
                dot(img, (x, y), 1, (220, 227, 237))
        gv = tet(self.goal) * self.k + self.o
        gp = np.array(self.goal[:2]) * self.k + self.o
        cv2.fillPoly(img, [np.rint(gv).astype("int32")], (195, 240, 222), cv2.LINE_AA)
        dot(img, gp, round(15 * self.k), (195, 240, 222))
        return img

    def make_base(self):
        im = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(im)
        text(d, 49, 51, "JEPA 推积木实验", 39, INK, True)
        text(d, 50, 99, "同一模型、起点和目标，只改变重新看图规划的频率。", 22, DIM)
        text(d, 1391, 43, "INTACT-JEPA    /    PushT    /    CPU", 20, DIM, True, "rm")
        circle(d, 892, 99, 10, BLUE)
        text(d, 914, 98, "推杆", 21, DIM, True)
        d.polygon(
            [
                (1005, 89),
                (1027, 89),
                (1027, 95),
                (1020, 95),
                (1020, 109),
                (1012, 109),
                (1012, 95),
                (1005, 95),
            ],
            fill=INK,
        )
        text(d, 1040, 98, "积木", 21, DIM, True)
        box(d, 1133, 88, 25, 20, "#BBEBD9", 4, GREEN)
        text(d, 1171, 98, "目标", 21, DIM, True)
        d.line((1263, 99, 1291, 99), fill="#8CAAFE", width=4)
        circle(d, 1277, 99, 5, WHITE, BLUE)
        text(d, 1303, 98, "观察点", 21, DIM, True)
        for col, x in enumerate(X):
            box(d, x, 139, CARD, 580, "#E7EBF1", 22)
            box(d, x, 136, CARD, 580, WHITE, 22, LINE)
            box(d, x + 22, 155, 36, 34, "#E9EFFB", 9)
            text(d, x + 40, 171, "AB"[col], 20, BLUE, True, "mm")
            text(
                d,
                x + 71,
                170,
                f"每 {self.pair[col]['interval']} 步重新观察",
                26,
                INK,
                True,
            )
            for i, (label, offset) in enumerate(
                zip(
                    ["执行步数", "看图次数", "位置误差", "角度误差"],
                    [28, 181, 334, 490],
                )
            ):
                text(d, x + offset, 635, label, 18, DIM)
                if i > 0:
                    d.line(
                        (x + offset - 20, 633, x + offset - 20, 689), fill=LINE, width=1
                    )
        return im

    def xy(self, click):
        for x in X:
            if x + BX <= click[0] < x + BX + BW and BY <= click[1] < BY + BH:
                return (np.array([click[0] - x - BX, click[1] - BY]) - self.o) / self.k
        return None

    def board(self, j, t, r):
        img = self.back.copy()
        data = self.traces[j]
        s = data[t]
        p = s[:2] * self.k + self.o
        v = tet(s) * self.k + self.o
        path = np.rint(data[: t + 1, :2] * self.k + self.o).astype("int32")
        cv2.polylines(img, [path], False, (127, 161, 252), 4, cv2.LINE_AA)
        for i in range(0, t + 1, 10 * r["interval"]):
            if i >= len(r["actions"]) * 10:
                break
            dot(img, path[i], 5, (255, 255, 255), (44, 95, 222))
        poly = np.rint(v).astype("int32")
        cv2.fillPoly(
            img, [poly + np.int32([0, 3])], (200, 211, 226), lineType=cv2.LINE_AA
        )
        cv2.fillPoly(img, [poly], (47, 65, 92), lineType=cv2.LINE_AA)
        loop(img, v, (27, 46, 74), 2)
        cr = round(15 * self.k)
        dot(img, p, cr, (45, 98, 240), (255, 255, 255), 2)
        dot(img, p, max(2, cr // 5), (253, 254, 255))
        gv = tet(self.goal) * self.k + self.o
        gp = np.array(self.goal[:2]) * self.k + self.o
        loop(img, gv, (7, 167, 118), 2, True)
        for a in range(0, 360, 45):
            cv2.ellipse(
                img, pos(gp), (cr, cr), 0, a + 3, a + 32, (7, 167, 118), 2, cv2.LINE_AA
            )
        return Image.fromarray(img)

    def frame(self, t, paused=False, notice=""):
        t = max(0, min(int(t), self.limit))
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        for j, (x, r) in enumerate(zip(X, self.pair)):
            tick = min(t, 10 * r["steps"])
            im.paste(self.board(j, tick, r), (x + BX, BY))
            step = tick // 10
            done = step >= r["steps"]
            if done:
                label, clr, bg = (
                    ("已达标", GREEN, "#DFF6EC")
                    if r["success"]
                    else ("未达标", RED, "#FFECE1")
                )
            else:
                label, clr, bg = (
                    ("推演中", BLUE, "#EDF2FF") if t > 0 else ("起点", DIM, "#EFF3F7")
                )
            box(d, x + 530, 154, 104, 37, bg, 18)
            text(d, x + 582, 171, label, 19, clr, True, "mm")
            n = min(len(r["plans"]), step // r["interval"] + 1)
            dist, deg = r["errors"][step]
            vals = [str(step) + " / 50", str(n), f"{dist:.1f}", f"{deg:.1f}°"]
            for k, (v, offset) in enumerate(zip(vals, [28, 181, 334, 490])):
                color = (
                    GREEN if (k == 2 and dist < 20) or (k == 3 and deg < 20) else INK
                )
                text(d, x + offset, 674, v, 29, color, True)
        # Exact simulation time (10 physics substeps per action).
        box(d, 48, 741, 1344, 6, "#DAE2ED", 3)
        box(d, 48, 741, max(6, round(1344 * t / self.limit)), 6, BLUE, 3)
        circle(d, 48 + round(1344 * t / self.limit), 744, 7, BLUE)
        name = self.case["name"]
        if self.movie:
            text(d, 48, 793, f"{self.idx + 1:02d} / 03", 22, BLUE, True)
            text(d, 174, 791, name, 27, INK, True)
            text(d, 374, 791, SCENES[self.idx][int(t >= self.limit)], 25, INK, True)
            text(
                d,
                48,
                852,
                "达标条件为位置误差小于 20 个仿真单位，且角度误差小于 20°。位置误差同时计入推杆和积木。",
                19,
                DIM,
            )
            text(d, 1392, 852, "仿真回放   /   0.75×", 18, DIM, False, "rm")
        else:
            text(d, 48, 789, f"{self.idx + 1:02d} / 06     {name}", 23, INK, True)
            text(
                d,
                1392,
                789,
                notice
                or "点击场地更换推杆起点   ·   点击进度条定位   ·   两项误差均小于 20 时达标",
                19,
                DIM,
                False,
                "rm",
            )
            for i, (x, w, label) in enumerate(BUTTONS):
                if i == 4 and (paused or t >= self.limit):
                    label = "播放"
                box(
                    d,
                    x,
                    824,
                    w,
                    54,
                    BLUE if i == 1 else WHITE,
                    12,
                    LINE if i != 1 else None,
                )
                text(
                    d, x + w // 2, 850, label, 21, WHITE if i == 1 else INK, True, "mm"
                )
            text(d, 1392, 850, "空格   暂停或播放", 18, DIM, False, "rm")
        return im
