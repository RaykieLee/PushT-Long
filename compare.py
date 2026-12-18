from view import (
    tet,
    loop,
    dot,
    box,
    text,
    circle,
    INK,
    DIM,
    GREEN,
    BLUE,
    RED,
    WHITE,
    PAPER,
    LINE,
)
import view
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
import cv2, numpy as np, json, subprocess, functools

root = Path(__file__).resolve().parent
W, H = 1440, 988
S = 610
K = S / 512


@functools.lru_cache(None)
def font(size, bold=False):
    f = root / "fonts" / ("LongB.otf" if bold else "LongR.otf")
    if f.exists():
        return ImageFont.truetype(str(f), size)
    return ImageFont.truetype(
        "/usr/share/fonts/opentype/noto/NotoSansCJK-"
        + ("Bold" if bold else "Regular")
        + ".ttc",
        size,
        index=2,
    )


view.font = font


class Panel:
    def __init__(self, f):
        r = json.load(open(root / (f + ".json.out")))
        self.r = r
        self.trace = np.array(r["trace"])
        self.ends = np.array(r["passed"]) * 10
        self.goals = r["case"]["goals"]
        self.limit = len(self.trace) - 1
        self.floor = np.full((S, S, 3), (247, 249, 252), np.uint8)
        for x in range(20, S, 26):
            for y in range(20, S, 26):
                dot(self.floor, (x, y), 1, (213, 223, 234))
        cv2.rectangle(self.floor, (5, 5), (S - 7, S - 7), (214, 224, 235), 3)

    def paint(self, im, d, x, t):
        t = min(t, self.limit)
        n = int(sum(self.ends <= t))
        total = len(self.goals)
        completed = t == self.limit
        ok = n == total
        stage = min(n, total - 1)
        left = int(self.ends[stage - 1]) if stage else 0
        g = self.goals[stage]
        s = self.trace[t]
        board = self.floor.copy()
        gv = tet(g) * K
        gp = np.array(g[:2]) * K
        cv2.fillPoly(
            board, [np.rint(gv).astype("int32")], (190, 241, 221), lineType=cv2.LINE_AA
        )
        dot(board, gp, 18, (190, 241, 221))
        p = np.rint(self.trace[: t + 1 : 2, :2] * K).astype("int32")
        cv2.polylines(board, [p], False, (192, 207, 239), 3, cv2.LINE_AA)
        q = np.rint(self.trace[left : t + 1, :2] * K).astype("int32")
        cv2.polylines(board, [q], False, (111, 155, 254), 4, cv2.LINE_AA)
        for m in self.r["decisions"]:
            if left <= m * 10 <= t:
                dot(
                    board,
                    self.trace[m * 10, :2] * K,
                    4,
                    (255, 255, 255),
                    (52, 102, 222),
                )
        for a, b, r in self.r["posts"]:
            c = np.array([a, b]) * K
            dot(board, c, round(r * K), (253, 166, 84), (191, 87, 14))
            dot(board, c, round(r * K) - 6, (241, 132, 52))
            dot(board, c, 4, (255, 236, 213))
        poly = tet(s) * K
        cv2.fillPoly(
            board, [np.rint(poly).astype("int32")], (47, 65, 92), lineType=cv2.LINE_AA
        )
        loop(board, poly, (20, 36, 64), 2)
        dot(board, s[:2] * K, 18, (45, 98, 240), (255, 255, 255))
        dot(board, s[:2] * K, 4, (255, 255, 255))
        loop(board, gv, (0, 167, 118), 2, True)
        for a in range(0, 360, 45):
            cv2.ellipse(
                board,
                tuple(np.rint(gp).astype(int)),
                (18, 18),
                0,
                a + 3,
                a + 32,
                (7, 167, 118),
                2,
                cv2.LINE_AA,
            )
        im.paste(Image.fromarray(board), (x + 24, 194))
        label = (
            "全部达标"
            if ok
            else ("本段超时" if completed else f"目标  {stage + 1} / {total}")
        )
        text(
            d,
            x + 630,
            157,
            label,
            24,
            GREEN if ok else RED if completed else BLUE,
            True,
            "rm",
        )
        for i in range(total):
            box(
                d,
                x + 30 + i * 86,
                819,
                80,
                7,
                GREEN
                if i < n
                else (RED if completed else BLUE)
                if i == stage
                else LINE,
                3,
            )
        cnt = sum(j * 10 <= t for j in self.r["decisions"])
        for dx, word in [
            (32, f"已完成  {n} / {total}"),
            (254, f"动作  {t // 10} 步"),
            (467, f"推理  {cnt} 次"),
        ]:
            text(d, x + dx, 861, word, 22, INK, True)


class Pair:
    def __init__(self, a, b, title, ta, tb):
        self.panels = [Panel(a), Panel(b)]
        assert self.panels[0].r["case"] == self.panels[1].r["case"]
        self.limit = max(p.limit for p in self.panels)
        im = Image.new("RGB", (W, H), PAPER)
        d = ImageDraw.Draw(im)
        text(d, 49, 46, title, 35, INK, True)
        text(
            d,
            50,
            93,
            "连续完成 7 个目标，每段最多 60 步。达标后保留当前位置和速度，直接进入下一段。",
            20,
            DIM,
        )
        text(d, 1390, 43, "INTACT-JEPA    /    PushT", 22, DIM, True, "rm")
        for x, c, word in [
            (966, BLUE, "推杆"),
            (1075, INK, "积木"),
            (1185, GREEN, "目标"),
            (1295, "#F18B34", "障碍物"),
        ]:
            circle(d, x, 94, 9, c)
            text(d, x + 19, 93, word, 19, DIM)
        for x, word in zip([48, 734], [ta, tb]):
            box(d, x, 123, 658, 774, WHITE, 20, LINE)
            text(d, x + 29, 157, word, 25, INK, True)
        self.base = im

    def frame(self, t):
        im = self.base.copy()
        d = ImageDraw.Draw(im)
        for x, p in zip([48, 734], self.panels):
            p.paint(im, d, x, t)
        text(
            d,
            49,
            942,
            "每次预测 25 步，执行 5 步后重新观察。绿色虚线标记推杆和积木要到达的位置。",
            21,
            DIM,
        )
        text(d, 1390, 942, "仿真轨迹回放   /   1×", 20, DIM, False, "rm")
        return im


def video(pairs, file):
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "25",
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-threads",
            "4",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(file),
        ],
        stdin=subprocess.PIPE,
    )
    for p in pairs:
        for i in range(0, p.limit + 1, 4):
            b = p.frame(i).tobytes()
            for _ in range(25 if i == 0 else 1):
                proc.stdin.write(b)
        b = p.frame(p.limit).tobytes()
        for _ in range(60):
            proc.stdin.write(b)
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError("ffmpeg failed")


def pairs():
    return [
        Pair("4949", "o3", "01   从角落推回中央", "空场", "增加 4 根固定圆柱"),
        Pair(
            "B", "C", "02   只移动左上方的一根圆柱", "原位置", "圆柱向右移动 32 个单位"
        ),
    ]


if __name__ == "__main__":
    video(pairs(), root / "PushT-Long.mp4")
