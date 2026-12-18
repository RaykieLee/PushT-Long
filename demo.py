"""Play verified model traces or rerun inference locally with --run."""

import os, sys, json

os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
from compare import pairs, W, H, root


def verify():
    for p in pairs():
        for panel in p.panels:
            r = panel.r
            assert len(r["trace"]) == 10 * len(r["actions"]) + 1
            assert len(r["passed"]) <= len(r["case"]["goals"])
            for a, g in zip(r["passed"], r["case"]["goals"]):
                import math

                s = r["trace"][a * 10]
                assert math.dist(s[:4], g[:4]) < 20
                assert abs(math.remainder(s[4] - g[4], 2 * math.pi)) < math.pi / 9
            print("Steps", len(r["actions"]), "passed at", r["passed"], flush=True)
        p.frame(0)
        p.frame(p.limit)


if "--run" in sys.argv:
    from long_run import task, load_model

    m = load_model()
    for name in ["4949", "o3", "B", "C"]:
        file = root / (name + ".json")
        c = json.loads(file.read_text())
        print("Running", name, flush=True)
        r = task(m, c["case"], c["posts"], c.get("limit", 60))
        file.with_suffix(".json.out").write_text(json.dumps(r))
verify()
if "--test" in sys.argv:
    sys.exit()
import pygame

pygame.display.init()
sw, sh = pygame.display.get_desktop_sizes()[0]
k = min(1, 0.9 * sw / W, 0.85 * sh / H)
size = round(W * k), round(H * k)
screen = pygame.display.set_mode(size)
pygame.display.set_caption(
    "PushT   |   1 / 2   Compare     Space   Pause     Left / Right   Seek     R   Replay"
)
clock = pygame.time.Clock()
runs = pairs()
i = 0
t = -100
pause = False
while True:
    dt = min(clock.tick(30), 100)
    for ev in pygame.event.get():
        if ev.type == pygame.QUIT or (
            ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE
        ):
            pygame.quit()
            sys.exit()
        if ev.type != pygame.KEYDOWN:
            continue
        if ev.key == pygame.K_SPACE:
            pause = not pause
        if ev.key in (pygame.K_1, pygame.K_2, pygame.K_r):
            if ev.key != pygame.K_r:
                i = int(ev.unicode) - 1
            t = -50
            pause = False
        if ev.key in (pygame.K_LEFT, pygame.K_RIGHT):
            t = max(
                0, min(runs[i].limit, t + (50 if ev.key == pygame.K_RIGHT else -50))
            )
            pause = True
    if not pause:
        t += dt / 10
    if t > runs[i].limit + 240:
        i = 1 - i
        t = -100
    im = runs[i].frame(min(runs[i].limit, max(0, int(t))))
    src = pygame.image.frombuffer(im.tobytes(), (W, H), "RGB")
    screen.blit(pygame.transform.smoothscale(src, size), (0, 0))
    pygame.display.flip()
