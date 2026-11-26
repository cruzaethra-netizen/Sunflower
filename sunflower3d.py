"""
sunflower3d.py - a blooming, rotating ASCII sunflower.

Setup:   pip install pygame numpy
Run:     python sunflower3d.py
Keys:    SPACE = replay the bloom      ESC = quit

How it works:
  1. The flower is a 3D point cloud (a seed head laid out with the golden angle,
     plus two rings of petals).
  2. Every frame the petals open a little more, the whole flower rotates,
     and the points are projected onto a grid of text cells.
  3. Each cell gets a character + colour based on how bright that spot is.
     Bright cells spell out the WORD below, dark cells use symbols.
  4. A blurred copy of the frame is added on top for the glow.
"""
import math
import sys
import time

import numpy as np
import pygame

# ----------------------------- settings you can tweak -----------------------------
W, H = 960, 900          # window size
FPS = 30
FONT_SIZE = 12           # smaller = more detail (and slower)
WORD = "sunshine"        # text that makes up the bright parts
RAMP = ".:-=+*"          # symbols for the dark parts
SEED_CHARS = "0o@#O8"    # symbols for the seed head
SCALE = 280.0            # flower size on screen
CYCLE = 24.0             # seconds for one bloom (open -> hold -> close)
LEVELS = 14              # brightness steps
GOLDEN = math.pi * (3 - math.sqrt(5))
CENTER_R = 0.42          # radius of the seed head
CAM = 4.5                # camera distance (perspective strength)
# -----------------------------------------------------------------------------------


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def petal_layer(count, length, width, start, phase, curl, bias_deg, gain, rng):
    nu, nv = 34, 9
    u, v = np.linspace(0, 1, nu), np.linspace(-1, 1, nv)
    U, V = np.meshgrid(u, v, indexing="ij")
    U, V = U.ravel(), V.ravel()
    w = width * np.sin(np.pi * U ** 0.75) ** 0.8        # pointed petal outline
    s = V * w                                            # sideways offset
    r = start + U * length                               # distance from centre
    h = curl * length * U ** 2 + 0.7 * s ** 2            # petal curl / cup
    shade = (0.5 + 0.5 * U) * (0.85 + 0.15 * np.cos(V * np.pi * 3)) * (1 - 0.45 * np.abs(V) ** 2) * gain
    n = U.size
    phi = np.arange(count) * 2 * np.pi / count + phase
    return {
        "r": np.tile(r, count), "s": np.tile(s, count), "h": np.tile(h, count),
        "phi": np.repeat(phi, n),
        "delay": np.repeat(rng.uniform(0, 0.45, count), n),
        "jit": np.repeat(np.radians(rng.uniform(-6, 6, count)), n),
        "bias": np.full(n * count, math.radians(bias_deg)),
        "shade": np.tile(shade, count),
    }


class Flower:
    def __init__(self):
        rng = np.random.default_rng(7)
        layers = [
            petal_layer(21, 0.80, 0.14, CENTER_R * 0.6, math.pi / 21, 0.25, -4, 0.75, rng),
            petal_layer(34, 0.78, 0.13, CENTER_R * 0.8, 0.0, 0.30, 2, 1.00, rng),
        ]
        self.p = {k: np.concatenate([L[k] for L in layers]) for k in layers[0]}

        n = 1100                                         # seed head (phyllotaxis)
        i = np.arange(n)
        rad = CENTER_R * np.sqrt(i / n)
        th = i * GOLDEN
        self.seed_xyz = np.stack([
            rad * np.cos(th), rad * np.sin(th),
            0.16 * CENTER_R * (1 - (rad / CENTER_R) ** 2) + 0.02,
        ], axis=1)
        self.seed_shade = 0.3 + 0.35 * (rad / CENTER_R) + 0.3 * rng.random(n)

        self.mat = np.concatenate([np.zeros(self.p["r"].size, int), np.ones(n, int)])
        self.base = np.concatenate([self.p["shade"], self.seed_shade])

    def points(self, o):
        p = self.p
        ok = smoothstep(o * 1.45 - p["delay"])           # staggered opening
        pitch = (1 - ok) * math.radians(78) + ok * math.radians(8) + p["bias"] + p["jit"] * ok
        xr = p["r"] * np.cos(pitch) - p["h"] * np.sin(pitch)
        z = p["r"] * np.sin(pitch) + p["h"] * np.cos(pitch)
        x = xr * np.cos(p["phi"]) - p["s"] * np.sin(p["phi"])
        y = xr * np.sin(p["phi"]) + p["s"] * np.cos(p["phi"])
        return np.concatenate([np.stack([x, y, z], axis=1), self.seed_xyz])


def rotation(t):
    a, b, c = t * 0.35, 0.45 * math.sin(t * 0.45), 0.7 + 0.2 * math.sin(t * 0.7)
    rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    rx = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    return rx @ ry @ rz


class Renderer:
    def __init__(self):
        self.flower = Flower()
        self.font = pygame.font.SysFont("consolas,menlo,dejavusansmono,couriernew,monospace",
                                        FONT_SIZE, bold=True)
        self.cw = self.font.size("M")[0]
        self.ch = self.font.get_height() - 2
        self.cols, self.rows = W // self.cw, H // self.ch
        self.cache = {}
        self.frame = pygame.Surface((W, H))

    def glyph(self, mat, level, ch):
        key = (mat, level, ch)
        g = self.cache.get(key)
        if g is None:
            t = level / (LEVELS - 1)
            if mat == 0:   # petals: amber -> yellow -> pale gold highlight
                col = lerp((70, 38, 0), (255, 205, 25), min(1, t * 1.15))
                if t > 0.88:
                    col = lerp(col, (255, 245, 170), (t - 0.88) / 0.12)
            else:          # seed head: dark brown -> tan
                col = lerp((55, 28, 8), (190, 120, 45), t)
                if t > 0.85:
                    col = lerp(col, (215, 165, 85), (t - 0.85) / 0.15)
            g = self.cache[key] = self.font.render(ch, True, col)
        return g

    def render(self, screen, t):
        # bloom timeline: open (0-5s) -> hold -> close (last 5s)
        tt = t % CYCLE
        o = float(smoothstep(tt / 5.0) * (1 - smoothstep((tt - (CYCLE - 5)) / 5.0)))
        o *= 0.95 + 0.05 * math.sin(t * 1.3)

        pts = self.flower.points(o) @ rotation(t).T
        z = pts[:, 2]
        f = CAM / (CAM - z)
        col = ((W / 2 + SCALE * pts[:, 0] * f) // self.cw).astype(int)
        row = ((H / 2 - SCALE * pts[:, 1] * f) // self.ch).astype(int)
        ok = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)

        order = np.argsort(z[ok])                        # far -> near, nearest wins
        idx = (row[ok] * self.cols + col[ok])[order]
        shade = self.flower.base[ok][order] * (0.55 + 0.55 * np.clip((z[ok][order] + 1.3) / 2.6, 0, 1))
        cell_mat = np.full(self.cols * self.rows, -1)
        cell_shade = np.zeros(self.cols * self.rows)
        cell_mat[idx] = self.flower.mat[ok][order]
        cell_shade[idx] = shade

        self.frame.fill((0, 0, 0))
        blits = []
        for c in np.nonzero(cell_mat >= 0)[0]:
            r, cc = divmod(int(c), self.cols)
            mat = int(cell_mat[c])
            level = int(np.clip(cell_shade[c] * 1.3, 0, 1) ** 0.85 * (LEVELS - 1))
            if level < len(RAMP):
                ch = RAMP[level]
            elif mat == 1:
                ch = SEED_CHARS[(cc * 7 + r * 3) % len(SEED_CHARS)]
            else:
                ch = WORD[(cc + r) % len(WORD)]
                if level >= LEVELS - 3:
                    ch = ch.upper()
            blits.append((self.glyph(mat, level, ch), (cc * self.cw, r * self.ch)))
        self.frame.blits(blits, False)

        small = pygame.transform.smoothscale(self.frame, (W // 8, H // 8))
        glow = pygame.transform.smoothscale(small, (W, H))
        glow.fill((170, 170, 170), special_flags=pygame.BLEND_RGB_MULT)
        screen.blit(self.frame, (0, 0))
        screen.blit(glow, (0, 0), special_flags=pygame.BLEND_RGB_ADD)


def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("sunflower3d.py")
    clock = pygame.time.Clock()
    renderer = Renderer()
    t0 = time.time()
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                sys.exit()
            if e.type == pygame.KEYDOWN and e.key == pygame.K_SPACE:
                t0 = time.time()
        renderer.render(screen, time.time() - t0)
        pygame.display.flip()
        clock.tick(FPS)


if __name__ == "__main__":
    main()
