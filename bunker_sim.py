#!/usr/bin/env python3
"""
BUNKER SIEGE — 2.5D voxel bomb-penetration simulator.

Cross-section of ground: sky, water table, dirt, bedrock and a
steel-reinforced concrete bunker buried at depth. Drop different
ordnance and watch each one penetrate, detonate and carve a cavity.

Bomb types (1-5):
  1 HE      — high explosive, surface detonates, big blast bubble
  2 AT      — anti-tank shaped charge, copper jet punches deep, then HE detonation
  3 GPP     — ground penetrating bomb (kinetic penetrator), drills to the bunker
  4 THERMO  — thermobaric fuel-air, wide low-yield blast, overpressure sweep
  5 INCEND — thermite/incendiary, burns a crater and sets fire underground

Controls:
  1-5       select bomb          SPACE / CLICK   drop bomb at cursor
  P         pause                R               reset terrain
  G         toggle gravity dust  C               clear debris marks
  ESC       quit
"""

import os
import math
import random
import sys

import pygame
import numpy as np

# ------------------------------------------------------------------ config
CELL = 8                      # voxel size in px
W, H = 1280, 800
COLS, ROWS = W // CELL, H // CELL          # 160 x 100
FPS = 60

# material ids
AIR, SKY, WATER, DIRT, ROCK, CONCRETE, REBAR, BUNKER_AIR = range(8)

# material props: name, colour, hp (damage to destroy), density, colour jitter
MAT = {
    AIR:       ("air",        (0, 0, 0),       0.0, 0.0),
    SKY:       ("sky",        (135, 206, 235), 0.0, 0.0),
    WATER:     ("water",      (38, 110, 190),  6.0, 1.0),
    DIRT:      ("dirt",       (121, 85, 52),   18.0, 1.0),
    ROCK:      ("rock",       (96, 92, 88),    55.0, 1.0),
    CONCRETE:  ("concrete",   (168, 168, 160), 120.0, 1.0),
    REBAR:     ("rebar",      (60, 58, 62),    160.0, 1.0),
    BUNKER_AIR:("void",       (24, 24, 28),    0.0, 0.0),
}

# ------------------------------------------------------------------ bombs
# name, fuse(depth cells after surface contact, -1 = impact),
# blast radius (cells), jet depth (cells), kinetic speed, colour
BOMBS = {
    "HE": dict(
        label="HE — High Explosive", color=(255, 120, 40),
        fuse=-1, yield_=95.0, radius=7, jet=0, drag_water=0.55,
        jet_depth=0, smoke=40, fire=0, desc="Detonates on impact. Huge crater, shatters concrete if close."),
    "AT": dict(
        label="AT — Anti-Tank HEAT", color=(255, 200, 60),
        fuse=-1, yield_=60.0, radius=5, jet=14, drag_water=0.75,
        jet_depth=26, smoke=20, fire=0, desc="Shaped charge: molten copper jet drills through layers, then HE burst."),
    "GPP": dict(
        label="GPP — Ground Penetrating", color=(200, 220, 255),
        fuse=6, yield_=110.0, radius=8, jet=20, drag_water=0.35,
        jet_depth=0, smoke=30, fire=0, desc="Armored penetrator. Plunges through water/dirt/rock, detonates deep."),
    "THERMO": dict(
        label="Thermobaric Fuel-Air", color=(255, 80, 180),
        fuse=2, yield_=45.0, radius=13, drag_water=0.9,
        jet=0, jet_depth=0, smoke=70, fire=25, desc="Fuel-air cloud detonates. Wide low-yield overpressure sweep."),
    "INCEND": dict(
        label="Thermite Incendiary", color=(255, 60, 30),
        fuse=-1, yield_=30.0, radius=4, drag_water=0.85,
        jet=0, jet_depth=0, smoke=50, fire=120, desc="Burns at 2500°C. Chews a hole downward, ignites everything."),
}
BOMB_ORDER = ["HE", "AT", "GPP", "THERMO", "INCEND"]

# ------------------------------------------------------------------ world
class World:
    def __init__(self):
        self.grid = np.zeros((ROWS, COLS), dtype=np.uint8)
        self.hp = np.zeros((ROWS, COLS), dtype=np.float32)
        self.variant = np.zeros((ROWS, COLS), dtype=np.uint8)  # colour jitter
        self.fire = np.zeros((ROWS, COLS), dtype=np.float32)   # burning cells
        self.build()

    def build(self):
        rng = np.random.default_rng(7)
        g = self.grid
        g[:] = AIR
        # sky top 6 rows
        g[:6, :] = SKY
        # water table rows 6..16 with wavy surface
        water_top = 6 + (rng.integers(0, 3, COLS))
        for c in range(COLS):
            g[water_top[c]:17, c] = WATER
        # dirt rows 17..54
        g[17:55, :] = DIRT
        # bedrock 55..rows
        g[55:, :] = ROCK
        # dirt/rock patches for variety
        for _ in range(60):
            cx, cy = rng.integers(0, COLS), rng.integers(17, 70)
            r = rng.integers(2, 6)
            m = ROCK if cy > 45 else DIRT
            self._disc(g, cx, cy, r, m)
        # ---- bunker: buried in bedrock, rows 62..84, cols 30..130
        bx0, bx1, by0, by1 = 30, 130, 62, 84
        g[by0:by1, bx0:bx1] = CONCRETE
        # hollow interior with 2-cell walls
        g[by0+2:by1-2, bx0+2:bx1-2] = BUNKER_AIR
        # inner floor slab + command room partition
        g[by1-5:by1-4, bx0+2:bx1-2] = CONCRETE
        g[by0+2:by1-2, 78:80] = CONCRETE
        g[by0+2:by0+6, 78:80] = BUNKER_AIR  # doorway
        # rebar mesh: sprinkled columns/rows in the shell
        for r in range(by0, by1):
            for c in range(bx0, bx1):
                if g[r, c] == CONCRETE and (r % 4 == 0 or c % 6 == 0):
                    if rng.random() < 0.5:
                        g[r, c] = REBAR
        # ventilation shaft to surface
        g[17:by0, 88:92] = AIR
        # hp + variants
        self.hp[:] = 0
        for mid in MAT:
            mask = g == mid
            self.hp[mask] = MAT[mid][2]
        self.variant[:] = rng.integers(0, 40, (ROWS, COLS), dtype=np.uint8)

    def _disc(self, arr, cx, cy, r, val):
        yy, xx = np.ogrid[:arr.shape[0], :arr.shape[1]]
        arr[((xx - cx) ** 2 + (yy - cy) ** 2) <= r * r] = val

    def set_mat(self, r, c, mid):
        if 0 <= r < ROWS and 0 <= c < COLS:
            self.grid[r, c] = mid
            self.hp[r, c] = MAT[mid][2]

    def mat_at(self, x, y):
        c, r = int(x // CELL), int(y // CELL)
        if 0 <= r < ROWS and 0 <= c < COLS:
            return self.grid[r, c]
        return SKY

# ------------------------------------------------------------------ effects
class Particle:
    __slots__ = ("x", "y", "vx", "vy", "life", "maxlife", "color", "size", "grav")

    def __init__(self, x, y, vx, vy, life, color, size=3, grav=0.0):
        self.x, self.y, self.vx, self.vy = x, y, vx, vy
        self.life = self.maxlife = life
        self.color = color
        self.size = size
        self.grav = grav


class Bomb:
    def __init__(self, kind, x, y, vx=0.0):
        d = BOMBS[kind]
        self.kind = kind
        self.d = d
        self.x, self.y = float(x), float(y)
        self.vx, self.vy = vx, 6.0
        self.depth = 0            # cells penetrated since first solid contact
        self.jet_active = False
        self.jet_left = 0
        self.dead = False

    @property
    def col(self):
        return self.d["color"]

class Detonation:
    def __init__(self, world, kind, x, y, screen):
        d = BOMBS[kind]
        self.frames = 14
        self.x, self.y = x, y
        self.radius = d["radius"] * CELL
        self.kind = kind
        self.rings = []
        # shockwave rings
        for i in range(3):
            self.rings.append((0.0, i))

    def update(self):
        self.frames -= 1
        self.rings = [(r + 2.4, i) for r, i in self.rings if r + 2.4 < self.radius * 1.6]
        return self.frames > 0

    def draw(self, s):
        prog = 1.0 - self.frames / 14.0
        base = BOMBS[self.kind]["color"]
        for r, i in self.rings:
            rr = max(1, int(r - i * 6))
            alpha = max(0, 255 - int(r * 1.2))
            if alpha <= 0:
                continue
            surf = pygame.Surface((rr * 2 + 4, rr * 2 + 4), pygame.SRCALPHA)
            pygame.draw.circle(surf, (*base, alpha), (rr + 2, rr + 2), rr, 2)
            s.blit(surf, (self.x - rr - 2, self.y - rr - 2))
        # flash core
        if self.frames > 10:
            rr = int(self.radius * (1.0 - (self.frames - 10) / 4))
            surf = pygame.Surface((rr * 2, rr * 2), pygame.SRCALPHA)
            pygame.draw.circle(surf, (255, 240, 200, 200), (rr, rr), rr)
            s.blit(surf, (self.x - rr, self.y - rr))


# ------------------------------------------------------------------ simulation
class Sim:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("BUNKER SIEGE — voxel penetration sim")
        self.screen = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 20)
        self.big = pygame.font.Font(None, 28)
        self.reset()

    def reset(self):
        self.world = World()
        self.bombs = []
        self.particles = []
        self.dets = []
        self.sel = "HE"
        self.paused = False
        self.grav_dust = True
        self.stats = {"drops": 0, "max_depth_row": 0}
        self.log = []
        self.render_cache = None
        self.build_static()

    def build_static(self):
        """Pre-render terrain into a surface; rebuilt when voxels change."""
        w = self.world
        arr = np.zeros((ROWS, COLS, 3), dtype=np.uint8)
        for mid in MAT:
            mask = w.grid == mid
            if not mask.any():
                continue
            col = np.array(MAT[mid][1], dtype=np.uint8)
            jit = (w.variant[mask][:, None].astype(np.int16) - 20) // 2
            arr[mask] = np.clip(col.astype(np.int16) + jit, 0, 255).astype(np.uint8)
        # damage cracks: darken by hp loss
        for mid in (DIRT, ROCK, CONCRETE, REBAR):
            mask = (w.grid == mid) & (w.hp < MAT[mid][2])
            if mask.any():
                frac = np.clip(w.hp[mask] / max(MAT[mid][2], 1), 0, 1)
                arr[mask] = (arr[mask] * (0.45 + 0.55 * frac)[:, None]).astype(np.uint8)
        img = pygame.surfarray.make_surface(arr)
        self.terrain = pygame.transform.scale(img, (W, H))

    def dirty(self):
        self.build_static()

    # ---------------------------------------------------------- physics
    def step_bomb(self, b):
        d = b.d
        x, y = b.x, b.y
        # move in small steps for tunneling-free collision
        steps = max(1, int(abs(b.vy) // (CELL * 0.7)) + 1)
        for _ in range(steps):
            b.y += b.vy / steps
            b.x += b.vx / steps
            r = int(b.y // CELL)
            c = int(b.x // CELL)
            if r >= ROWS:
                self.explode(b.kind, b.x, H - CELL)
                b.dead = True
                return
            if r < 0:
                continue
            m = self.world.grid[r, c]
            if m in (AIR, SKY):
                continue
            # first contact
            if b.depth == 0 and m not in (WATER, AIR, SKY):
                b.depth = 1
                self.log_msg(f"{b.kind} breached surface in {MAT[m][0]}")
            solid = m not in (WATER, AIR, SKY)
            # water drag
            if m == WATER:
                b.vy *= d["drag_water"] ** (1.0 / steps)
                b.vx *= 0.9
                self.splash(b.x, b.y)
            # shaped-charge jet: burns through solids
            if b.kind == "AT" and solid and not b.jet_active and b.depth >= 1:
                b.jet_active = True
                b.jet_left = d["jet_depth"]
            if b.jet_active and solid:
                b.jet_left -= 1
                b.vy = max(b.vy, 9.0)   # jet keeps it moving
                self.jet_cut(r, c)
                if random.random() < 0.7:
                    self.spawn_particle(b.x, b.y, random.uniform(-1, 1),
                                        random.uniform(-4, 0), 20, (255, 180, 60), 2)
                if b.jet_left <= 0:
                    b.jet_active = False
                    self.explode(b.kind, b.x, b.y)
                    b.dead = True
                    return
            elif solid and b.kind == "GPP":
                # kinetic penetrator: plow, damaging material as it goes
                b.vy *= 0.985
                self.plow_damage(r, c, dmg=14)
                if b.vy < 4.5 and b.depth > 3:
                    # ran out of momentum -> fuse
                    self.explode(b.kind, b.x, b.y)
                    b.dead = True
                    return
            elif solid:
                # other bombs stop/detonate on contact
                if b.kind == "THERMO":
                    if b.depth >= d["fuse"]:
                        self.explode(b.kind, b.x, b.y)
                        b.dead = True
                        return
                else:
                    self.explode(b.kind, b.x, b.y)
                    b.dead = True
                    return

    def jet_cut(self, r, c):
        """AT jet: melt a narrow channel."""
        w = self.world
        for dc in (-1, 0, 1):
            cc = c + dc
            if 0 <= cc < COLS:
                if w.grid[r, cc] not in (AIR, SKY, WATER):
                    w.hp[r, cc] -= 40
                    if w.hp[r, cc] <= 0:
                        w.set_mat(r, cc, AIR)
        w.hp[r, c] -= 80
        if w.hp[r, c] <= 0:
            w.set_mat(r, c, AIR)

    def plow_damage(self, r, c, dmg):
        w = self.world
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    m = w.grid[rr, cc]
                    if m not in (AIR, SKY, WATER):
                        w.hp[rr, cc] -= dmg * (1.0 if (dr == 0 and dc == 0) else 0.4)
                        if w.hp[rr, cc] <= 0:
                            w.set_mat(rr, cc, AIR)

    def splash(self, x, y):
        if random.random() < 0.4:
            self.spawn_particle(x, y, random.uniform(-3, 3),
                                random.uniform(-5, -1), 25, (150, 200, 255), 2, grav=0.25)

    def spawn_particle(self, x, y, vx, vy, life, color, size=3, grav=0.0):
        self.particles.append(Particle(x, y, vx, vy, life, color, size, grav))

    def explode(self, kind, x, y):
        d = BOMBS[kind]
        w = self.world
        cr, cc = int(y // CELL), int(x // CELL)
        R = d["radius"]
        yld = d["yield_"]
        self.dets.append(Detonation(w, kind, x, y, self.screen))
        self.stats["drops"] += 0  # counted at drop
        # carve + damage
        for r in range(max(0, cr - R), min(ROWS, cr + R + 1)):
            for c in range(max(0, cc - R), min(COLS, cc + R + 1)):
                dist = math.hypot(r - cr, c - cc)
                if dist > R:
                    continue
                m = w.grid[r, c]
                if m in (AIR, SKY):
                    if kind == "THERMO" and dist < R * 0.8:
                        w.fire[r, c] = max(w.fire[r, c], 40)
                    continue
                fall = yld * (1.0 - dist / R) ** 1.4
                w.hp[r, c] -= fall
                if w.hp[r, c] <= 0:
                    w.set_mat(r, c, AIR)
                elif kind == "INCEND":
                    w.fire[r, c] = max(w.fire[r, c], d["fire"] * (1 - dist / R))
        # thermobaric: fireball spreads through voids, overpressure
        if kind == "THERMO":
            for r in range(max(0, cr - R), min(ROWS, cr + R + 1)):
                for c in range(max(0, cc - R), min(COLS, cc + R + 1)):
                    if w.grid[r, c] in (AIR, SKY, BUNKER_AIR):
                        w.fire[r, c] = max(w.fire[r, c], d["fire"] * 0.8)
                    else:
                        w.hp[r, c] -= 25 * (1 - math.hypot(r - cr, c - cc) / R)
                        if w.hp[r, c] <= 0:
                            w.set_mat(r, c, AIR)
        # incendiary drips downward
        if kind == "INCEND":
            for c in range(max(0, cc - 3), min(COLS, cc + 4)):
                for r in range(cr, min(ROWS, cr + 12)):
                    if w.grid[r, c] in (AIR, BUNKER_AIR):
                        w.fire[r, c] = max(w.fire[r, c], d["fire"])
        # particles
        n = d["smoke"]
        for _ in range(n):
            a = random.uniform(0, 2 * math.pi)
            sp = random.uniform(1, 6)
            col = random.choice([(255, 200, 80), (255, 120, 40), (90, 90, 90), (60, 60, 60)])
            self.spawn_particle(x, y, math.cos(a) * sp, math.sin(a) * sp - 1,
                                random.randint(20, 50), col, random.randint(2, 5),
                                grav=-0.02)
        for _ in range(30):
            a = random.uniform(0, 2 * math.pi)
            sp = random.uniform(2, 9)
            self.spawn_particle(x, y, math.cos(a) * sp, math.sin(a) * sp,
                                random.randint(15, 40), (140, 100, 70), 3, grav=0.3)
        self.dirty()
        # bunker kill check
        self.check_bunker()

    def check_bunker(self):
        w = self.world
        interior = (w.grid[64:82, 32:128] == AIR) | (w.grid[64:82, 32:128] == BUNKER_AIR)
        open_frac = interior.mean()
        if open_frac > 0.55 and getattr(self, "_bunker_msg", False) is False:
            self._bunker_msg = True
            self.log_msg("!! BREACH — direct exposure of bunker interior")

    def log_msg(self, s):
        self.log.append(s)
        self.log = self.log[-6:]

    # ---------------------------------------------------------- render
    def draw_hud(self):
        s = self.screen
        # bomb selector
        x = 10
        for i, k in enumerate(BOMB_ORDER):
            d = BOMBS[k]
            rect = pygame.Rect(x, 10, 150, 44)
            pygame.draw.rect(s, (20, 22, 28), rect, border_radius=6)
            if k == self.sel:
                pygame.draw.rect(s, d["color"], rect, 2, border_radius=6)
            pygame.draw.rect(s, d["color"], (x + 10, 22, 20, 20), border_radius=3)
            t = self.font.render(f"{i+1} {k}", True, (230, 230, 230))
            s.blit(t, (x + 38, 16))
            t2 = self.font.render(d["label"].split("—")[0].strip()[:16], True, (160, 160, 160))
            s.blit(t2, (x + 38, 34))
            x += 158
        # selected description
        desc = self.font.render(BOMBS[self.sel]["desc"], True, (255, 220, 120))
        s.blit(desc, (10, 62))
        # status
        st = self.font.render(
            f"bombs dropped: {self.stats['drops']}   fps: {int(self.clock.get_fps())}"
            + ("   [PAUSED]" if self.paused else ""), True, (200, 200, 200))
        s.blit(st, (W - 420, 14))
        # event log
        for i, line in enumerate(reversed(self.log)):
            t = self.font.render(line, True, (180, 255, 180))
            s.blit(t, (10, H - 24 - i * 18))
        # depth ruler
        for r in range(6, ROWS, 10):
            t = self.font.render(f"{(r - 6) * 2}m", True, (255, 255, 255))
            s.blit(t, (W - 46, r * CELL - 8))
            pygame.draw.line(s, (255, 255, 255), (W - 60, r * CELL), (W - 50, r * CELL), 1)

    def draw_particles(self):
        for p in self.particles:
            f = p.life / p.maxlife
            col = tuple(int(c * f) for c in p.color)
            pygame.draw.circle(self.screen, col, (int(p.x), int(p.y)), p.size)

    def draw_fire(self):
        w = self.world
        burning = np.argwhere(w.fire > 1)
        for r, c in burning:
            f = min(1.0, w.fire[r, c] / 60)
            col = (255, int(120 + 100 * f), int(40 * f))
            pygame.draw.rect(self.screen, col,
                             (c * CELL, r * CELL, CELL, CELL))

    def frame(self):
        s = self.screen
        w = self.world

        # --- input
        mx, my = pygame.mouse.get_pos()
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return False
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return False
                if e.key == pygame.K_r:
                    self.reset()
                if e.key == pygame.K_p:
                    self.paused = not self.paused
                if e.key == pygame.K_g:
                    self.grav_dust = not self.grav_dust
                if e.key == pygame.K_c:
                    self.particles.clear()
                if pygame.K_1 <= e.key <= pygame.K_5:
                    self.sel = BOMB_ORDER[e.key - pygame.K_1]
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                self.drop(mx, my)

        keys = pygame.key.get_pressed()
        if keys[pygame.K_SPACE] and not getattr(self, "_sp_held", False):
            self.drop(mx, my)
            self._sp_held = True
        if not keys[pygame.K_SPACE]:
            self._sp_held = False

        # --- sim
        if not self.paused:
            for b in self.bombs:
                if not b.dead:
                    b.vy += 0.35
                    self.step_bomb(b)
            self.bombs = [b for b in self.bombs if not b.dead]

            # particles
            for p in self.particles:
                p.x += p.vx
                p.y += p.vy
                p.vy += p.grav
                p.life -= 1
            self.particles = [p for p in self.particles if p.life > 0 and p.y < H + 20]

            # fire spread + burn
            if random.random() < 0.5:
                burning = np.argwhere(w.fire > 5)
                if len(burning):
                    for _ in range(min(12, len(burning))):
                        r, c = burning[random.randrange(len(burning))]
                        w.fire[r, c] -= 0.6
                        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                            rr, cc = r + dr, c + dc
                            if 0 <= rr < ROWS and 0 <= cc < COLS and w.fire[rr, cc] < 5:
                                if w.grid[rr, cc] not in (AIR, SKY, WATER):
                                    w.fire[rr, cc] = 30
                                elif random.random() < 0.3:
                                    w.fire[rr, cc] = 25
            # burning voxels consume material slowly
            burning = np.argwhere(w.fire > 20)
            for r, c in burning[::3]:
                if w.grid[r, c] not in (AIR, SKY, WATER):
                    w.hp[r, c] -= 2.0
                    if w.hp[r, c] <= 0:
                        w.set_mat(r, c, AIR)
                        w.fire[r, c] = min(w.fire[r, c], 40)
            if len(burning):
                self.dirty()

            self.dets = [d for d in self.dets if d.update()]

        # --- draw
        s.fill((10, 12, 16))
        s.blit(self.terrain, (0, 0))
        self.draw_fire()
        for d in self.dets:
            d.draw(s)
        self.draw_particles()
        for b in self.bombs:
            pygame.draw.rect(s, b.col, (int(b.x) - 4, int(b.y) - 10, 8, 18), border_radius=3)
            pygame.draw.rect(s, (40, 40, 40), (int(b.x) - 4, int(b.y) - 10, 8, 5), border_radius=2)
            if b.jet_active:
                pygame.draw.line(s, (255, 220, 120), (int(b.x), int(b.y)),
                                 (int(b.x), int(b.y) + 14), 3)
        # aim marker
        pygame.draw.circle(s, BOMBS[self.sel]["color"], (int(mx), int(my)), 8, 1)
        pygame.draw.line(s, (255, 255, 255), (int(mx), 0), (int(mx), my - 10), 1)
        self.draw_hud()
        pygame.display.flip()
        self.clock.tick(FPS)
        return True

    def drop(self, x, y):
        b = Bomb(self.sel, x, max(y, CELL))
        self.bombs.append(b)
        self.stats["drops"] += 1
        self._bunker_msg = False
        self.log_msg(f"{self.sel} away from ({int(x // CELL)},{int(y // CELL)})")


def main():
    sim = Sim()
    try:
        while True:
            if not sim.frame():
                break
    except KeyboardInterrupt:
        pass
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()