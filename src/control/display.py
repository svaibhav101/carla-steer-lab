#!/usr/bin/env python3
"""Pygame display: RGB camera feed + HUD overlay."""

from __future__ import annotations

import weakref

import numpy as np
import pygame


CTRL_COLORS = {
    "Pure Pursuit": (100, 220, 255),
    "Stanley": (100, 255, 160),
    "LQR": (255, 200, 80),
    "MPC": (255, 120, 120),
}

_BG = (0, 0, 0, 180)
_WHITE = (255, 255, 255)
_GREY = (180, 180, 180)


class _Camera:
    def __init__(
        self,
        world,
        vehicle,
        width: int,
        height: int,
        camera_x: float,
        camera_z: float,
        camera_pitch: float,
    ):
        import carla

        self.surface = None
        self._actor = None

        bp = world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(width))
        bp.set_attribute("image_size_y", str(height))
        bp.set_attribute("fov", "90")

        transform = carla.Transform(
            carla.Location(x=camera_x, z=camera_z), carla.Rotation(pitch=camera_pitch)
        )
        self._actor = world.spawn_actor(bp, transform, attach_to=vehicle)
        weak = weakref.ref(self)
        self._actor.listen(lambda img: _Camera._on_image(weak, img))

    @staticmethod
    def _on_image(weak, image):
        self = weak()
        if self is None:
            return
        arr = np.frombuffer(image.raw_data, dtype=np.uint8)
        arr = arr.reshape((image.height, image.width, 4))[:, :, :3][:, :, ::-1]
        self.surface = pygame.surfarray.make_surface(arr.swapaxes(0, 1))

    def render(self, display):
        if self.surface is not None:
            display.blit(self.surface, (0, 0))

    def destroy(self):
        if self._actor and self._actor.is_alive:
            self._actor.stop()
            self._actor.destroy()
        self._actor = None


class _HUD:
    _PANEL_W, _PANEL_H = 300, 175

    def __init__(self, width: int, height: int):
        self.width, self.height = width, height
        pygame.font.init()
        self._f = pygame.font.SysFont("monospace", 17)
        self._f_title = pygame.font.SysFont("monospace", 20, bold=True)
        self._d: dict = {}

    def update(self, **kw):
        self._d = kw

    def render(self, surface):
        d = self._d
        name = d.get("controller_name", "")
        col = CTRL_COLORS.get(name, _WHITE)

        panel = pygame.Surface((self._PANEL_W, self._PANEL_H), pygame.SRCALPHA)
        panel.fill(_BG)
        surface.blit(panel, (10, 10))

        lines = [
            (f"[ {name} ]", self._f_title, col),
            (
                f"Speed   : {d.get('speed', 0) * 3.6:5.1f} km/h",
                self._f,
                (100, 220, 255),
            ),
            (f"Steer   : {np.degrees(d.get('steering', 0)):+6.1f}°", self._f, _WHITE),
            (f"Throttle: {d.get('throttle', 0):.2f}", self._f, (160, 255, 160)),
            (f"CTE     : {d.get('cte', 0):+6.3f} m", self._f, (180, 180, 255)),
            (
                f"Heading : {np.degrees(d.get('head_err', 0)):+6.1f}°",
                self._f,
                (180, 180, 255),
            ),
        ]

        y = 14
        for text, font, color in lines:
            s = font.render(text, True, color)
            surface.blit(s, (18, y))
            y += s.get_height() + 4

        hint = "1:PP  2:Stanley  3:LQR  4:MPC  Q:HUD  ESC:Quit"
        hs = self._f.render(hint, True, _WHITE)
        hx = self.width // 2 - hs.get_width() // 2
        hy = self.height - 30
        bar = pygame.Surface(
            (hs.get_width() + 20, hs.get_height() + 8), pygame.SRCALPHA
        )
        bar.fill((0, 0, 0, 180))
        surface.blit(bar, (hx - 10, hy - 4))
        surface.blit(hs, (hx, hy))


class PygameDisplay:
    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        title: str = "CARLA Lateral Control Lab",
    ):
        pygame.init()
        self._surface = pygame.display.set_mode((width, height))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.width = width
        self.height = height
        self.show_hud = True
        self.running = True

        self._camera: _Camera | None = None
        self._hud = _HUD(width, height)

        self.controller_switch: str | None = None

    _KEY_TO_CTRL = {
        pygame.K_1: "pure_pursuit",
        pygame.K_2: "stanley",
        pygame.K_3: "lqr",
        pygame.K_4: "mpc",
    }

    def setup_camera(
        self,
        world,
        vehicle,
        camera_x: float = -8.0,
        camera_z: float = 4.0,
        camera_pitch: float = -15.0,
    ):
        if self._camera is not None:
            self._camera.destroy()
        self._camera = _Camera(
            world, vehicle, self.width, self.height, camera_x, camera_z, camera_pitch
        )

    def process_events(self) -> bool:
        self.controller_switch = None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_ESCAPE:
                    self.running = False
                elif k == pygame.K_q:
                    self.show_hud = not self.show_hud
                elif k in self._KEY_TO_CTRL:
                    self.controller_switch = self._KEY_TO_CTRL[k]

        return self.running

    def update_hud(self, **kw):
        self._hud.update(**kw)

    def render(self, fps: int = 60):
        if self._camera is not None:
            self._camera.render(self._surface)
        else:
            self._surface.fill((15, 15, 20))

        if self.show_hud:
            self._hud.render(self._surface)

        pygame.display.flip()
        self.clock.tick(fps)

    def destroy(self):
        if self._camera is not None:
            self._camera.destroy()
        pygame.quit()
