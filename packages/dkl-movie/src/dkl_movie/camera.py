"""Camera modes, smoothing and keyframes (spec Phase 4, Section 8)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from dkl_movie.config import CameraConfig, Keyframe

NATIVE_W, NATIVE_H = 160, 144


@dataclass
class View:
    cx: float  # world center
    cy: float
    zoom: float  # output px per level px


def clamp_view(view: View, bounds: tuple[int, int, int, int], out_w: int, out_h: int) -> View:
    """Keep the viewport inside the level (rule CA02)."""
    x0, y0, x1, y1 = bounds
    half_w, half_h = out_w / view.zoom / 2, out_h / view.zoom / 2
    cx = (x0 + x1) / 2 if half_w * 2 >= x1 - x0 else min(max(view.cx, x0 + half_w), x1 - half_w)
    cy = (y0 + y1) / 2 if half_h * 2 >= y1 - y0 else min(max(view.cy, y0 + half_h), y1 - half_h)
    return View(cx, cy, view.zoom)


class Camera:
    def __init__(self, config: CameraConfig, bounds, out_w: int, out_h: int, fps: int) -> None:
        self.config = config
        self.bounds = bounds
        self.out_w, self.out_h = out_w, out_h
        self.fps = fps
        x0, _, x1, _ = bounds
        self.min_zoom = out_w / (x1 - x0)  # Z01: full level width
        self.max_zoom = min(out_w / NATIVE_W, out_h / NATIVE_H)  # Z02: native view
        self.keyframes = sorted(config.keyframes, key=lambda k: k.time) or [
            Keyframe(
                time=0,
                mode=config.mode,
                zoom=config.zoom,
                target=config.target,
                center=config.center,
            )
        ]
        self.view: View | None = None
        self.hold_until: float | None = None
        self.hold_view: View | None = None

    def zoom_for(self, keyframe: Keyframe, group_span: tuple[float, float] | None) -> float:
        if keyframe.mode == "full":
            return self.min_zoom
        if keyframe.mode == "group" and group_span:
            span_x, span_y = group_span
            fit = min(self.out_w / max(span_x + 120, 1), self.out_h / max(span_y + 100, 1))
            return min(max(fit, self.min_zoom), self.max_zoom)
        zoom = keyframe.zoom if keyframe.zoom is not None else self.config.zoom
        return min(max(zoom, self.min_zoom), self.max_zoom)  # Z03

    def goal(
        self,
        keyframe: Keyframe,
        positions: dict[int, tuple[float, float]],
        leader: int | None,
        time: float,
    ) -> View:
        x0, y0, x1, y1 = self.bounds
        span = None
        if positions:
            xs = [p[0] for p in positions.values()]
            ys = [p[1] for p in positions.values()]
            span = (max(xs) - min(xs), max(ys) - min(ys))
        zoom = self.zoom_for(keyframe, span)
        if keyframe.mode == "full":
            return View((x0 + x1) / 2, (y0 + y1) / 2, zoom)
        if keyframe.mode == "fixed":
            cx, cy = keyframe.center or ((x0 + x1) / 2, (y0 + y1) / 2)
            return View(cx, cy, zoom)
        if keyframe.mode == "group" and positions:
            xs = [p[0] for p in positions.values()]
            ys = [p[1] for p in positions.values()]
            return View((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, zoom)
        target = keyframe.target if keyframe.mode == "follow" else leader
        if target in positions:
            self.hold_until, self.hold_view = None, None
            x, y = positions[target]  # type: ignore[index]
            return View(x, y - 16, zoom)
        # The target is gone (dead or finished): hold, then follow the leader (rule CA03).
        if self.view is not None and self.hold_until is None:
            self.hold_until, self.hold_view = time + 1.0, self.view
        if self.hold_view is not None and (
            self.config.on_target_death == "hold" or time < (self.hold_until or 0)
        ):
            return self.hold_view
        if leader is not None and leader in positions:
            x, y = positions[leader]
            return View(x, y - 16, zoom)
        return self.view or View((x0 + x1) / 2, (y0 + y1) / 2, zoom)

    def update(
        self, time: float, positions: dict[int, tuple[float, float]], leader: int | None
    ) -> View:
        index = max(i for i, k in enumerate(self.keyframes) if k.time <= time or i == 0)
        current = self.goal(self.keyframes[index], positions, leader, time)
        if index > 0:
            since = time - self.keyframes[index].time
            if since < self.config.transition:  # smooth change between keyframes (CA04)
                previous = self.goal(self.keyframes[index - 1], positions, leader, time)
                t = 0.5 - 0.5 * math.cos(math.pi * since / self.config.transition)
                log_zoom = (1 - t) * math.log(previous.zoom) + t * math.log(current.zoom)
                current = View(
                    previous.cx + t * (current.cx - previous.cx),
                    previous.cy + t * (current.cy - previous.cy),
                    math.exp(log_zoom),
                )
        goal = clamp_view(current, self.bounds, self.out_w, self.out_h)
        if self.view is None or self.config.smoothing <= 0:
            self.view = goal
        else:  # exponential smoothing (rule CA01)
            a = 1 - math.exp(-1 / (self.fps * self.config.smoothing))
            self.view = View(
                self.view.cx + a * (goal.cx - self.view.cx),
                self.view.cy + a * (goal.cy - self.view.cy),
                self.view.zoom + a * (goal.zoom - self.view.zoom),
            )
        self.view = clamp_view(self.view, self.bounds, self.out_w, self.out_h)
        return self.view
