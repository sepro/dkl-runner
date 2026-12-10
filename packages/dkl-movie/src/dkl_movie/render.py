"""MP4 renderer (spec Phase 4, Section 13).

Usage: uv run dkl-render-movie configs/movie/example.yaml
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from dkl_movie.camera import Camera, View
from dkl_movie.config import MovieConfig
from dkl_movie.data import (
    DMG_GRAY,
    DMG_GREEN,
    Background,
    Run,
    Scene,
    SceneObjects,
    data_root,
    load_runs,
    load_scene,
    load_sprites,
)
from dkl_movie.draw import (
    STOP_COLORS,
    category_legend,
    colorbar,
    colormap_rgb,
    font,
    ghost_image,
    hex_rgb,
    text_box,
)
from dkl_movie.standings import Standings

EMU_FPS = 60
# Readable on the full-brightness (white) background as well as on the dark parts.
BONUS_COLORS = {0: "#8e24aa", 1: "#1e88e5", 2: "#fb8c00", 3: "#e53935"}
UNFINISHED_COLOR = "#9e9e9e"  # finish-time colouring: runs that did not finish
GROUP_GAP_FRAMES = 45  # pause between generations in a progression (emulator frames)


@dataclass
class GhostState:
    x: float
    y: float
    sprite_id: int
    dx: int
    dy: int


def ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


class MovieRenderer:
    def __init__(
        self,
        config: MovieConfig,
        runs: list[Run] | None = None,
        background: Background | None = None,
        sprites: dict[int, np.ndarray] | None = None,
        objects: SceneObjects | None = None,
    ) -> None:
        self.config = config
        # Enemies, barrels and platforms around one run (dkl-ppo-race-scene), drawn under the
        # Kongs. Scaled images are cached per (image, scale).
        self.objects = objects
        self._object_images: dict[tuple[int, int], Image.Image] = {}
        root = data_root(config.data)
        self.runs = runs if runs is not None else load_runs(config.data, config.selection)
        if not self.runs:
            raise ValueError("no runs selected")
        # With panels (Phase 5), the scene is the main map plus the bonus rooms below it.
        scene = (
            Scene(background, config.data.map_id) if background else load_scene(root, config.data)
        )
        self.scene = scene
        self.background = scene.background
        self.sprites = sprites if sprites is not None else load_sprites(root)
        self.bg_image = Image.fromarray(
            scene.rgb(config.color.background_palette, config.color.background_brightness)
        )
        out = config.output
        self.camera = Camera(
            config.camera, self.background.world_bounds, out.width, out.height, out.fps
        )
        self._schedule()
        self._colors()
        self.font_size = max(12, out.height // 40)
        self.standings = Standings(self.runs) if config.overlays.standings else None

    # --- timing ----------------------------------------------------------------------------

    def _schedule(self) -> None:
        cfg = self.config
        death = int(cfg.overlays.death_marker_seconds * EMU_FPS)
        if cfg.movie.type == "progression":
            groups: dict[int | None, list[Run]] = {}
            for run in self.runs:
                groups.setdefault(run.generation, []).append(run)
            offset, self.groups = 0, []
            for generation in sorted(groups, key=lambda g: (g is None, g)):
                members = groups[generation]
                length = max(r.last_frame for r in members) + death
                if cfg.movie.seconds_per_group:
                    length = min(length, int(cfg.movie.seconds_per_group * EMU_FPS))
                for run in members:
                    run.start_offset = offset
                self.groups.append((offset, offset + length, generation, members))
                offset += length + GROUP_GAP_FRAMES
            self.total_frames = offset
        else:
            self.groups = [(0, max(r.last_frame for r in self.runs) + death, None, self.runs)]
            self.total_frames = self.groups[0][1]
        if cfg.output.max_seconds:
            limit = int(cfg.output.max_seconds * cfg.output.speed * EMU_FPS)
            self.total_frames = min(self.total_frames, limit)

    # --- colors ----------------------------------------------------------------------------

    def _colors(self) -> None:
        color = self.config.color
        self.legend_items: list[tuple[str, str]] = []
        self.range: tuple[float, float] | None = None
        if color.attribute == "single":
            self.color_of = {r.key: hex_rgb(color.single_color) for r in self.runs}
            return
        if color.attribute == "bonus_mask":  # Phase 5: which bonus rooms the run went through
            names = {0: "no bonus room", 1: "bonus room 1", 2: "bonus room 2", 3: "both rooms"}
            self.color_of = {
                r.key: hex_rgb(BONUS_COLORS.get(int(r.attributes.get("bonus_mask") or 0), "#fff"))
                for r in self.runs
            }
            present = sorted({int(r.attributes.get("bonus_mask") or 0) for r in self.runs})
            self.legend_items = [(BONUS_COLORS[m], names[m]) for m in present if m in names]
            return
        if color.attribute == "stop":
            self.color_of = {
                r.key: hex_rgb(STOP_COLORS.get(str(r.stop), "#ffffff")) for r in self.runs
            }
            labels = {
                "S05": "finished",
                "S03": "hit",
                "S04": "pit",
                "S06": "no progress",
                "S08": "bonus",
                "S01": "hit (partner)",
            }
            present = sorted({str(r.stop) for r in self.runs})
            self.legend_items = [(STOP_COLORS.get(s, "#fff"), labels.get(s, s)) for s in present]
            return
        if color.attribute == "finish_seconds":
            # Runs that did not finish have no time: grey, and kept out of the colour range (as
            # 0 they were the "fastest" and shown green).
            unfinished = {r.key for r in self.runs if r.attributes.get("finish_seconds") is None}
        else:
            unfinished = set()
        values = {
            r.key: float(r.attributes.get(color.attribute) or 0)
            for r in self.runs
            if r.key not in unfinished
        }
        if values:
            lo, hi = color.value_range or (min(values.values()), max(values.values()))
        else:
            lo, hi = 0.0, 1.0
        if hi <= lo:
            hi = lo + 1
        self.range = (lo, hi)
        self.color_of = {
            k: colormap_rgb(color.colormap, (v - lo) / (hi - lo)) for k, v in values.items()
        }
        for key in unfinished:
            self.color_of[key] = hex_rgb(UNFINISHED_COLOR)
        if unfinished:
            self.legend_items = [(UNFINISHED_COLOR, "did not finish")]

    # --- run state -------------------------------------------------------------------------

    @staticmethod
    def state_at(run: Run, frame: float) -> GhostState | None:
        """Interpolated position (linear) and the sprite of the last replay row (Section 10)."""
        local = frame - run.start_offset
        if local < 0 or local > run.last_frame:
            return None
        i = int(np.searchsorted(run.frames, local, side="right") - 1)
        i = max(0, min(i, len(run.frames) - 1))
        x, y = float(run.x[i]), float(run.y[i])
        same_map = run.map_ids is None or (
            i + 1 < len(run.frames) and run.map_ids[i] == run.map_ids[i + 1]
        )
        if i + 1 < len(run.frames) and same_map:  # no slide between the map and a panel
            span = run.frames[i + 1] - run.frames[i]
            t = (local - run.frames[i]) / span if span else 0.0
            x += t * (run.x[i + 1] - run.x[i])
            y += t * (run.y[i + 1] - run.y[i])
        sprite = int(run.sprite_id[i]) or int(run.sprite_id[min(i + 1, len(run.frames) - 1)])
        return GhostState(x, y, sprite, int(run.sprite_dx[i]), int(run.sprite_dy[i]))

    # --- drawing ---------------------------------------------------------------------------

    def _panels(
        self, view: View
    ) -> list[tuple[View, tuple[int, int, int, int], tuple[float, float]]]:
        """Viewports, their output rectangles and the world X range each one owns.

        Full mode can wrap the level into rows. A ghost is drawn only in the row that owns its
        X position; otherwise it would also show at the edge of the next row.
        """
        everything = (float("-inf"), float("inf"))
        out = self.config.output
        rows = self.config.camera.wrap_rows
        if self.config.camera.mode != "full" or rows <= 1:
            return [(view, (0, 0, out.width, out.height), everything)]
        x0, y0, x1, y1 = self.background.world_bounds
        bounds = [x0 + (x1 - x0) * r / rows for r in range(rows + 1)]
        # A bonus-room panel must not be cut between two rows (it would show in both):
        # move a split that falls inside a panel to the panel's left edge.
        for i in range(1, rows):
            for px0, _, px1, _ in (p.rect for p in self.scene.panels):
                if px0 < bounds[i] < px1:
                    bounds[i] = px0 - 16
        widest = max(b - a for a, b in zip(bounds, bounds[1:], strict=False))
        zoom = min(out.width / widest, out.height / (rows * (y1 - y0)))
        panel_h = int((y1 - y0) * zoom)
        top = (out.height - rows * panel_h) // 2
        panels = []
        for r in range(rows):
            left, right = bounds[r], bounds[r + 1]
            # Each row shows only its own segment (left aligned), so nothing is drawn twice.
            width = int((right - left) * zoom)
            panels.append(
                (
                    View((left + right) / 2, (y0 + y1) / 2, zoom),
                    (0, top + r * panel_h, width, top + (r + 1) * panel_h),
                    (left, right),
                )
            )
        return panels

    def _world_to_panel(self, view: View, rect, wx: float, wy: float) -> tuple[float, float]:
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        return (left + (wx - view.cx) * view.zoom + w / 2, top + (wy - view.cy) * view.zoom + h / 2)

    def _draw_background(self, frame: Image.Image, view: View, rect) -> None:
        left, top, right, bottom = rect
        w, h = right - left, bottom - top
        ox, oy = self.background.origin
        bx0 = view.cx - w / view.zoom / 2 - ox
        by0 = view.cy - h / view.zoom / 2 - oy
        bx1, by1 = bx0 + w / view.zoom, by0 + h / view.zoom
        # The viewport can be larger than the level (full mode on a wide screen): crop only
        # the part inside the image and paste it at the matching offset.
        ix0, iy0 = max(0.0, bx0), max(0.0, by0)
        ix1, iy1 = min(float(self.bg_image.width), bx1), min(float(self.bg_image.height), by1)
        if ix1 <= ix0 or iy1 <= iy0:
            return
        dest_x = left + round((ix0 - bx0) * view.zoom)
        dest_y = top + round((iy0 - by0) * view.zoom)
        size = (max(1, round((ix1 - ix0) * view.zoom)), max(1, round((iy1 - iy0) * view.zoom)))
        resample = Image.Resampling.NEAREST if view.zoom >= 1 else Image.Resampling.BOX  # Z04/Z05
        frame.paste(
            self.bg_image.resize(size, resample, box=(ix0, iy0, ix1, iy1)), (dest_x, dest_y)
        )

    def _draw_ghost(
        self,
        layer: Image.Image,
        view: View,
        rect,
        run: Run,
        state: GhostState,
        alpha: int,
        original: bool = False,
    ) -> None:
        color = self.color_of[run.key]
        image = self.sprites.get(state.sprite_id)
        draw = ImageDraw.Draw(layer)
        if image is None or view.zoom < 1:
            # Too small (or no sprite): a colored dot, at least 4 x 4 output px (rule Z05).
            px, py = self._world_to_panel(view, rect, state.x, state.y - 12)
            # No sprite also happens at high zoom (screen fades at a map change): keep it small.
            radius = max(2, int(10 * min(view.zoom, 0.8)))
            draw.ellipse(
                (px - radius, py - radius, px + radius, py + radius),
                fill=color + (alpha,),
                outline=(0, 0, 0, alpha),
            )
            return
        scale = max(1, round(view.zoom))
        px, py = self._world_to_panel(view, rect, state.x + state.dx, state.y + state.dy)
        bg_lum = 0.5
        outline = (0, 0, 0) if bg_lum > 0.35 else (255, 255, 255)
        fill = (230, 230, 230) if original else color
        ghost = ghost_image(image.tobytes(), image.shape, fill, scale, outline, alpha)
        layer.alpha_composite(ghost, (int(round(px)) - 1, int(round(py)) - 1))

    def _draw_objects(
        self, layer: Image.Image, view: View, rect, frame_time: float, x_range
    ) -> None:
        objects = self.objects
        if objects is None or view.zoom < 1:
            return
        run = next((r for r in self.runs if r.key == objects.run_key), None)
        if run is None:
            return
        shades = DMG_GREEN if self.config.color.background_palette == "green" else DMG_GRAY
        scale = max(1, round(view.zoom))
        x_lo, x_hi = x_range
        for row in objects.at(frame_time - run.start_offset):
            x, y = float(objects.x[row]), float(objects.y[row])
            if not x_lo <= x < x_hi:
                continue
            key = (int(objects.image_id[row]), scale)
            image = self._object_images.get(key)
            if image is None:
                pixels = objects.images[key[0]]
                rgba = np.zeros((*pixels.shape, 4), np.uint8)
                opaque = pixels > 0
                rgba[opaque, :3] = shades[pixels[opaque] - 1]
                rgba[opaque, 3] = 255
                image = Image.fromarray(rgba).resize(
                    (pixels.shape[1] * scale, pixels.shape[0] * scale), Image.Resampling.NEAREST
                )
                self._object_images[key] = image
            px, py = (int(round(v)) for v in self._world_to_panel(view, rect, x, y))
            # alpha_composite takes no negative offsets: cut the part left of or above the frame.
            left, top = max(0, -px), max(0, -py)
            outside = px >= layer.width or py >= layer.height
            if outside or left >= image.width or top >= image.height:
                continue
            layer.alpha_composite(image, (px + left, py + top), (left, top))

    def _marker(self, layer: Image.Image, view: View, rect, run: Run, age: float, lifetime: float):
        alpha = int(255 * max(0.0, 1 - age / lifetime))
        if alpha <= 0:
            return
        px, py = self._world_to_panel(view, rect, float(run.x[-1]), float(run.y[-1]) - 12)
        draw = ImageDraw.Draw(layer)
        size = max(4, int(5 * min(view.zoom, 3)))
        color = self.color_of[run.key]
        if run.success and self.config.overlays.finish_marker:
            draw.line((px, py - 3 * size, px, py + size), fill=(255, 255, 255, alpha), width=2)
            draw.polygon(
                [(px, py - 3 * size), (px + 2 * size, py - 2.4 * size), (px, py - 1.8 * size)],
                fill=color + (alpha,),
            )
        elif not run.success:
            width = max(2, size // 2)
            draw.line(
                (px - size, py - size, px + size, py + size), fill=color + (alpha,), width=width
            )
            draw.line(
                (px - size, py + size, px + size, py - size), fill=color + (alpha,), width=width
            )

    def render_frame(self, out_index: int) -> Image.Image:
        cfg = self.config
        out = cfg.output
        frame_time = out_index * EMU_FPS * out.speed / out.fps  # emulator frames
        movie_seconds = out_index / out.fps
        group = next(
            (g for g in self.groups if g[0] <= frame_time < g[1] + GROUP_GAP_FRAMES),
            self.groups[-1],
        )
        members = group[3]

        states: dict[int, GhostState] = {}
        for run in members:
            state = self.state_at(run, frame_time)
            if state is not None:
                states[run.key] = state
        positions = {k: (s.x, s.y) for k, s in states.items()}
        leader = max(states, key=lambda k: states[k].x) if states else None
        view = self.camera.update(movie_seconds, positions, leader)

        canvas = Image.new("RGB", (out.width, out.height), (20, 20, 20))
        layer = Image.new("RGBA", (out.width, out.height), (0, 0, 0, 0))
        keyframe = max(
            (k for k in self.camera.keyframes if k.time <= movie_seconds),
            key=lambda k: k.time,
            default=self.camera.keyframes[0],
        )
        target = (
            keyframe.target
            if keyframe.mode == "follow"
            else (leader if keyframe.mode == "leader" and len(members) > 1 else None)
        )
        base_alpha = int(255 * cfg.color.opacity)
        others_alpha = base_alpha
        if target is not None:
            others_alpha = int(base_alpha * cfg.camera.others_opacity_when_following)

        lifetime = cfg.overlays.death_marker_seconds * EMU_FPS
        for panel_view, rect, (x_lo, x_hi) in self._panels(view):
            self._draw_background(canvas, panel_view, rect)
            self._draw_objects(layer, panel_view, rect, frame_time, (x_lo, x_hi))
            for run in members:  # markers below the ghosts
                age = frame_time - run.start_offset - run.last_frame
                if 0 < age <= lifetime and x_lo <= run.x[-1] < x_hi:
                    self._marker(layer, panel_view, rect, run, age, lifetime)
            if cfg.overlays.trail_seconds > 0:
                self._trails(layer, panel_view, rect, members, frame_time)
            ordered = sorted(states, key=lambda k: k == target)  # target on top (Section 8.4)
            for key in ordered:
                if not x_lo <= states[key].x < x_hi:
                    continue
                run = next(r for r in members if r.key == key)
                is_target = key == target
                alpha = 255 if is_target else others_alpha
                self._draw_ghost(
                    layer,
                    panel_view,
                    rect,
                    run,
                    states[key],
                    alpha,
                    original=is_target and cfg.color.original_colors_for_target,
                )
        canvas = Image.alpha_composite(canvas.convert("RGBA"), layer)
        self._overlays(canvas, group, frame_time, states, target)
        if self.standings is not None:
            self._standings(canvas, frame_time)
        return canvas.convert("RGB")

    def _trails(self, layer, view, rect, members, frame_time) -> None:
        draw = ImageDraw.Draw(layer)
        window = self.config.overlays.trail_seconds * EMU_FPS
        for run in members:
            local = frame_time - run.start_offset
            mask = (run.frames <= local) & (run.frames >= local - window)
            if mask.sum() < 2:
                continue
            points = [
                self._world_to_panel(view, rect, x, y - 12)
                for x, y in zip(run.x[mask], run.y[mask], strict=True)
            ]
            draw.line(points, fill=self.color_of[run.key] + (110,), width=2)

    def _overlays(self, canvas: Image.Image, group, frame_time, states, target) -> None:
        cfg, size = self.config, self.font_size
        draw = ImageDraw.Draw(canvas)
        margin = size
        y = margin
        if cfg.overlays.label:
            title = cfg.overlays.title or cfg.data.experiment_id
            generation = group[2]
            if generation is None:
                shared = {r.generation for r in group[3]}
                generation = shared.pop() if len(shared) == 1 else None
            parts = [title]
            if generation is not None and not cfg.overlays.standings:
                parts.append(f"generation {generation}")
            parts.append(f"{len(group[3])} run{'s' if len(group[3]) != 1 else ''}")
            text_box(draw, (margin, y), "  ·  ".join(parts), size)
            y += size + 14
        line = []
        if cfg.overlays.clock:
            seconds = max(0.0, frame_time - group[0]) / EMU_FPS
            line.append(f"game time {int(seconds // 60)}:{seconds % 60:04.1f}")
        if cfg.overlays.alive_counter and len(group[3]) > 1:
            line.append(f"{len(states)} still running")
        if line:
            text_box(draw, (margin, y), "   ".join(line), size)
            y += size + 14
        if cfg.overlays.target_info and target is not None:
            run = next((r for r in group[3] if r.key == target), None)
            if run is not None:
                fitness = run.attributes.get("fitness")
                info = f"run {run.key}  max x {run.attributes['max_x']:.0f}  end {run.stop}"
                if fitness is not None:
                    info += f"  fitness {fitness:.0f}"
                text_box(draw, (margin, y), info, size)
        if cfg.overlays.legend:
            out = cfg.output
            if self.range is not None and len(self.runs) > 1:
                colorbar(
                    draw,
                    (out.width - 200, out.height - 50),
                    cfg.color.colormap,
                    round(self.range[0], 1),
                    round(self.range[1], 1),
                    cfg.color.attribute,
                    size - 2,
                )
            if self.legend_items:
                # Above the colour bar when there is one (finish time plus "did not finish").
                lift = 60 if self.range is not None and len(self.runs) > 1 else 0
                category_legend(
                    draw,
                    (out.width - 170, out.height - 20 - lift - len(self.legend_items) * (size + 6)),
                    self.legend_items,
                    size - 2,
                )

    def _standings(self, canvas: Image.Image, frame_time: float) -> None:
        assert self.standings is not None
        size = self.font_size - 4
        row, width = size + 8, size * 19
        rows = self.standings.at(frame_time)
        x = canvas.width - width - size
        y = size
        box = Image.new("RGBA", (width, row * len(rows) + 12), (0, 0, 0, 215))
        canvas.alpha_composite(box, (x, y))
        draw = ImageDraw.Draw(canvas)
        labels = {r.key: str(r.attributes.get("label") or f"run {r.key}") for r in self.runs}
        for position, standing in enumerate(rows, 1):
            top = y + 6 + (position - 1) * row
            draw.rectangle(
                (x + 8, top + 2, x + 8 + size, top + 2 + size), fill=self.color_of[standing.key]
            )
            if standing.finished is not None:
                time, color = f"{standing.finished:.2f} s", (255, 255, 255)
            else:
                time = "leader" if position == 1 else f"+{standing.gap:.1f}"
                color = (200, 200, 200)
            draw.text((x + 18 + size, top), f"{position}", font=font(size), fill=color)
            draw.text((x + 18 + size * 3, top), labels[standing.key], font=font(size), fill=color)
            draw.text((x + width - 10, top), time, font=font(size), fill=color, anchor="ra")

    # --- output ----------------------------------------------------------------------------

    def frame_count(self) -> int:
        out = self.config.output
        return int(self.total_frames / (EMU_FPS * out.speed) * out.fps) + 1

    def render(self, path: Path | None = None, progress: bool = True) -> Path:
        out = self.config.output
        path = path or out.file
        path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{out.width}x{out.height}",
            "-r",
            str(out.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            out.preset,
            "-crf",
            str(out.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        process = subprocess.Popen(command, stdin=subprocess.PIPE)
        assert process.stdin is not None
        total = self.frame_count()
        for index in range(total):
            process.stdin.write(self.render_frame(index).tobytes())
            if progress and index % 300 == 0:
                print(f"  frame {index}/{total}", flush=True)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg failed")
        return path


def font_check() -> None:
    font(12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    config = MovieConfig.load(args.config)
    renderer = MovieRenderer(config)
    path = renderer.render(args.out)
    print(f"{path} ({renderer.frame_count()} frames, {len(renderer.runs)} runs)")


if __name__ == "__main__":
    main()
