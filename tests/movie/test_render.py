"""Phase 4 renderer tests on synthetic data (T02, T04, T05, T06, T07, T10)."""

import numpy as np

from dkl_movie.camera import Camera
from dkl_movie.config import CameraConfig, MovieConfig
from dkl_movie.data import Background, Run
from dkl_movie.render import MovieRenderer

BG = Background(np.zeros((448, 3968), np.uint8), (32, 32), 0x1B)
SPRITE = np.ones((32, 24), np.uint8) * 2
SPRITES = {7: SPRITE}


def make_run(key: int, speed: float, frames: int, stop: str, generation: int = 0) -> Run:
    f = np.arange(0, frames + 1, 4)
    return Run(
        key=key,
        generation=generation,
        individual_id=key,
        frames=f,
        x=(72 + speed * f).astype(np.float32),
        y=np.full(len(f), 304, np.float32),
        sprite_id=np.full(len(f), 7),
        sprite_dx=np.full(len(f), -12),
        sprite_dy=np.full(len(f), -30),
        stop=stop,
        attributes={
            "generation": generation,
            "fitness": float(key),
            "max_x": float(72 + speed * frames),
        },
    )


def config(**camera) -> MovieConfig:
    return MovieConfig.model_validate(
        {
            "data": {"experiment_id": "synthetic"},
            "color": {"attribute": "fitness", "colormap": "viridis"},
            "camera": {"mode": "leader", "zoom": 3, **camera},
            "output": {"width": 640, "height": 360, "fps": 30},
        }
    )


def renderer(cfg: MovieConfig, runs: list[Run]) -> MovieRenderer:
    return MovieRenderer(cfg, runs=runs, background=BG, sprites=SPRITES)


def test_color_map_values():  # T02
    r = renderer(config(), [make_run(0, 1, 100, "S03"), make_run(10, 2, 100, "S06")])
    assert r.color_of[0] != r.color_of[10]
    assert r.range == (0.0, 10.0)


def test_zoom_limits_full_level_to_native_view():  # T05
    camera = Camera(CameraConfig(), BG.world_bounds, 640, 360, 30)
    assert camera.min_zoom == 640 / 3968
    assert camera.max_zoom == min(640 / 160, 360 / 144)


def test_viewport_stays_inside_the_level():  # T07
    r = renderer(config(zoom=4), [make_run(0, 1, 60, "S03")])
    r.render_frame(0)
    view = r.camera.view
    assert view is not None
    half_w = 640 / view.zoom / 2
    assert view.cx - half_w >= BG.world_bounds[0] - 1e-6


def test_follow_target_keeps_it_on_screen():  # T06
    runs = [make_run(0, 2.0, 600, "S06"), make_run(1, 0.5, 600, "S06")]
    r = renderer(config(mode="follow", target=1, smoothing=0.0), runs)
    for index in range(0, r.frame_count(), 15):
        r.render_frame(index)
        state = r.state_at(runs[1], index * 2)
        if state is None:
            continue
        view = r.camera.view
        assert view is not None
        assert abs(state.x - view.cx) * view.zoom < 320


def test_death_marker_appears_then_fades():  # T10
    r = renderer(config(mode="full", zoom=1), [make_run(0, 1, 60, "S03")])
    assert r.state_at(r.runs[0], 70) is None  # the run is over
    frame_during = np.asarray(r.render_frame(int(65 / 2)))  # marker visible
    frame_after = np.asarray(r.render_frame(int(400 / 2)))  # marker gone (2 s = 120 frames)
    assert (frame_during != frame_after).any()


def test_progression_schedules_generations_one_after_another():
    runs = [make_run(0, 1, 100, "S03", generation=0), make_run(1, 1, 200, "S03", generation=1)]
    cfg = config()
    cfg.movie.type = "progression"
    renderer(cfg, runs)
    assert runs[0].start_offset == 0
    assert runs[1].start_offset > runs[0].last_frame


def test_objects_of_the_followed_run_are_drawn_under_the_kongs():
    from dkl_movie.data import SceneObjects

    run = make_run(1, 2.0, 400, "S05")
    # One white 8 x 8 object (the test background is black), 40 px right of the run's start.
    image = np.full((8, 8), 1, np.uint8)
    objects = SceneObjects(
        run_key=1,
        frames=np.array([0, 2]),
        starts=np.array([0, 1]),
        ends=np.array([1, 2]),
        x=np.array([112, 112], np.float32),
        y=np.array([290, 290], np.float32),
        image_id=np.array([5, 5]),
        images={5: image},
    )
    cfg = config(mode="follow", target=1)
    with_objects = MovieRenderer(cfg, runs=[run], background=BG, sprites=SPRITES, objects=objects)
    plain = renderer(cfg, [run])
    a = np.asarray(with_objects.render_frame(0)).astype(int)
    b = np.asarray(plain.render_frame(0)).astype(int)
    changed = np.abs(a - b).sum(axis=2) > 0
    assert changed.any()
    assert (a[changed] == 255).all()  # the object pixels are white (shade 0)
    assert objects.at(1000) == range(0)  # no objects after the run ended


def test_scene_objects_pick_the_last_recorded_frame():
    from dkl_movie.data import SceneObjects

    objects = SceneObjects(
        1, np.array([0, 2, 4]), np.array([0, 2, 3]), np.array([2, 3, 5]),
        np.zeros(5, np.float32), np.zeros(5, np.float32), np.zeros(5, np.int64), {},
    )  # fmt: skip
    assert objects.at(0) == range(0, 2)
    assert objects.at(3) == range(2, 3)
    assert objects.at(-1) == range(0)
