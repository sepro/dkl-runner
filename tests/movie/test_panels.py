"""Phase 5 movie panels (spec Section 11, T10) and replay helpers (Section 10)."""

import json

import numpy as np
import polars as pl
import pytest
from PIL import Image

from dkl_agents.goexplore.archive import Archive
from dkl_agents.goexplore.replays import ARCHIVE_ID_BASE, build_jobs, sample_leaves
from dkl_agents.goexplore.runner import Arrival, CellKey
from dkl_movie.config import DataConfig, MovieConfig, OutputConfig, PanelConfig
from dkl_movie.data import fix_transition_rows, load_runs, load_scene
from dkl_movie.render import MovieRenderer


def write_background(root, map_id: int, width: int, height: int, value: int) -> None:
    folder = root / "backgrounds" / f"map_{map_id:02x}"
    folder.mkdir(parents=True)
    Image.fromarray(np.full((height, width), value, np.uint8)).save(folder / "indices.png")
    (folder / "meta.json").write_text(json.dumps({"origin_px": [32, 32], "bgp": 0xE4}))


@pytest.fixture
def scene_root(tmp_path):
    write_background(tmp_path, 0x01, 1000, 200, 0)
    write_background(tmp_path, 0x28, 200, 100, 1)
    write_background(tmp_path, 0x33, 160, 120, 2)
    return tmp_path


def panel_config(root, **extra) -> DataConfig:
    panels = [
        PanelConfig(map_id=0x28, entry=(400, 200)),
        PanelConfig(map_id=0x33, entry=(900, 180)),
    ]
    return DataConfig(data_root=root, experiment_id="t", panels=panels, panel_gap=40, **extra)


def test_scene_places_panels_below_their_entry(scene_root):
    scene = load_scene(scene_root, panel_config(scene_root))
    first, second = scene.panels
    assert first.rect[1] == 32 + 200 + 40  # below the main map, after the gap
    assert first.rect[0] == 400 - 100  # centred under the entry
    assert second.rect[2] <= 32 + 1000  # inside the main map's width
    assert first.rect[2] + 40 <= second.rect[0]  # no overlap
    # The composite background holds each room's pixels at its panel.
    x0, y0, _, _ = first.rect
    ox, oy = scene.background.origin
    assert scene.background.indices[y0 - oy + 5, x0 - ox + 5] == 1


def test_transition_rows_keep_the_old_map():
    # V03 changes first; the position follows one row later.
    map_ids = np.array([1, 1, 0x28, 0x28, 0x28])
    x = np.array([2030.0, 2036, 2036, 71, 75])
    y = np.array([330.0, 326, 326, 141, 141])
    assert fix_transition_rows(map_ids, x, y).tolist() == [1, 1, 1, 0x28, 0x28]


def write_replay(root, rows: list[tuple[int, int, int, int]]) -> None:
    folder = root / "runs" / "t" / "replays"
    folder.mkdir(parents=True)
    table = pl.DataFrame(
        {
            "episode_id": [7] * len(rows),
            "generation": [3] * len(rows),
            "individual_id": [0] * len(rows),
            "frame": [r[0] for r in rows],
            "map_id": [r[1] for r in rows],
            "x": [r[2] for r in rows],
            "y": [r[3] for r in rows],
            "sprite_id": [None] * len(rows),
            "sprite_dx": [None] * len(rows),
            "sprite_dy": [None] * len(rows),
            "stop": [None] * (len(rows) - 1) + ["END"],
        },
        schema_overrides={"sprite_id": pl.Int64, "sprite_dx": pl.Int16, "sprite_dy": pl.Int16},
    )
    table.write_parquet(folder / "gen_0003_w00.parquet")


def test_runs_move_into_the_panel_without_sliding(scene_root):  # T10
    write_replay(
        scene_root, [(0, 1, 390, 200), (4, 1, 400, 200), (8, 0x28, 100, 80), (12, 0x28, 110, 80)]
    )
    config = MovieConfig(data=panel_config(scene_root), output=OutputConfig(width=320, height=180))
    runs = load_runs(config.data, config.selection)
    run = runs[0]
    panel = load_scene(scene_root, config.data).panels[0]
    # Rows in the room are in the panel (composite px).
    assert panel.rect[0] <= run.x[2] < panel.rect[2]
    assert panel.rect[1] <= run.y[2] < panel.rect[3]
    # Between the last main-map row and the first panel row the ghost does not slide.
    halfway = MovieRenderer.state_at(run, 6)
    assert halfway is not None and (halfway.x, halfway.y) == (run.x[1], run.y[1])
    # And it renders.
    MovieRenderer(config, runs=runs, sprites={}).render_frame(0)


def test_without_panels_other_maps_are_left_out(scene_root):
    write_replay(scene_root, [(0, 1, 390, 200), (4, 0x28, 100, 80)])
    data = DataConfig(data_root=scene_root, experiment_id="t")
    runs = load_runs(data, MovieConfig(data=data).selection)
    assert len(runs[0].frames) == 1


def archive_with_chain() -> Archive:
    archive = Archive()
    keys = [CellKey(1, c, 9, 0, 0, 0) for c in range(5)]
    for i, key in enumerate(keys):
        archive.add(Arrival(key, 10 * i, [(1, 10 * i)], b""), i, keys[i - 1] if i else None)
    # A side branch from cell 2.
    side = CellKey(1, 2, 8, 0, 0, 0)
    archive.add(Arrival(side, 25, [(3, 25)], b""), 6, keys[2])
    archive.add_finish(0, 3000, [(1, 3000)], 7)
    return archive


def test_sample_leaves_are_line_ends():
    leaves = sample_leaves(archive_with_chain(), 10)
    assert {(e.key.column, e.key.row) for e in leaves} == {(4, 9), (2, 8)}


def test_replay_jobs_have_unique_attribute_keys():
    jobs = build_jobs(archive_with_chain(), 10)
    best = [j for j in jobs if j.group == "best"]
    assert [(j.generation, j.individual_id) for j in best] == [(7, 0)]
    assert all(j.individual_id >= ARCHIVE_ID_BASE for j in jobs if j.group == "archive")
    pairs = [(j.generation, j.individual_id) for j in jobs]
    assert len(pairs) == len(set(pairs))
