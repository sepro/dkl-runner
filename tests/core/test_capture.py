"""Phase 2 capture tests with the emulator (T01, T02, T03, T07, T08, T09, T10)."""

import numpy as np
import pytest

from dkl_core import paths
from dkl_core.capture.render import render_level
from dkl_core.capture.sweep import Sweeper, SweepSettings
from dkl_core.emu import DKLEmulator
from dkl_core.env import DKLEnv, EnvConfig
from dkl_core.observers import BackgroundCapture

pytestmark = [pytest.mark.rom, pytest.mark.slow]


@pytest.fixture(scope="module")
def rendered():
    if not paths.state_path("jj_start_dk").exists():
        pytest.skip("missing save state")
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path("jj_start_dk"))
        emulator.tick(2, render=False)
        return render_level(emulator)


def agree_with_render(capture_canvas, rendered) -> float:
    dx = capture_canvas.origin[0] - rendered.origin[0]
    dy = capture_canvas.origin[1] - rendered.origin[1]
    rows, cols = capture_canvas.shape
    truth = rendered.tiles[dy : dy + rows, dx : dx + cols]
    covered = capture_canvas.covered
    return float((truth[covered] == capture_canvas.tiles[covered]).all(axis=(1, 2)).mean())


def test_render_covers_jungle_jaunt(rendered):
    assert rendered.map_id == 0x01
    assert rendered.shape == (56, 496)  # 14 x 124 metatiles of 4 x 4 tiles
    assert rendered.coverage_ratio() == 1.0


def test_gameplay_capture_has_no_sprites_and_matches_level_data(tmp_path, rendered):
    # T01 + T03 + T09: a walk with jumps (enemies on screen) captures exactly the level data.
    capture = BackgroundCapture(capture_every=1, output_root=tmp_path)
    env = DKLEnv(EnvConfig(stop_conditions=["S03", "S04"], max_steps=10**6), observers=[capture])
    env.reset()
    for step in range(120):
        _, _, terminated, truncated, _ = env.step(3 if step % 10 == 5 else 1)
        if terminated or truncated:
            break
    env.close()
    canvas = capture.canvases[0x01]
    assert canvas.covered.sum() > 500
    assert agree_with_render(canvas, rendered) == 1.0
    # T02: the RAM camera agrees with the scroll registers on (almost) every capture.
    assert capture.counters["camera_mismatch"] <= 0.05 * max(1, capture.counters["captures"])


def test_short_sweep_matches_render_exactly(tmp_path, rendered):  # T08 (one segment)
    capture = BackgroundCapture(capture_every=1, mode="T", output_root=tmp_path)
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(paths.state_path("jj_start_dk"))
        emulator.tick(40, render=False)
        Sweeper(emulator, capture).run(SweepSettings(x_start=40, x_end=500))
    canvas = capture.canvases[0x01]
    assert canvas.covered.sum() > 1500
    assert agree_with_render(canvas, rendered) == 1.0
    assert (canvas.conflicts == 0).all()


def test_bonus_room_goes_to_its_own_folder(tmp_path):  # T10
    state = paths.state_path("jj_bonus2_inside")
    if not state.exists():
        pytest.skip("missing bonus room save state")
    capture = BackgroundCapture(capture_every=1, output_root=tmp_path)
    env = DKLEnv(EnvConfig(save_state="jj_bonus2_inside", stop_conditions=[]), observers=[capture])
    env.reset()
    for _ in range(40):
        env.step(0)
    env.close()
    capture.save()
    assert set(capture.canvases) == {0x33}
    assert (tmp_path / "map_33" / "meta.json").exists()
    assert not (tmp_path / "map_01").exists()


def test_capture_refuses_a_folder_from_another_rom(tmp_path):  # T07
    from dkl_core.capture.canvas import Canvas

    other = Canvas(map_id=1, rom_sha1="0" * 40)
    other.add_block(0, 0, np.zeros((1, 1, 8, 8), np.uint8))
    other.save(tmp_path / "map_01")
    capture = BackgroundCapture(output_root=tmp_path)
    with pytest.raises(RuntimeError):
        capture.canvas(1)


def test_level_rows_keeps_leading_empty_rows():
    # Bonus room 0x28 starts with an empty row; the map ends at the first empty row after content.
    import numpy as np

    from dkl_core.capture.render import level_rows

    width = 3
    level = np.array([0, 0, 0, 5, 6, 7, 1, 1, 1, 0, 0, 0, 9, 9, 9], dtype=np.uint8)
    assert level_rows(level, width) == 3
    assert level_rows(level[3:], width) == 2
