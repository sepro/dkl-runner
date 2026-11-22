"""Phase 2 canvas and file tests (T04, T05, T06, T07, T11) without the emulator."""

import numpy as np
import pytest
from PIL import Image

from dkl_core.capture import canvas as canvas_module
from dkl_core.capture.canvas import Canvas


def block(value: int, rows: int = 2, cols: int = 3) -> np.ndarray:
    return np.full((rows, cols, 8, 8), value % 4, np.uint8)


def test_new_tiles_then_identical_tiles_add_nothing():
    canvas = Canvas(map_id=1, rom_sha1="x")
    assert canvas.add_block(10, 5, block(1)) == 6
    assert canvas.add_block(10, 5, block(1)) == 0
    assert canvas.conflicts.sum() == 0


def test_conflict_keeps_first_version_and_counts():
    canvas = Canvas(map_id=1, rom_sha1="x")
    canvas.add_block(0, 0, block(1))
    canvas.add_block(0, 0, block(2))
    assert (canvas.tiles == 1).all()
    assert (canvas.conflicts == 1).all()


def test_canvas_grows_in_every_direction_without_losing_data():  # rule M06
    canvas = Canvas(map_id=1, rom_sha1="x")
    canvas.add_block(10, 10, block(1, 1, 1))
    canvas.add_block(2, 3, block(2, 1, 1))
    canvas.add_block(20, 15, block(3, 1, 1))
    assert canvas.origin == (2, 3)
    assert canvas.covered.sum() == 3
    assert canvas.tiles[10 - 3, 10 - 2].max() == 1


def test_incremental_runs_keep_both_halves(tmp_path):  # T05
    first = Canvas(map_id=1, rom_sha1="x")
    first.add_block(0, 0, block(1))
    first.save(tmp_path)
    second = Canvas(map_id=1, rom_sha1="x")
    second.add_block(3, 0, block(2))
    second.save(tmp_path)
    merged = Canvas.load(tmp_path)
    assert merged.covered.sum() == 12


def test_saving_the_same_data_twice_changes_nothing(tmp_path):  # T04
    canvas = Canvas(map_id=1, rom_sha1="x", bgp=0x1B)
    canvas.add_block(0, 0, block(1))
    canvas.save(tmp_path)
    before = (tmp_path / "indices.png").read_bytes()
    again = Canvas(map_id=1, rom_sha1="x", bgp=0x1B)
    again.add_block(0, 0, block(1))
    again.save(tmp_path)
    assert (tmp_path / "indices.png").read_bytes() == before


def test_interrupted_save_leaves_previous_files_readable(tmp_path, monkeypatch):  # T06
    canvas = Canvas(map_id=1, rom_sha1="x")
    canvas.add_block(0, 0, block(1))
    canvas.save(tmp_path)

    def broken_save(self, *args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(Image.Image, "save", broken_save)
    bigger = Canvas(map_id=1, rom_sha1="x")
    bigger.add_block(5, 5, block(2))
    with pytest.raises(OSError):
        bigger.save(tmp_path)
    monkeypatch.undo()
    assert Canvas.load(tmp_path).covered.sum() == 6


def test_merge_with_another_rom_is_refused():  # T07 (canvas level)
    with pytest.raises(ValueError):
        Canvas(map_id=1, rom_sha1="a").merge(Canvas(map_id=1, rom_sha1="b"))


def test_merge_order_does_not_change_the_result():  # T11
    parts = []
    for i in range(4):
        part = Canvas(map_id=1, rom_sha1="x")
        part.add_block(i * 2, i, block(1, 3, 3))
        parts.append(part)

    def merged(order):
        result = Canvas(map_id=1, rom_sha1="x")
        for index in order:
            result.merge(parts[index])
        return result

    a, b = merged([0, 1, 2, 3]), merged([3, 1, 0, 2])
    assert a.origin == b.origin
    assert (a.covered == b.covered).all()
    assert (a.tiles == b.tiles).all()


def test_palette_maps_indices_through_bgp():
    lut = canvas_module.palette_lut(0x1B)
    assert lut.tolist() == [3, 2, 1, 0]
