"""Phase 3 sprite capture tests (T07, T09-style: no enemies in the Kong sprite)."""

import json

import numpy as np
import polars as pl
import pytest

from dkl_core.capture.sprites import PlayerSprite, SpriteCache
from dkl_core.env import DKLEnv, EnvConfig, EpisodeContext, run_sequence
from dkl_core.observers import ReplayRecorder


def test_sprite_cache_merges_without_duplicates(tmp_path):  # T07
    image = np.array([[0, 1], [2, 3]], np.uint8)
    for _ in range(2):
        cache = SpriteCache(tmp_path)
        cache.add(PlayerSprite(image, 0, 0, False), kong=0, player_state=0x28)
        cache.add(PlayerSprite(image.T.copy(), 0, 0, False), kong=0, player_state=0x28)
        assert cache.save() == 2
    assert len(json.loads((tmp_path / "index.json").read_text())) == 2


@pytest.mark.rom
@pytest.mark.slow
def test_kong_sprite_never_includes_the_enemy(tmp_path, rom):
    # Walk into the first Kritter: it is on screen the whole time and touches DK at the end.
    recorder = ReplayRecorder(
        tmp_path, record_every=1, capture_sprites=True, sprite_folder=tmp_path / "sprites"
    )
    env = DKLEnv(EnvConfig(save_state="jj_before_enemy_solo"), observers=[recorder])
    run_sequence(env, [(1, 4)] * 40, EpisodeContext("t", 0))
    env.close()
    recorder.close()
    index = json.loads((tmp_path / "sprites" / "index.json").read_text())
    assert max(v["w"] for v in index.values()) <= 56
    assert max(v["h"] for v in index.values()) <= 60
    replay = pl.read_parquet(next((tmp_path / "replays").glob("*.parquet")))
    rows = replay.filter(pl.col("sprite_id").is_not_null())
    # The sprite sits on the player: its top-left corner is left of and above the position.
    assert rows["sprite_dx"].is_between(-40, 0).all()
    assert rows["sprite_dy"].is_between(-64, 0).all()


class FakeView:
    """OAM, VRAM and the palette registers of a hand-made frame."""

    def __init__(self, oam: list[tuple[int, int, int, int]], obp0: int, obp1: int) -> None:
        self.memory = bytearray(0x10000)
        for i, entry in enumerate(oam):
            self.memory[0xFE00 + 4 * i : 0xFE04 + 4 * i] = bytes(entry)
        for tile in range(0x40):  # every tile: color 1 in the low bit plane
            for row in range(8):
                self.memory[0x8000 + 16 * tile + 2 * row] = 0xFF
        self.memory[0xFF40] = 0x86  # LCD on, sprites on, 8 x 16
        self.memory[0xFF48], self.memory[0xFF49] = obp0, obp1

    def byte(self, address: int) -> int:
        return self.memory[address]

    def block(self, start: int, end: int) -> bytes:
        return bytes(self.memory[start:end])


def test_object_sprites_skip_the_kong_and_apply_the_palette():
    from dkl_core.capture.sprites import read_object_sprites

    # Kong block: tiles 0, 2 (index 0, 1). Then two objects (palette 0 and 1) and a hidden one.
    oam = [(40, 40, 0, 0), (40, 48, 2, 0), (60, 80, 0x20, 0x00), (60, 88, 0x22, 0x10), (0, 0, 4, 0)]
    view = FakeView(oam, obp0=0b11100100, obp1=0b00001000)  # color 1 -> shade 1 or 2
    sprites = read_object_sprites(view)  # type: ignore[arg-type]
    assert [(s.oam_index, s.screen_x, s.screen_y) for s in sprites] == [(2, 72, 44), (3, 80, 44)]
    assert sprites[0].image.max() == 2 and sprites[1].image.max() == 3  # shade + 1
