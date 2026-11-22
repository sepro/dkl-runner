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
