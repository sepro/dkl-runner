"""Recording of human play: a recording must replay to the same game."""

import pytest

from dkl_core import paths
from dkl_core.emu import DKLEmulator
from dkl_core.tools.record import Recorder, check


def test_recording_replays_to_the_same_game(rom, tmp_path, monkeypatch):
    start = paths.state_path("jj_start_dk")
    if not start.exists():
        pytest.skip("no start state")
    monkeypatch.setattr(paths, "recordings_dir", lambda: tmp_path / "recordings")
    monkeypatch.setattr(paths, "state_path", lambda name: tmp_path / f"{name}.state")
    with DKLEmulator(window="null") as emulator:
        emulator.load_state(start)
        recorder = Recorder(emulator, "test")
        assert not recorder.back_to_checkpoint()
        assert recorder.save_level_start().name == "test_map_01.state"
        for _ in range(60):
            recorder.frame({"right", "b"})
        recorder.set_checkpoint()
        x = emulator.read("player_x")
        for _ in range(40):
            recorder.frame({"left"})  # a mistake
        assert recorder.back_to_checkpoint() and emulator.read("player_x") == x
        for i in range(50):
            recorder.frame({"right", "a"} if i < 20 else {"right"})
        recorder.save()
    assert [len(part.buttons) for part in recorder.parts] == [60, 50]  # the mistake is gone
    assert check("test")
