"""Sharp test runs, and the own-run store that survives a restart."""

from types import SimpleNamespace

import numpy as np
import pytest

from dkl_agents.ppo.own_runs import OwnRunBuffer, load_runs, save_runs
from dkl_agents.ppo.route_train import SAMPLED, SHARP, TOP_CHOICE, eval_plan, summarize_eval


def run(kind: int, target: bool) -> dict:
    return {
        "kind": kind, "target": target, "finished": target, "progress": 1.0 if target else 0.5,
        "level_frames": 3000 if target else 900, "bonus_mask": 3, "letters": 15,
        "run_share": 0.5, "jump_share": 0.5,
    }  # fmt: skip


def test_sharp_runs_do_not_change_the_other_numbers():
    base = [run(SAMPLED, True), run(SAMPLED, False), run(TOP_CHOICE, False)]
    plain = summarize_eval(base)
    mixed = summarize_eval(base + [run(SHARP, True)] * 4)
    assert plain == {k: v for k, v in mixed.items() if not k.startswith("sharp_")}
    assert mixed["runs"] == 3  # the dashboard scripts count the sampled runs as runs - 1
    assert mixed["sharp_rate"] == pytest.approx(1.0) and mixed["sharp_runs"] == 4


def test_test_runs_have_their_own_episode_ids():
    config = SimpleNamespace(ppo=SimpleNamespace(seed=0))
    ids = [
        spec["episode_id"]
        for kind, count in ((SAMPLED, 32), (TOP_CHOICE, 1), (SHARP, 64))
        for plan in eval_plan(config, 364_000_012, count, kind, 2)  # type: ignore[arg-type]
        for spec in plan
    ]
    assert len(ids) == len(set(ids))


def test_sharp_actions_prefer_the_likely_action():
    torch = pytest.importorskip("torch")
    from dkl_agents.ppo.sharp import sharp_actions

    logits = torch.log(torch.tensor([[0.9, 0.1]])).repeat(4000, 1)
    policy = SimpleNamespace(
        set_training_mode=lambda _: None,
        obs_to_tensor=lambda o: (o, None),
        get_distribution=lambda _: SimpleNamespace(
            distribution=torch.distributions.Categorical(logits=logits)
        ),
    )
    model = SimpleNamespace(policy=policy)
    torch.manual_seed(0)
    assert sharp_actions(model, None, 1.0).mean() == pytest.approx(0.1, abs=0.02)
    assert sharp_actions(model, None, 0.5).mean() == pytest.approx(1 / 82, abs=0.01)
    assert sharp_actions(model, None, 0.0).sum() == 0


@pytest.mark.parametrize("name", ["own_runs.pkl", "examples.pkl.gz"])
def test_the_store_is_the_same_after_a_restart(tmp_path, name):
    def store() -> OwnRunBuffer:
        return OwnRunBuffer(100, (1, 4, 4), "mixed", lambda e: float(len(e["actions"])))

    first = store()
    for n in (30, 40, 20, 35):
        first.add({"actions": np.arange(n), "waypoints": np.arange(n)})
    second = store()
    save_runs(tmp_path / name, list(first.episodes))
    second.restore(load_runs(tmp_path / name))
    assert len(second) == len(first)
    assert second.half_sizes() == first.half_sizes()
    assert np.array_equal(second.column("waypoints"), first.column("waypoints"))
