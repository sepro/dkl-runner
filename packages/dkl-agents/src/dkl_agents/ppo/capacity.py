"""Capacity test: is the policy network too small for all training levels? (user, 17 Dec 2026)

The generalist stays below each level's teacher. That can come from too few weights, or from the
levels pulling the shared weights in different directions (more weights do not help then). This
test separates the two offline, on the GPU only:

  collect  Plays every training level from its start (half of the runs with the level's teacher,
           half with the generalist, both sampling their actions) and keeps every second state:
           packed screen, vector and the teacher's action probabilities on it. Whole runs go to
           the validation set (about 1 in 7), so validation states are not neighbours of
           training states.
  train    Fits fresh networks of different widths to all teachers at once (KL divergence to the
           teacher's probabilities, the same number of states from every level in each batch,
           the same steps and seed for every network). The generalist checkpoint is measured on
           the same validation states as a reference.

If the wide networks copy the teachers clearly better than the network of the current size, the
size is a limit (decision rule in `report`). If all sizes end equal, it is not.

Usage:
  uv run dkl-ppo-capacity collect configs/ppo/multi.yaml --samples 30000
  uv run dkl-ppo-capacity train configs/ppo/multi.yaml --steps 40000 --seeds 0 1
  uv run dkl-ppo-capacity report
Results: data/runs/capacity_001/ (data_<level>.pkl, results.jsonl, report.json)
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np

from dkl_core import paths

from .route_config import RoutePPOConfig
from .screen_pack import pack_screen, unpack_screens

RUN_ID = "capacity_001"
VALIDATION_EVERY = 7  # one run in 7 goes to the validation set


@dataclass(frozen=True)
class Variant:
    """One network size. `base` is the generalist's size now."""

    name: str
    channels: tuple[int, int, int]
    cnn_features: int
    policy_layers: tuple[int, ...]


VARIANTS = {
    "base": Variant("base", (32, 64, 64), 512, (256,)),
    "wide": Variant("wide", (64, 128, 128), 512, (256,)),
    "wide_all": Variant("wide_all", (64, 128, 128), 1024, (512,)),
}


def run_folder(run: str | None = None) -> Path:
    folder = paths.run_dir(run or RUN_ID)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def teacher_checkpoint(task) -> Path:
    t = task.teacher
    if t is None:
        raise SystemExit(f"level {task.name} has no teacher in the config")
    return paths.run_dir(t.run) / "checkpoints" / t.checkpoint


def categorical(policy, obs: dict[str, Any]):
    """The action distribution of an SB3 policy (Discrete actions: a Categorical)."""
    from torch.distributions import Categorical

    distribution = policy.get_distribution(obs).distribution
    assert isinstance(distribution, Categorical)
    return distribution


# --- collect ---------------------------------------------------------------------------------


def collect_level(config: RoutePPOConfig, task, student_ckpt: Path, samples: int, envs: int):
    import torch
    from stable_baselines3 import PPO

    from .route import load_or_build, route_path
    from .route_env import make_route_env
    from .route_train import EVAL_WORKER_BASE
    from .vec_env import LightSubprocVecEnv

    level = config.for_level(task).without_input_delay()
    load_or_build(level)
    venv = LightSubprocVecEnv(
        [
            partial(make_route_env, EVAL_WORKER_BASE + i, level, str(route_path(level)), True)
            for i in range(envs)
        ],
        start_method="spawn",
    )
    device = level.ppo.device
    student = PPO.load(student_ckpt, device=device, n_steps=2).policy
    teacher = PPO.load(teacher_checkpoint(task), device=device, n_steps=2).policy
    student.set_training_mode(False)
    teacher.set_training_mode(False)
    teacher_vector = teacher.observation_space["vector"].shape[0]  # type: ignore[index]
    # Even workers follow the teacher, odd ones the generalist: states on the teacher's path and
    # states where the generalist goes (also where it fails).
    by_teacher = np.arange(envs) % 2 == 0
    screens: list[bytes] = []
    vectors, probs, validation, behaviour = [], [], [], []
    run_of = np.arange(envs)  # run number per worker (validation split by whole runs)
    next_run = envs
    step = 0
    obs = cast(dict[str, np.ndarray], venv.reset())
    started = time.time()
    while len(screens) < samples:
        with torch.no_grad():
            tensor = cast(dict[str, torch.Tensor], student.obs_to_tensor(obs)[0])
            view = tensor | {"vector": tensor["vector"][:, :teacher_vector]}
            p_teacher = categorical(teacher, view).probs
            p_student = categorical(student, tensor).probs
            chosen = torch.where(
                torch.as_tensor(by_teacher, device=p_teacher.device)[:, None], p_teacher, p_student
            )
            actions = torch.multinomial(chosen, 1).squeeze(1).cpu().numpy()
        if step % 2 == 0:
            for i in range(envs):
                screens.append(pack_screen(obs["screen"][i]))
            vectors.append(obs["vector"].astype(np.float32))
            probs.append(p_teacher.cpu().numpy().astype(np.float16))
            validation.append(run_of % VALIDATION_EVERY == 0)
            behaviour.append(~by_teacher)
        stepped, _, dones, _ = venv.step(actions)
        obs = cast(dict[str, np.ndarray], stepped)
        for i in np.flatnonzero(dones):
            run_of[i] = next_run
            next_run += 1
        step += 1
        if step % 500 == 0:
            print(
                f"  {task.name}: {len(screens)}/{samples} states, {next_run - envs} runs, "
                f"{time.time() - started:.0f} s",
                flush=True,
            )
    venv.close()
    return {
        "level": task.name,
        "screen_shape": tuple(obs["screen"].shape[1:]),
        "screens": screens,
        "vectors": np.concatenate(vectors),
        "probs": np.concatenate(probs),
        "validation": np.concatenate(validation),
        "by_student": np.concatenate(behaviour),
        "teacher": str(teacher_checkpoint(task)),
        "student": str(student_ckpt),
        "runs": next_run - envs,
    }


def collect(args) -> None:
    import torch

    from .route_train import latest_checkpoint

    torch.set_num_threads(1)
    config = RoutePPOConfig.load(args.config)
    student = latest_checkpoint(paths.run_dir(config.experiment_id))
    if args.checkpoint:
        student = paths.run_dir(config.experiment_id) / "checkpoints" / args.checkpoint
    assert student is not None
    folder = run_folder(args.run)
    for task in config.levels:
        if args.levels and task.name not in args.levels:
            continue
        out = folder / f"data_{task.name}.pkl"
        if out.exists() and not args.force:
            print(f"{out} exists (--force to collect again)")
            continue
        print(f"collect {task.name}: {args.samples} states, generalist {student.name}")
        data = collect_level(config, task, student, args.samples, args.envs)
        with out.open("wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(
            f"  -> {out} ({data['runs']} runs, {int(data['validation'].sum())} validation states)"
        )


# --- collect-route (level 4 test, user, 17 Dec 2026) ------------------------------------------
# Level 4 (a climb) has no PPO teacher, only its Go-Explore route, and neither the generalist nor a
# specialist with the whole network learnt it. Question: can a network of the current size even
# copy the route's actions, above all on the mast climb, while it also copies the other teachers?
# The route is replayed from the level start with several start delays (no-op frames), so the
# screens differ a little per replay; whole replays go to the validation set. Labels: the route's
# action (one-hot). States on the mast climb become their own level "<name>m", so the report
# shows that stretch apart.


def collect_route(args) -> None:
    import torch

    from .imitation import demo_dataset
    from .route import Route, load_or_build, route_path
    from .route_env import RouteEnv
    from .route_train import EVAL_WORKER_BASE

    torch.set_num_threads(1)
    config = RoutePPOConfig.load(args.config)
    task = next(t for t in config.levels if t.name == args.level)
    level = config.for_level(task).without_input_delay()
    load_or_build(level)
    folder = run_folder(args.run)
    first, last = args.climb
    parts: dict[str, dict[str, list]] = {
        name: {"screens": [], "vectors": [], "actions": [], "validation": []}
        for name in (task.name, task.name + "m")
    }
    actions_n = 0
    shape: tuple[int, ...] = ()
    for delay in range(args.delays):
        env = RouteEnv(level, Route.load(route_path(level)), worker_id=EVAL_WORKER_BASE - 1)
        actions_n = int(env.action_space.n)  # type: ignore[attr-defined]
        original_reset = env.reset
        env.reset = lambda options=None, _r=original_reset, _d=delay, **kw: _r(  # type: ignore[method-assign]
            options={"level_start": True, "start_delay": _d}, **kw
        )
        data, actions, waypoints, end = demo_dataset(env)
        env.close()
        shape = tuple(data["screen"].shape[1:])
        valid = delay % args.validation_every == args.validation_every - 1
        for i, wp in enumerate(waypoints):
            if args.delays == 1:
                # A start delay breaks the frame-exact route (it dies by waypoint 140), so with one
                # replay every 4th block of `block` states is the validation set instead.
                valid = (i // args.block) % 4 == 3
            name = task.name + "m" if first <= wp <= last else task.name
            part = parts[name]
            part["screens"].append(pack_screen(data["screen"][i]))
            part["vectors"].append(data["vector"][i].astype(np.float32))
            part["actions"].append(int(actions[i]))
            part["validation"].append(valid)
        print(
            f"  delay {delay}: {len(actions)} states, last waypoint {int(waypoints.max())}, "
            f"target {bool(end.get('target'))}, {'validation' if valid else 'train'}",
            flush=True,
        )
    for name, part in parts.items():
        probs = np.zeros((len(part["actions"]), actions_n), np.float16)
        probs[np.arange(len(part["actions"])), part["actions"]] = 1.0
        out = folder / f"data_{name}.pkl"
        with out.open("wb") as f:
            pickle.dump(
                {
                    "level": name,
                    "screen_shape": shape,
                    "screens": part["screens"],
                    "vectors": np.stack(part["vectors"]),
                    "probs": probs,
                    "validation": np.asarray(part["validation"]),
                    "by_student": np.zeros(len(probs), bool),
                    "teacher": str(route_path(level)),
                    "student": args.student,
                    "runs": args.delays,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"  -> {out}: {len(probs)} states, {int(np.sum(part['validation']))} validation")


# --- train -----------------------------------------------------------------------------------


def load_data(folder: Path, levels: list[str]) -> dict[str, dict]:
    data = {}
    for level in levels:
        with (folder / f"data_{level}.pkl").open("rb") as f:
            data[level] = pickle.load(f)
    return data


def make_student(variant: Variant, screen_shape: tuple[int, ...], vector_size: int, actions: int):
    import gymnasium as gym
    import torch
    from torch import nn

    from .extractor import RouteExtractor

    h, w, c = screen_shape
    space = gym.spaces.Dict(
        {
            "screen": gym.spaces.Box(
                0, 255, (c, h, w), np.uint8
            ),  # channels first, as SB3 feeds it
            "vector": gym.spaces.Box(-np.inf, np.inf, (vector_size,), np.float32),
        }
    )

    class Student(nn.Module):
        """The policy path of the SB3 network: extractor, Tanh layers, action logits."""

        def __init__(self) -> None:
            super().__init__()
            self.extractor = RouteExtractor(
                space, cnn_features=variant.cnn_features, channels=variant.channels
            )
            layers: list[nn.Module] = []
            size = self.extractor.features_dim
            for width in variant.policy_layers:
                layers += [nn.Linear(size, width), nn.Tanh()]
                size = width
            self.mlp = nn.Sequential(*layers)
            self.head = nn.Linear(size, actions)

        def forward(self, screen: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
            features = self.extractor({"screen": screen, "vector": vector})
            return self.head(self.mlp(features))

    return Student()


class Batches:
    """Level-balanced batches of unpacked states on the GPU."""

    def __init__(self, data: dict[str, dict], validation: bool, device, seed: int) -> None:
        self.levels = list(data)
        self.data = data
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.rows = {
            level: np.flatnonzero(d["validation"] == validation) for level, d in data.items()
        }

    def tensors(self, level: str, rows: np.ndarray):
        import torch

        d = self.data[level]
        screens = unpack_screens([d["screens"][r] for r in rows], d["screen_shape"])
        screen = torch.as_tensor(screens, device=self.device).permute(0, 3, 1, 2).float() / 255.0
        vector = torch.as_tensor(d["vectors"][rows], device=self.device)
        probs = torch.as_tensor(d["probs"][rows].astype(np.float32), device=self.device)
        probs = probs / probs.sum(dim=1, keepdim=True)
        return screen, vector, probs

    def sample(self, size: int):
        import torch

        per = size // len(self.levels)
        parts = [
            self.tensors(level, self.rng.choice(self.rows[level], per)) for level in self.levels
        ]
        return tuple(torch.cat([p[i] for p in parts]) for i in range(3))


def kl_and_agreement(logits, probs) -> tuple[Any, Any]:
    import torch

    log_q = torch.log_softmax(logits, dim=1)
    kl = (probs * (torch.log(probs.clamp_min(1e-8)) - log_q)).sum(dim=1)
    agree = (logits.argmax(dim=1) == probs.argmax(dim=1)).float()
    return kl, agree


def measure(forward, batches: Batches, limit: int, chunk: int = 512) -> dict[str, dict[str, float]]:
    """KL and top-1 agreement per level on up to `limit` states (fixed: the first ones)."""
    import torch

    out = {}
    with torch.no_grad():
        for level in batches.levels:
            rows = batches.rows[level][:limit]
            kls, agrees = [], []
            for start in range(0, len(rows), chunk):
                screen, vector, probs = batches.tensors(level, rows[start : start + chunk])
                kl, agree = kl_and_agreement(forward(screen, vector), probs)
                kls.append(kl.cpu())
                agrees.append(agree.cpu())
            out[level] = {
                "kl": float(torch.cat(kls).mean()),
                "agreement": float(torch.cat(agrees).mean()),
            }
    return out


def train(args) -> None:
    import torch

    config = RoutePPOConfig.load(args.config)
    # --levels may name levels outside the config (the level 4 route test adds l4 and l4m).
    levels = args.levels or [t.name for t in config.levels]
    folder = run_folder(args.run)
    data = load_data(folder, levels)
    shape = data[levels[0]]["screen_shape"]
    vector_size = data[levels[0]]["vectors"].shape[1]
    actions = data[levels[0]]["probs"].shape[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = folder / "results.jsonl"

    if not args.no_reference:
        from stable_baselines3 import PPO

        policy = PPO.load(Path(data[levels[0]]["student"]), device=device, n_steps=2).policy
        policy.set_training_mode(False)

        def generalist(screen, vector):
            # The policy's own preprocessing divides by 255; the batches are already scaled.
            return categorical(policy, {"screen": screen * 255.0, "vector": vector}).logits

        valid = Batches(data, True, device, 0)
        row = {
            "variant": "generalist",
            "checkpoint": Path(data[levels[0]]["student"]).name,
            "validation": measure(generalist, valid, args.eval_states),
        }
        print(json.dumps(row))
        with results.open("a") as f:
            f.write(json.dumps(row) + "\n")
        del policy

    for seed in args.seeds:
        for name in args.variants:
            variant = VARIANTS[name]
            torch.manual_seed(seed)
            model = make_student(variant, shape, vector_size, actions).to(device)
            params = sum(p.numel() for p in model.parameters())
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.steps)
            train_batches = Batches(data, False, device, seed)
            valid = Batches(data, True, device, 0)
            started = time.time()
            history = []
            for step in range(1, args.steps + 1):
                screen, vector, probs = train_batches.sample(args.batch_size)
                kl, _ = kl_and_agreement(model(screen, vector), probs)
                loss = kl.mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                schedule.step()
                if step % args.eval_every == 0 or step == args.steps:
                    model.eval()
                    point = {
                        "step": step,
                        "train": measure(model, Batches(data, False, device, 0), args.eval_states),
                        "validation": measure(model, valid, args.eval_states),
                        "seconds": round(time.time() - started),
                    }
                    model.train()
                    history.append(point)
                    # One line per evaluation, so a dashboard can follow the run live.
                    with (folder / "progress.jsonl").open("a") as f:
                        f.write(json.dumps({"variant": name, "seed": seed, **point}) + "\n")
                    mean = np.mean([v["agreement"] for v in point["validation"].values()])
                    print(
                        f"{name} seed {seed} step {step}: validation agreement {mean:.3f} "
                        f"({point['seconds']} s)",
                        flush=True,
                    )
            row = {
                "variant": name,
                "seed": seed,
                "params": params,
                "steps": args.steps,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "history": history,
                "train": history[-1]["train"],
                "validation": history[-1]["validation"],
            }
            with results.open("a") as f:
                f.write(json.dumps(row) + "\n")
            del model, optimizer
            torch.cuda.empty_cache()
    report(args)


# --- report ----------------------------------------------------------------------------------

# Decision rule, fixed before the test (user, 17 Dec 2026: "if it shows there is merit"):
# a wider network has merit if, averaged over the seeds, on the validation states it
#   (1) agrees with the teachers at least 2 points more often than `base`, averaged over the
#       levels, or
#   (2) has at least 15% lower KL than `base` on its worst level,
# and it is not worse than `base` by more than 1 point of agreement on any level.
# A wide network also learns faster: the rule counts only when `base` has stopped improving
# (validation agreement over the last quarter of the steps up by less than PLATEAU points).
# If not, the verdict is "run longer" (more --steps), not merit.
MIN_AGREEMENT_GAIN = 0.02
MIN_WORST_KL_DROP = 0.15
MAX_LEVEL_LOSS = 0.01
PLATEAU = 0.005


def late_gain(history: list[dict]) -> float:
    """Mean validation agreement gain over the last quarter of the steps."""
    last = history[-1]
    earlier = [p for p in history if p["step"] <= 0.75 * last["step"]]
    if not earlier:
        return float("inf")

    def mean(point: dict) -> float:
        return float(np.mean([v["agreement"] for v in point["validation"].values()]))

    return mean(last) - mean(earlier[-1])


def report(args) -> None:
    folder = run_folder(args.run)
    rows = [json.loads(x) for x in (folder / "results.jsonl").read_text().splitlines() if x]
    trained = [r for r in rows if r["variant"] != "generalist"]
    names = sorted({r["variant"] for r in trained}, key=list(VARIANTS).index)
    summary: dict[str, Any] = {}
    for name in names:
        own = [r for r in trained if r["variant"] == name]
        levels = list(own[0]["validation"])
        summary[name] = {
            "params": own[0]["params"],
            "seeds": [r["seed"] for r in own],
            "late_gain": float(np.mean([late_gain(r["history"]) for r in own])),
            **{
                part: {
                    level: {
                        key: float(np.mean([r[part][level][key] for r in own]))
                        for key in ("kl", "agreement")
                    }
                    for level in levels
                }
                for part in ("train", "validation")
            },
        }
    reference = [r for r in rows if r["variant"] == "generalist"]
    if reference:
        summary["generalist"] = {
            "validation": reference[-1]["validation"],
            "checkpoint": reference[-1].get("checkpoint"),
        }
    verdict = {}
    if "base" in summary and summary["base"]["late_gain"] >= PLATEAU:
        verdict["base"] = {"run_longer": True, "late_gain": round(summary["base"]["late_gain"], 4)}
    elif "base" in summary:
        base = summary["base"]["validation"]
        worst = max(base, key=lambda level: base[level]["kl"])
        for name in names:
            if name == "base":
                continue
            v = summary[name]["validation"]
            gain = float(np.mean([v[lv]["agreement"] - base[lv]["agreement"] for lv in base]))
            worst_drop = 1 - v[worst]["kl"] / base[worst]["kl"]
            loss = max(base[lv]["agreement"] - v[lv]["agreement"] for lv in base)
            merit = (gain >= MIN_AGREEMENT_GAIN or worst_drop >= MIN_WORST_KL_DROP) and (
                loss <= MAX_LEVEL_LOSS
            )
            verdict[name] = {
                "agreement_gain": round(gain, 4),
                "worst_level": worst,
                "worst_kl_drop": round(float(worst_drop), 4),
                "largest_level_loss": round(float(loss), 4),
                "merit": bool(merit),
            }
    summary["verdict"] = verdict
    (folder / "report.json").write_text(json.dumps(summary, indent=1))
    for name in [*names, "generalist"]:
        if name not in summary:
            continue
        v = summary[name]["validation"]
        cells = "  ".join(f"{lv} {v[lv]['agreement']:.3f}/{v[lv]['kl']:.3f}" for lv in v)
        print(f"{name:10s} agreement/KL (validation): {cells}")
    for name, v in verdict.items():
        print(f"{name}: {v}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("config", type=Path)
    c.add_argument("--samples", type=int, default=30000, help="states per level")
    c.add_argument("--envs", type=int, default=12)
    c.add_argument("--levels", nargs="*")
    c.add_argument("--checkpoint", help="generalist checkpoint file (default: latest)")
    c.add_argument("--force", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("config", type=Path)
    t.add_argument("--levels", nargs="*")
    t.add_argument("--variants", nargs="*", default=list(VARIANTS))
    t.add_argument("--seeds", nargs="*", type=int, default=[0, 1])
    t.add_argument("--steps", type=int, default=40000)
    t.add_argument("--batch-size", type=int, default=256)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--eval-every", type=int, default=5000)
    t.add_argument("--eval-states", type=int, default=3000, help="per level and set")
    t.add_argument("--no-reference", action="store_true")
    cr = sub.add_parser("collect-route")
    cr.add_argument("config", type=Path)
    cr.add_argument("--level", default="l4")
    cr.add_argument("--delays", type=int, default=1, help="route replays (start delay 0..N-1)")
    cr.add_argument("--validation-every", type=int, default=4)
    cr.add_argument("--block", type=int, default=32, help="validation block size (one replay)")
    cr.add_argument("--climb", type=int, nargs=2, default=[196, 345], help="mast climb waypoints")
    cr.add_argument("--student", required=True, help="generalist checkpoint for the reference")
    r = sub.add_parser("report")
    for p in (c, t, cr, r):
        p.add_argument("--run", help=f"run folder (default: {RUN_ID})")
    args = parser.parse_args()
    commands = {
        "collect": collect,
        "collect-route": collect_route,
        "train": train,
        "report": report,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
