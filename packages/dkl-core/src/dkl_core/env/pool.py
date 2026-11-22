"""WorkerPool: run episodes in parallel processes (spec Phase 2, Section 14.7).

Each worker owns one DKLEnv (with its own observers). Jobs are an episode
context plus either an open-loop gene list or a picklable policy. Results come
back in job order. At close, every worker hands its observer parts back and the
pool calls `Observer.merge` once per observer type.
"""

from __future__ import annotations

import multiprocessing as mp
import traceback
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from dkl_core.env.dkl_env import DKLEnv, PrefixCache, run_sequence
from dkl_core.env.observer import EpisodeContext, EpisodeResult

EnvFactory = Callable[[int], DKLEnv]
Policy = Callable[[Any], int]


@dataclass(frozen=True)
class Job:
    context: EpisodeContext
    genes: Sequence[tuple[int, int]] | None = None
    policy: Policy | None = None


def run_job(env: DKLEnv, job: Job, cache: PrefixCache | None = None) -> EpisodeResult:
    if job.genes is not None:
        return run_sequence(env, job.genes, job.context, cache=cache)
    if job.policy is None:
        raise ValueError("a job needs genes or a policy")
    observation, _ = env.reset(options={"context": job.context})
    while True:
        observation, _, terminated, truncated, info = env.step(job.policy(observation))
        if terminated or truncated:
            return env.result(info["stop"])


def _worker(
    worker_id: int, factory: EnvFactory, jobs: mp.Queue, results: mp.Queue, prefix_cache: bool
) -> None:
    env = factory(worker_id)
    cache = PrefixCache() if prefix_cache else None
    try:
        while (item := jobs.get()) is not None:
            index, job = item
            try:
                results.put(("result", index, run_job(env, job, cache)))
            except Exception:  # report and keep the worker alive
                results.put(("error", index, traceback.format_exc()))
        results.put(("parts", worker_id, env.close_observers()))
    finally:
        env.close()


class WorkerPool:
    def __init__(self, factory: EnvFactory, workers: int, prefix_cache: bool = False) -> None:
        # "spawn" gives every worker a clean interpreter: PyBoy state is never forked.
        context = mp.get_context("spawn")
        self._jobs: mp.Queue = context.Queue()
        self._results: mp.Queue = context.Queue()
        self._processes = [
            context.Process(
                target=_worker, args=(i, factory, self._jobs, self._results, prefix_cache)
            )
            for i in range(workers)
        ]
        for process in self._processes:
            process.start()
        self._closed = False

    def run(self, jobs: Sequence[Job]) -> list[EpisodeResult]:
        for index, job in enumerate(jobs):
            self._jobs.put((index, job))
        results: list[EpisodeResult | None] = [None] * len(jobs)
        for _ in jobs:
            kind, index, payload = self._results.get()
            if kind == "error":
                raise RuntimeError(f"job {index} failed in a worker:\n{payload}")
            results[index] = payload
        return [r for r in results if r is not None]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _ in self._processes:
            self._jobs.put(None)
        parts: dict[type, list[Any]] = defaultdict(list)
        for _ in self._processes:
            kind, _, payload = self._results.get()
            if kind == "parts":
                for observer_type, part in payload:
                    parts[observer_type].append(part)
        for process in self._processes:
            process.join()
        for observer_type, observer_parts in parts.items():
            observer_type.merge(observer_parts)

    def __enter__(self) -> WorkerPool:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
