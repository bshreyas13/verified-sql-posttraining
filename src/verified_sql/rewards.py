"""TRL GRPO-compatible reward adapter built on the deterministic SQLite verifier."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from verified_sql.verifier.evaluator import FixtureSpec, GoldCache, evaluate_sql
from verified_sql.verifier.executor import SandboxedExecutor


@dataclass(frozen=True)
class RewardBatchStats:
    count: int
    mean_reward: float
    parse_valid_rate: float
    exec_valid_rate: float
    timeout_count: int
    total_fixtures_checked: int
    total_verifier_sec: float


def _completion_to_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
        return str(last)
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def make_grpo_reward_fn(
    task_lookup: Callable[[str], dict[str, Any]],
    fixture_lookup: Callable[[str], Sequence[FixtureSpec]],
    *,
    reward_mode: str = "suite",
    fail_fast: bool = True,
    executor: SandboxedExecutor,
    gold_cache: GoldCache,
    allow_fence: bool = True,
    timeout_sec: float = 2.0,
    max_rows: int = 10_000,
    stats_history: list[RewardBatchStats] | None = None,
) -> Callable[..., list[float]]:
    if reward_mode not in ("single", "suite", "dense"):
        raise ValueError(f"Unsupported reward_mode: {reward_mode!r}")

    def _reward_fn(completions: list[Any], task_id: list[str], **kwargs: Any) -> list[float]:
        if len(completions) != len(task_id):
            raise ValueError(f"completions ({len(completions)}) and task_id ({len(task_id)}) length mismatch")

        rewards: list[float] = []
        parse_ok = 0
        exec_ok = 0
        timeouts = 0
        fixtures_checked = 0
        total_sec = 0.0

        for comp, tid in zip(completions, task_id):
            text = _completion_to_text(comp)
            task = task_lookup(tid)
            fixtures = fixture_lookup(tid)
            res = evaluate_sql(
                text,
                task,
                fixtures,
                reward_mode=reward_mode,
                fail_fast=fail_fast,
                executor=executor,
                gold_cache=gold_cache,
                allow_fence=allow_fence,
                timeout_sec=timeout_sec,
                max_rows=max_rows,
            )
            rewards.append(res.reward)
            if res.parse_valid:
                parse_ok += 1
            if res.exec_valid:
                exec_ok += 1
            if any(o.reason_code == "timeout" for o in res.per_fixture):
                timeouts += 1
            fixtures_checked += res.fixtures_checked
            total_sec += res.elapsed_sec

        n = len(rewards)
        if stats_history is not None and n > 0:
            stats_history.append(
                RewardBatchStats(
                    count=n,
                    mean_reward=sum(rewards) / n,
                    parse_valid_rate=parse_ok / n,
                    exec_valid_rate=exec_ok / n,
                    timeout_count=timeouts,
                    total_fixtures_checked=fixtures_checked,
                    total_verifier_sec=total_sec,
                )
            )
        return rewards

    _reward_fn.__name__ = f"verified_sql_reward_{reward_mode}"
    return _reward_fn
