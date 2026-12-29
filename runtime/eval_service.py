from __future__ import annotations
import json
import logging
import os
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
@dataclass
class SubmissionRecord:
    """A single submission record."""
    attempt: int
    raw_scores: Dict[str, Any]                     # full nested dict returned by the evaluator
    per_instance_improvement: Dict[str, float]     # {instance: improvement}
    aggregate_improvement: Optional[float]         # mean of per_instance, None if all missing


@dataclass
class TaskState:
    """Evaluation state for a single task."""
    task_name: str
    data_dir: Path                          # task package root directory
    out_dir: Optional[Path] = None          # host output directory (for writing submissions.jsonl)
    primary_table: Dict[str, Dict[str, Any]] = field(default_factory=dict)  # per-instance primary info
    submissions: List[SubmissionRecord] = field(default_factory=list)
    best_attempt: Optional[int] = None
    best_aggregate_improvement: Optional[float] = None
    start_time: Optional[float] = None      # task start time (time.time())
    timeout: Optional[int] = None           # task timeout in seconds
    lock: threading.Lock = field(default_factory=threading.Lock)
    # ---- pause the timer during evaluation ----
    total_paused: float = 0.0               # cumulative paused seconds
    active_evals: int = 0                   # current concurrent evaluations (>0 means paused)
    pause_start: Optional[float] = None     # start time of the current pause
    # ---- auto-skip on consecutive failures ----
    consecutive_failures: int = 0           # consecutive evaluation errors
    should_skip: bool = False               # consecutive failures >= threshold, signal solve.py to stop the container

    def pause_timer(self) -> None:
        """Called when an evaluation starts. The first concurrent evaluation records the pause start."""
        with self.lock:
            self.active_evals += 1
            if self.active_evals == 1:
                self.pause_start = time.time()

    def resume_timer(self) -> None:
        """Called when an evaluation ends. The last concurrent evaluation adds the pause duration."""
        with self.lock:
            self.active_evals -= 1
            if self.active_evals == 0 and self.pause_start is not None:
                self.total_paused += time.time() - self.pause_start
                self.pause_start = None

    def get_effective_elapsed(self) -> float:
        """Return the effective elapsed time with pauses subtracted."""
        with self.lock:
            if self.start_time is None:
                return 0.0
            raw = time.time() - self.start_time
            paused = self.total_paused
            if self.pause_start is not None:
                paused += time.time() - self.pause_start
            return max(0.0, raw - paused)

    def record(self, rec: SubmissionRecord) -> None:
        """Record an attempt and update best by max(aggregate_improvement)."""
        with self.lock:
            self.submissions.append(rec)
            if rec.aggregate_improvement is not None:
                if (self.best_aggregate_improvement is None
                        or rec.aggregate_improvement > self.best_aggregate_improvement):
                    self.best_aggregate_improvement = rec.aggregate_improvement
                    self.best_attempt = rec.attempt

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
_RANGE_RE = re.compile(
    r"^\s*~?\s*([-+]?\d+(?:\.\d+)?)\s*(?:to|-|–|—)\s*~?\s*([-+]?\d+(?:\.\d+)?)\s*$"
)
_BOUND_RE = re.compile(r"^[<>]=?\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)")
_MEAN_RE = re.compile(
    r"\bmean\s*=\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)", re.IGNORECASE
)


def _parse_one_score(value: Any, higher_is_better: bool) -> Optional[float]:
    """Parse a SOTA value string to a float point estimate (mean/typical).

    Accepts:
      - plain number: "10.6"
      - mean ± std:   "0.939 ± 0.002"   → 0.939
      - mean (std):   "11.5 (0.6)"      → 11.5
      - approximate:  "~0.734 ± 0.008"  → 0.734
      - range:        "~0.60 to ~0.95"  → higher_is_better ? 0.95 : 0.60
                      "0.85-0.97"       → same rule
      - bound:        "< 1.6"           → 1.6 (uses the bound itself)
      - explicit mean: "..., (mean=0.919)" → 0.919

    Returns None if no numeric point can be extracted.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    s = str(value).strip()
    if not s:
        return None
    # 1) explicit "mean=X" (handles cases like "..., (mean=0.919)")
    m = _MEAN_RE.search(s)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    # 2) Drop any parenthetical tail — usually stdev or narrative context.
    head = s.split("(")[0].strip()
    # 3) Strip leading "~" (approximate marker)
    core = head.lstrip("~").strip()
    # 4) Range "A to B" or "A-B": pick by direction (best of the range)
    rm = _RANGE_RE.match(core)
    if rm:
        try:
            lo = float(rm.group(1))
            hi = float(rm.group(2))
            return hi if higher_is_better else lo
        except ValueError:
            pass
    # 5) "< 1.6" / ">= 0.9" etc.: use the bound itself
    bm = _BOUND_RE.match(core)
    if bm:
        try:
            return float(bm.group(1))
        except ValueError:
            pass
    # 6) mean ± std: drop everything from the first ± onward
    if "±" in core:
        core = core.split("±", 1)[0].strip().lstrip("~").strip()
    # 7) Fallback: take the first leading float in the string
    nm = _NUM_RE.match(core)
    if nm:
        try:
            return float(nm.group(0))
        except ValueError:
            pass
    return None


def _best_sota(sota_score: Any, higher_is_better: bool) -> Optional[float]:
    """Extract the strongest value by direction from the sota_score field.

    sota_score may be a list / single dict / scalar / non-numeric string.
    Each candidate is parsed by _parse_one_score (supports ±, (…), ~, <, ranges, etc.);
    higher_is_better=True takes the max; False takes the min.
    """
    candidates: List[float] = []

    def _handle(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, dict) and "value" in item:
            v = _parse_one_score(item["value"], higher_is_better)
        else:
            v = _parse_one_score(item, higher_is_better)
        if v is not None:
            candidates.append(v)

    if isinstance(sota_score, list):
        for item in sota_score:
            _handle(item)
    else:
        _handle(sota_score)
    if not candidates:
        return None
    return max(candidates) if higher_is_better else min(candidates)


def _get_per_instance_primaries(
    metadata_path: Path, task_name: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    """Extract the primary metric info for each performance entry from metadata.json.

    Returns:
        (table, issues):
          table = {instance_name: {"metric", "higher_is_better", "sota"}}
          issues = textual list of specific problems (logged as warnings at registration)
        Instances missing sota_score, missing an is_primary metric, or with an
        unparsable sota are not added to the table.
    """
    issues: List[str] = []
    if not metadata_path.exists():
        issues.append(f"metadata.json does not exist: {metadata_path}")
        return ({}, issues)
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        issues.append(f"metadata.json failed to parse: {e}")
        return ({}, issues)
    table: Dict[str, Dict[str, Any]] = {}
    entries = metadata.get("performance_entries", [])
    if not entries:
        issues.append("metadata.performance_entries is empty")
        return ({}, issues)
    for entry in entries:
        instance = entry.get("dataset_name") or entry.get("instance_name")
        if not instance:
            issues.append("an entry in performance_entries is missing dataset_name")
            continue
        primary = next(
            (m for m in entry.get("metrics", []) if m.get("is_primary")),
            None,
        )
        if primary is None:
            issues.append(f"instance={instance}: no is_primary metric, skipped")
            continue
        metric_name = primary.get("name")
        if not metric_name:
            issues.append(f"instance={instance}: primary metric missing name, skipped")
            continue
        higher_is_better = primary.get("metric_direction") == "higher_is_better"
        sota = _best_sota(primary.get("sota_score"), higher_is_better)
        if sota is None:
            issues.append(
                f"instance={instance}, metric={metric_name}: sota_score missing or unparsable, skipped"
            )
            continue
        if sota == 0:
            issues.append(
                f"instance={instance}, metric={metric_name}: sota_score=0 cannot be normalized, skipped"
            )
            continue
        table[instance] = {
            "metric": metric_name,
            "higher_is_better": higher_is_better,
            "sota": sota,
        }
    return (table, issues)


def _find_metric_value(scores: Any, target_metric: str) -> Optional[float]:
    """Recursively search a nested dict for a value whose key matches target_metric.

    Name matching is fuzzy (strips _ - spaces, lowercases).
    """
    norm = lambda s: s.lower().replace("_", "").replace(" ", "").replace("-", "")
    target = norm(target_metric)

    def _recurse(obj: Any) -> Optional[float]:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if norm(str(k)) == target and isinstance(v, (int, float)) and not isinstance(v, bool):
                    return float(v)
            for v in obj.values():
                if isinstance(v, dict):
                    r = _recurse(v)
                    if r is not None:
                        return r
        return None

    return _recurse(scores)


def _compute_improvements(
    raw_scores: Dict[str, Any],
    primary_table: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, float], Optional[float]]:
    """Compute per-instance improvement and an aggregate score using AutoSOTA-style normalization.

    Per-instance: improvement = direction × (agent − sota) / |sota|
        higher_is_better → direction = +1, else −1
    Aggregation: mean over ALL primary instances. Failed instances (no finite
    score in the per-instance block) are penalized with a fixed
    failure_penalty = -1.0.

    Note: an earlier draft of this function accepted an `instance_history`
    parameter intended to derive a per-task adaptive penalty
    (`min(-1.0, task_internal_worst)`). That code was never wired up — the
    caller never passed history — so the effective penalty was always -1.0.
    The dead branch and parameter were removed from the public evaluation
    pipeline; behavior
    is unchanged from prior batches because the live code path always took
    the -1.0 default.

    BUG FIX (kept from prior version): no global fallback
    `_find_metric_value(raw_scores, ...)` when an instance block has no
    score, which would otherwise cause sibling-instance score leaks
    ("cross-instance leak").

    Returns:
        (per_instance_improvement, aggregate_improvement)
        aggregate_improvement is None only if primary_table is empty.
    """
    import math as _math
    failure_penalty = -1.0

    per_instance: Dict[str, float] = {}
    for instance, info in primary_table.items():
        sota = info["sota"]
        if sota == 0:
            continue
        # Block-only lookup; NO global fallback (fixes cross-instance leak)
        instance_block = raw_scores.get(instance) if isinstance(raw_scores, dict) else None
        score = _find_metric_value(instance_block, info["metric"]) if instance_block is not None else None
        if score is None or not isinstance(score, (int, float)) or isinstance(score, bool) or not _math.isfinite(score):
            per_instance[instance] = failure_penalty
            continue
        direction = 1.0 if info["higher_is_better"] else -1.0
        per_instance[instance] = direction * (score - sota) / abs(sota)
    if not per_instance:
        return ({}, None)
    aggregate = sum(per_instance.values()) / len(per_instance)
    return (per_instance, aggregate)
