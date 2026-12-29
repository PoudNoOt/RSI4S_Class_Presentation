from __future__ import annotations
import math
import time

import eval_service

# Host time lost to failed provider attempts (safety blocks, dropped streams, outages, token
# stalls, backoff) is returned to the shared research clock, at most this much per run so a long
# outage still ends the run. Introduced 2026-11-07; earlier runs counted that time as research.
INFRASTRUCTURE_EXCLUSION_LIMIT_SECONDS = 3600


class Evaluation:
    # Class defaults: protocol adapters with their own __init__ inherit them.
    infrastructure_excluded_seconds = 0.0        # returned to the research clock
    infrastructure_post_research_seconds = 0.0   # returned to post-research stage clocks

    def wall_remaining(self):
        return max(0, self.wall_deadline - time.monotonic()) if self.wall_deadline is not None else float('inf')

    def remaining(self):
        return max(0, min(self.state.timeout - self.state.get_effective_elapsed(), self.wall_remaining()))

    def exclude_infrastructure_time(self, seconds, *, research=True):
        """Return seconds lost to failed provider attempts, within the per-run limit.

        Research time moves every research clock together: the official solve timer (as a pause),
        the wall cap and any protocol ledger deadline. Post-research stages own their clocks;
        their share is only counted here. Returns the seconds actually returned."""
        used = self.infrastructure_excluded_seconds + self.infrastructure_post_research_seconds
        credited = max(0.0, min(float(seconds), INFRASTRUCTURE_EXCLUSION_LIMIT_SECONDS - used))
        if credited <= 0:
            return 0.0
        if research:
            with self.state.lock:
                self.state.total_paused += credited
            if self.wall_deadline is not None:
                self.wall_deadline += credited
            self.extend_research_deadline(credited)
            self.infrastructure_excluded_seconds += credited
        else:
            self.infrastructure_post_research_seconds += credited
        return credited

    def extend_research_deadline(self, seconds):
        """Protocols that store their own research deadline move it here."""

    def infrastructure_time(self):
        return dict(research_seconds=self.infrastructure_excluded_seconds,
                    post_research_seconds=self.infrastructure_post_research_seconds,
                    limit_seconds=INFRASTRUCTURE_EXCLUSION_LIMIT_SECONDS)

def valid_score(result, primary):
    """Require finite measured metrics; active validation may cover a subset."""
    raw = result.get('raw_scores', {})
    active = result.get('benchmark_protocol') == 'naturebench-active'
    if active:
        if not isinstance(raw, dict) or not raw or set(raw)-set(primary):
            return False
        primary = {instance:primary[instance] for instance in raw}
    for instance, info in primary.items():
        value = eval_service._find_metric_value(raw.get(instance), info['metric'])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return False
    aggregate = result.get('aggregate_improvement')
    if active:
        audit = result.get('training_audit', {})
        if audit.get('status') != 'passed' or any(audit.get(k) != 0 for k in ('sample_id_overlap','group_id_overlap')):
            return False
    return bool(primary) and type(aggregate) in (float, int) and math.isfinite(aggregate)
