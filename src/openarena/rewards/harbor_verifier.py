# License Apache 2.0: (c) 2026 Atena-Reply

"""`harbor_verifier`: what a Harbor task's own tests wrote.

A Harbor task folder scores itself: after the agent, Harbor's verifier runs
its `tests/`, which write `/logs/verifier/reward.txt` (one number) or
`reward.json` (named numbers). The Harbor program reads them back into the
prediction (`HarborTrajectory.rewards`); `key` picks one there, `reward` by
default, and no expected answer is needed.

The tests are the task author's, so as a dataset's reward what they wrote is
held to the reward's range: a trial whose verifier wrote nothing scores 0, so
does a value that is not a finite number, and one outside [0, 1] is clamped
to it, the last two with a warning naming the task's mistake. A NaN or an 11
left as it is would skew the cell's mean and the leaderboard.

Named under `metrics:`, it keeps the value as written, on the author's own
scale (a score out of 100, a count of turns), and averages the trials that
wrote one (`VerifierMetric`).

```yaml
rewards:
  verifier:
    type: harbor_verifier
```
"""

import logging
import math

import synalinks
from synalinks.src.rewards.reward import Reward

log = logging.getLogger(__name__)


def _written(y_pred, key, then) -> float | None:
    """The finite number the verifier wrote under `key`, or None. A NaN or an infinity is said, with what happens `then`."""
    if y_pred is None:
        return None
    raw = ((y_pred.get_json() or {}).get("rewards") or {}).get(key)
    try:
        value = float(raw)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        log.warning("harbor verifier: %r is %r, not a number; %s (fix the task's tests/test.sh)", key, raw, then)
        return None
    return value


class HarborVerifier(Reward):
    """The Harbor task's own tests score the agent; use for Harbor tasks, not answers to compare."""

    def __init__(self, key="reward", name="harbor_verifier", description=None, in_mask=None, out_mask=None, in_mask_pattern=None, out_mask_pattern=None):
        super().__init__(name=name, description=description)
        self.key = key
        self.in_mask = in_mask
        self.out_mask = out_mask
        self.in_mask_pattern = in_mask_pattern
        self.out_mask_pattern = out_mask_pattern

    async def call(self, y_true, y_pred):
        value = _written(y_pred, self.key, "scored 0")
        if value is None:
            return 0.0
        if not 0.0 <= value <= 1.0:
            clamped = min(1.0, max(0.0, value))
            log.warning("harbor verifier: %r is %r, outside [0, 1]; scored %g (fix the task's tests/test.sh)", self.key, value, clamped)
            return clamped
        return value

    def get_config(self):
        return {
            "key": self.key,
            "name": self.name,
            "description": self.description,
            "in_mask": self.in_mask,
            "out_mask": self.out_mask,
            "in_mask_pattern": self.in_mask_pattern,
            "out_mask_pattern": self.out_mask_pattern,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)


class VerifierMetric(synalinks.metrics.Mean):
    """`harbor_verifier` under `metrics:`: what the verifier wrote under `key`, as written, averaged over the trials.

    A trial that wrote no number is left out, so a cell none of whose trials wrote one has no value. `missing`, a
    number, counts such a trial in instead: an objective's 0, since the sweep adds objectives up and cannot take none.
    """

    def __init__(self, key="reward", name="harbor_verifier", missing=None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.key = key
        self.missing = missing

    async def update_state(self, y_true, y_pred):
        then = "left out" if self.missing is None else f"counted as {self.missing:g}"
        value = _written(y_pred, self.key, then)
        if value is None:
            value = self.missing
        if value is not None:
            # Summed here: the framework's mean rounds to float32, and 16777217 turns would read 16777216.
            stats = self.total_with_count
            stats.update({"total": stats.get("total") + value, "count": stats.get("count") + 1})

    def result(self):
        count = self.total_with_count.get("count")
        return self.total_with_count.get("total") / count if count else None

    def get_config(self):
        return {**super().get_config(), "key": self.key, "missing": self.missing}
