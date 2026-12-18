# License Apache 2.0: (c) 2026 Atena-Reply

"""`answer_accuracy` — every field of the answer graded by the metric its type calls for, then averaged.

The framework's deterministic graders (token-Jaccard `Accuracy`, and the
`BinaryAccuracy` / `CategoricalAccuracy` pair) are metrics, not rewards. This
reward routes each field of the target to one of them, or to exact equality
for a number, and averages the fields' scores:

- a field with a schema (`output_schema`) is routed by what it declares:
  an `enum` or `const` (or an array of them) is categorical, a `boolean` is
  binary, a `number` or `integer` is exact, anything else is text;
- a field without one is routed by its value: a bool is binary, a number is
  exact, the rest is text (token-Jaccard).

Text is compared as a set of words: it is lower-cased, its ASCII punctuation is
dropped (a point between two digits stays, so `4.2` is not `42`; a comma
between digits does not, so `4,2` is `42`), and the words `a`, `an`, `the`, `of`
and `is` are removed. Typographic quotes, dashes and the ellipsis character
stay. Case, punctuation, word order and repeated words do not count, so a
one-word answer is not an exact match (`Paris` and `paris` score 1.0): use
`exact_match` when the spelling matters, and type a number as a number.

The accuracy family rather than F1, so a correct negative (a `False`, an
absent label) scores 1.0; Jaccard-based, so a multi-token or multi-label
field keeps partial credit. A field holding objects (a nested answer, a list
of tool calls) is compared whole.

```yaml
reward:
  name: answer_accuracy
  in_mask: [verdict, label]   # the fields to grade; all of the target's otherwise
  out_mask: [id]              # names left out at every level, a tool call's id say
```

The score is in [0, 1]. Each field is graded by a fresh metric, so concurrent
scoring shares no state.
"""

from __future__ import annotations

import math
import re

import synalinks
from synalinks.src.backend import JsonDataModel
from synalinks.src.backend.common.json_utils import in_mask_json, out_mask_json
from synalinks.src.rewards.reward import Reward

# The framework's text normalisation deletes every punctuation mark, so "4.2" would read as "42".
# A point between two digits is swapped for this character, which it keeps, before the text is graded.
DECIMAL_POINT = re.compile(r"(?<=\d)\.(?=\d)")
KEPT_POINT = "\u2024"  # ONE DOT LEADER: not in `string.punctuation`

# The grader of each kind of field; `numeric` is exact equality, which no token metric gives.
GRADERS = {
    "categorical": synalinks.metrics.CategoricalAccuracy,
    "binary": synalinks.metrics.BinaryAccuracy,
    "text": synalinks.metrics.Accuracy,
}


def kind_of(declared, value) -> str:
    """`categorical`, `binary`, `numeric` or `text`: what the field's schema says when it has one, else what its value is."""
    if isinstance(declared, dict):
        items = declared.get("items")
        if {"enum", "const"} & declared.keys() or (isinstance(items, dict) and {"enum", "const"} & items.keys()):
            return "categorical"
        return {"boolean": "binary", "number": "numeric", "integer": "numeric"}.get(declared_type(declared), "text")
    if isinstance(value, bool):
        return "binary"
    return "numeric" if isinstance(value, (int, float)) else "text"


def declared_type(declared: dict) -> str | None:
    """The one type a field's schema declares, `null` aside: `["string", "null"]` is a nullable string; anything else is no one type."""
    kind = declared.get("type")
    if isinstance(kind, list):
        kinds = {k for k in kind if k != "null"}
        return kinds.pop() if len(kinds) == 1 and isinstance(next(iter(kinds)), str) else None
    return kind if isinstance(kind, str) else None


def keep_decimal_points(value):
    """`value` with the point of every number kept through the text normalisation, at any depth of a list or an object; a string or a float is read as text (a nested float too), the rest is left as it is."""
    if isinstance(value, dict):
        return {key: keep_decimal_points(item) for key, item in value.items()}
    if isinstance(value, list):
        return [keep_decimal_points(item) for item in value]
    return DECIMAL_POINT.sub(KEPT_POINT, str(value)) if isinstance(value, (str, float)) else value


def bounded(score: float) -> float:
    """A score in [0, 1]; NaN (nothing to compare) counts as 0."""
    return 0.0 if math.isnan(score) else min(1.0, max(0.0, score))


def scalar(result) -> float:
    """A metric's result as one number: a per-field list is averaged, nothing is 0."""
    if result is None:
        return 0.0
    if isinstance(result, (list, tuple)):
        return sum(float(v) for v in result) / len(result) if result else 0.0
    return float(result)


class AnswerAccuracy(Reward):
    """Fields scored by type, averaged; use when partial credit across fields counts, no judge.

    Args:
        schema: Optional. The `output_schema` (JSON Schema) each field is
            routed by; a field it does not declare is routed by its value.
        in_mask / in_mask_pattern: The fields to grade, by name or by
            pattern; every field of the target otherwise.
        out_mask / out_mask_pattern: Names left out of the comparison, at
            every level.
        name: The reward instance's name.
        description (str): What the reward is for; this docstring's first line by default.
    """

    def __init__(self, schema=None, in_mask=None, out_mask=None, in_mask_pattern=None, out_mask_pattern=None, name="answer_accuracy", description=None):
        # The masks are applied here, not by the base class: it masks at every level, which would empty a nested answer.
        super().__init__(name=name, description=description)
        self.schema = schema
        self.keep, self.keep_pattern = in_mask, in_mask_pattern
        self.drop, self.drop_pattern = out_mask, out_mask_pattern

    def fields(self, target: dict) -> list[str]:
        """The target's fields to grade: what the in-mask keeps, less what the out-mask drops."""
        chosen = target
        if self.keep or self.keep_pattern:
            chosen = in_mask_json(chosen, mask=self.keep, pattern=self.keep_pattern)
        if self.drop or self.drop_pattern:
            chosen = out_mask_json(chosen, mask=self.drop, pattern=self.drop_pattern)
        return list(chosen)

    def _without_dropped(self, data: dict) -> dict:
        return out_mask_json(data, mask=self.drop, pattern=self.drop_pattern) if self.drop or self.drop_pattern else data

    async def call(self, y_true, y_pred):
        if y_true is None or y_pred is None:
            return 0.0
        target, answer = y_true.get_json() or {}, y_pred.get_json() or {}
        fields = self.fields(target)
        if not fields:
            return 0.0
        declared = (self.schema.get("properties") or {}) if isinstance(self.schema, dict) else {}
        by_kind: dict[str, list[str]] = {}
        for field in fields:
            by_kind.setdefault(kind_of(declared.get(field), target[field]), []).append(field)

        weighted = 0.0
        for kind, names in by_kind.items():
            if kind == "numeric":
                score = sum(1.0 for name in names if name in answer and answer[name] == target[name]) / len(names)
            else:
                score = await self._grade(kind, names, declared, self._without_dropped(target), self._without_dropped(answer))
            weighted += score * len(names)
        return bounded(weighted / len(fields))

    async def _grade(self, kind: str, names: list[str], declared: dict, target: dict, answer: dict) -> float:
        """The kind's grader over the named fields alone, each field's value whole (a metric's own in-mask would hollow out a nested one)."""
        shape = {"type": "object", "properties": {name: declared.get(name) or {} for name in names}}

        def only(data):
            chosen = {name: data[name] for name in names if name in data}
            return JsonDataModel(schema=shape, json=keep_decimal_points(chosen) if kind == "text" else chosen)

        grader = GRADERS[kind](in_mask=[], average="macro")
        return scalar(await grader(only(target), only(answer)))

    def get_config(self):
        return {
            "schema": self.schema,
            "in_mask": self.keep,
            "out_mask": self.drop,
            "in_mask_pattern": self.keep_pattern,
            "out_mask_pattern": self.drop_pattern,
            "name": self.name,
            "description": self.description,
        }

    @classmethod
    def from_config(cls, config):
        return cls(**config)
