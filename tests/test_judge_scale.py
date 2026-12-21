# License Apache 2.0: (c) 2026 Atena-Reply

"""A judge grades on one stated scale (ABC-161).

A judge's answer schema takes one scale: 0.0 to 1.0 for `lm_as_judge` and the panel, a 1 to 20 rating for the agent judges. Instructions
written by the user replace the framework's default ones, which are the only place the prompt says so, so "da 1 a 5" was the only scale the
judge was told of. These tests read what is posted to the model.
"""

import asyncio
import json

import litellm
import pytest
from synalinks.src.backend import JsonDataModel

from openarena.rewards import _FLOAT_SCALE_JUDGES, _REWARD_TYPES, SCALE_ADVICE, get

ITALIAN = "Assegna un voto da 1 a 5 alla risposta."


@pytest.fixture
def prompts(monkeypatch):
    """The system prompt of every call a judge makes to its model: nothing leaves the machine."""
    seen: list[str] = []

    async def acompletion(*args, **kwargs):
        seen.append(
            " ".join(
                m["content"]
                for m in kwargs["messages"]
                if m["role"] == "system" and isinstance(m["content"], str)
            )
        )
        content = json.dumps({"critique": "fine", "reward": 0.75})
        return litellm.ModelResponse(
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": content},
                }
            ],
            model="x",
        )

    monkeypatch.setattr(litellm, "acompletion", acompletion)
    return seen


def _score(judge) -> float:
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    gold, pred = (
        JsonDataModel(json={"answer": a}, schema=schema) for a in ("4", "four")
    )
    return float(asyncio.run(judge(gold, pred)))


def _judge(**config):
    return get({"name": "lm_as_judge", "language_model": "openai/gpt-4o", **config})


def test_a_judge_told_to_grade_from_1_to_5_is_also_told_the_scale_it_answers_on(
    prompts,
):
    _score(_judge(instructions=ITALIAN))
    [prompt] = prompts
    assert ITALIAN in prompt
    assert "a float between 0.0 and 1.0, 0.0 being very bad and 1.0 very good" in prompt
    assert "another scale" in prompt


def test_a_judge_with_no_instructions_says_its_scale_once_as_the_framework_does(
    prompts,
):
    _score(_judge())
    [prompt] = prompts
    assert prompt.count("between 0.0 and 1.0") == 1
    assert "another scale" not in prompt


def test_the_advice_follows_the_instructions_of_the_panel_too(prompts):
    panel = get(
        {
            "name": "multi_judge_panel",
            "panel_language_models": ["openai/a"],
            "smart_language_model": "openai/b",
            "instructions": ITALIAN,
        }
    )
    _score(panel)
    assert prompts and all(ITALIAN in p and "between 0.0 and 1.0" in p for p in prompts)


def test_only_the_judges_answering_on_a_0_to_1_float_are_advised():
    """The agent judges answer on a 1 to 20 rating and a rubric judge on its rubric's: a 0 to 1 sentence would contradict their schema."""
    advised = {name for name, cls in _REWARD_TYPES.items() if issubclass(cls, _FLOAT_SCALE_JUDGES)}
    assert advised == {"lm_as_judge", "multi_judge_panel"}
    rubric = get({"name": "faithfulness", "language_model": "openai/gpt-4o", "instructions": ITALIAN})
    assert SCALE_ADVICE not in rubric.program.instructions


def test_the_advice_is_said_once_when_the_instructions_already_carry_it():
    judge = _judge(instructions=f"{ITALIAN}\n\n{SCALE_ADVICE}")
    assert judge.program.instructions.count(SCALE_ADVICE) == 1
