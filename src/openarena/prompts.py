# License Apache 2.0: (c) 2026 Atena-Reply

"""A `prompt_template` of a dataset's block or of a judge, rendered as a row's templates are (`rendering`).

Its values are the program's, not a row's: it is rendered once, and kept.
"""

import synalinks
from synalinks.src import tree
from synalinks.src.rewards.rubrics_as_judge import default_rubrics_prompt_template

from openarena.rendering import RenderError, render_prompt


def bound_prompts(program) -> None:
    """Have each `prompt_template` of a compiled program and of its judges rendered by `rendering.render_prompt`: once, here,
    so that one past a limit fails before a call, and again only when its values change. Any other error is left to that call:
    it may bring what is missing here, as an agent's does the `messages` of its input."""
    defaults = (synalinks.default_prompt_template(), synalinks.default_agent_prompt_template(), default_rubrics_prompt_template())
    metrics = tree.flatten(getattr(getattr(program, "_compile_metrics", None), "_user_metrics", None) or [])
    scorers = [getattr(program, "reward", None), *(getattr(metric, "_fn", None) for metric in metrics)]
    judges = [getattr(getattr(scorer, "reward", scorer), "program", None) for scorer in scorers]  # `AnswerFields` holds its reward
    for module in [m for one in (program, *judges) if one is not None for m in one._flatten_modules()]:
        if not isinstance(module, synalinks.Generator) or module.prompt_template in defaults:
            continue
        module._render_system_message = _system_message(module)
        inputs = None
        if module.use_inputs_schema:
            schema = getattr(module, "row_schema", None)  # a `tools:` dataset's row, before its tools joined it
            inputs = synalinks.SymbolicDataModel(schema=schema) if schema else program.inputs[0]
        try:
            module._render_system_message(inputs)
        except RenderError:
            raise
        except Exception:  # noqa: BLE001 - whatever a template raises
            pass


def _system_message(module):
    """`Generator._render_system_message` for `module`, with the same values."""
    last = None

    def render(inputs):
        nonlocal last
        values = _plain({
            **module.prompt_variables,
            "inputs_schema": inputs.get_schema() if module.use_inputs_schema else None,
            "outputs_schema": module.schema if module.use_outputs_schema else None,
            "examples": [(example.get("inputs"), example.get("outputs")) for example in module.state.get("examples")],
            "instructions": module.state.get("instructions"),
        })
        if last is None or last[0] != values:
            last = values, render_prompt(module.prompt_template, values)
        return synalinks.ChatMessage(role="system", content=last[1])

    return render


def _plain(value):
    """`value` in dicts, lists and tuples of Python's own: a module keeps its own kind, which cannot be copied to another process."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return (tuple if isinstance(value, tuple) else list)(map(_plain, value))
    return value
