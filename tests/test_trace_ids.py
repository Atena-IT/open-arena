# License Apache 2.0: (c) 2026 Atena-Reply

"""Two seeded processes never share a trace or span id, in MLflow or in the trace destinations (ABC-129).

OpenTelemetry's default id generator draws from Python's global `random`, which
`import synalinks`, `synalinks.set_seed` and any `random.seed` reset: every
process would then issue the same ids, and MLflow merges the runs' traces.
"""

import subprocess
import sys

# One process: tracing on against a local store, both generators seeded on purpose, one MLflow span
# and one span of the destinations' provider.
_SEEDED_RUN = """
import os, random, sys
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///" + sys.argv[1].replace(os.sep, "/")
import mlflow, synalinks
from openarena.hooks.otel import Destination, TraceConfig, provider_for
from openarena.programs.observability import enable_observability

assert enable_observability("ids")
synalinks.set_seed(42)
random.seed(42)
with mlflow.start_span("cell") as root, mlflow.start_span("call") as child:
    pass
destination = Destination("nowhere", "http://127.0.0.1:9/v1/traces", (), lambda run: {})
context = provider_for(TraceConfig((destination,))).get_tracer("t").start_span("s").get_span_context()
print(root.trace_id, child.span_id, context.trace_id, context.span_id)
"""


def test_seeded_processes_never_share_trace_or_span_ids(tmp_path):
    runs = [
        subprocess.run(
            [sys.executable, "-c", _SEEDED_RUN, str(tmp_path / f"{n}.db")],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()[-4:]
        for n in range(2)
    ]
    for kind, first, second in zip(
        ("MLflow trace", "MLflow span", "OTel trace", "OTel span"), *runs
    ):
        assert first != second, f"{kind} id {first} issued by both processes"
