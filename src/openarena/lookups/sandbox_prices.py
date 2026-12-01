# License Apache 2.0: (c) 2026 Atena-Reply

"""What a Harbor sandbox costs while it runs, from its provider's public rates.

One row per provider (`RATES`): USD per vCPU-second and per GiB-second, the
size a sandbox gets when its task asks for none, and where and on which day
the rates were read, which names their version. Update a row when the
provider's page changes, with the new day.

A trial's sandbox costs the seconds it lived times its CPUs and memory at its
provider's rate (`sandbox_spend`). The local Docker costs nothing. A provider
with no row is not priced: unknown is not free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SandboxRate:
    vcpu_second: float  # USD per vCPU per second
    gib_second: float  # USD per GiB of memory per second
    default_cpus: float | None  # what the provider gives a task that asks for no CPUs
    default_memory_mb: int | None  # and no memory
    source: str
    read_on: str  # the day the rates were read: their version


RATES: dict[str, SandboxRate] = {
    "docker": SandboxRate(0.0, 0.0, None, None, "the local Docker: no bill", "2026-12-01"),
    # Disk free, no fee per sandbox, a paused sandbox not billed. The default size is the pricing page's
    # ("2 vCPUs and 4 GiB of RAM"); E2B's billing FAQ says 512 MiB, so a task that sizes itself is priced exactly.
    "e2b": SandboxRate(0.000014, 0.0000045, 2, 4096, "https://e2b.dev/pricing", "2026-12-01"),
}


def sandbox_spend(provider: str, seconds: float, cpus: float | None, memory_mb: int | None) -> dict[str, Any] | None:
    """What a sandbox of `provider` with `cpus` and `memory_mb` (None: the provider's default) cost over `seconds`,
    with what it was computed from; None for a provider with no rates.
    """
    rate = RATES.get(provider)
    if rate is None:
        return None
    cpus = cpus or rate.default_cpus
    memory_mb = memory_mb or rate.default_memory_mb
    gib = (memory_mb or 0) / 1024
    usd = max(seconds, 0.0) * ((cpus or 0) * rate.vcpu_second + gib * rate.gib_second)
    return {
        "provider": provider, "seconds": round(max(seconds, 0.0), 1), "cpus": cpus, "memory_gib": round(gib, 3),
        "rates": f"{provider}@{rate.read_on}", "usd": round(usd, 8),
    }
