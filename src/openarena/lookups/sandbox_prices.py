# License Apache 2.0: (c) 2026 Atena-Reply

"""What a Harbor sandbox costs while it runs, from its provider's public rates.

One row per provider (`RATES`): USD per vCPU-second, per GiB-second of
memory and of disk, per second of each GPU type it prices, the size a
sandbox gets when its task asks for none, and where and on which day the
rates were read, which names their version. Update a row when the provider's
page changes, with the new day. No provider read so far charges a fee per
sandbox or bills a minimum duration, so neither has a field.

A trial's sandbox costs the seconds it lived times its size at its
provider's rate (`sandbox_spend`). The local Docker costs nothing. A sandbox
the table cannot price (a provider with no row, a GPU type with no rate, a
size neither the task nor the row gives) is said to be unpriced, never free.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SandboxRate:
    vcpu_second: float  # USD per vCPU (or the core the provider is asked for) per second
    gib_second: float  # USD per GiB of memory per second
    default_cpus: float | None  # what the provider gives a task that asks for no CPUs
    default_memory_mb: int | None  # and no memory
    source: str
    read_on: str  # the day the rates were read: their version
    disk_gib_second: float = 0.0  # USD per GiB of disk per second; 0 where disk is free
    default_disk_mb: int | None = None
    gpu_second: dict[str, float] = field(default_factory=dict)  # USD per GPU per second, by type, lowercase


RATES: dict[str, SandboxRate] = {
    "docker": SandboxRate(0.0, 0.0, None, None, "the local Docker: no bill", "2026-12-01"),
    # Disk free, no fee per sandbox, a paused sandbox not billed. The default size is the pricing page's
    # ("2 vCPUs and 4 GiB of RAM"); E2B's billing FAQ says 512 MiB, so a task that sizes itself is priced exactly.
    "e2b": SandboxRate(0.000014, 0.0000045, 2, 4096, "https://e2b.dev/pricing", "2026-12-01"),
    # $0.0504 per vCPU-hour, $0.0162 per GiB-hour, disk $0.000108 per GiB-hour (the page frees the first 5 GiB, not
    # applied here: a sandbox does not know what its organisation used). Default 1 vCPU, 1 GB, 3 GiB
    # (docs/en/sandboxes). Its GPUs are listed at preemptible prices only: a GPU sandbox stays unpriced.
    "daytona": SandboxRate(
        0.000014, 0.0000045, 1, 1024, "https://www.daytona.io/pricing", "2026-12-01",
        disk_gib_second=0.00000003, default_disk_mb=3072,
    ),
    # Sandboxes are billed at the non-preemptible rates: per physical core (Harbor's `cpus` is what Modal is asked
    # for) and per GiB; no disk price; GPUs at the standard per-second list. No default size is published.
    "modal": SandboxRate(
        0.00003942, 0.00000667, None, None, "https://modal.com/pricing", "2026-12-01",
        gpu_second={
            "b300": 0.001972, "b200": 0.001736, "h200": 0.001261, "h100": 0.001097, "rtx-pro-6000": 0.000842,
            "a100-80gb": 0.000694, "a100-40gb": 0.000583, "a100": 0.000583, "l40s": 0.000542, "a10": 0.000306,
            "a10g": 0.000306, "l4": 0.000222, "t4": 0.000164,
        },
    ),
    # Per CPU-second and per GB-second of memory and of devbox storage ("No minimums"); no GPU price and no default
    # size published.
    "runloop": SandboxRate(
        0.00003, 0.000007, None, None, "https://www.runloop.ai/pricing", "2026-12-01",
        disk_gib_second=0.0000000951,
    ),
}


def sandbox_spend(
    provider: str, seconds: float, cpus: float | None, memory_mb: int | None,
    storage_mb: int | None = None, gpus: int = 0, gpu_type: str | None = None,
) -> dict[str, Any]:
    """What a sandbox of `provider` of that size (None: the provider's default) cost over `seconds`, with what it was
    computed from; `usd` None and `unpriced` with `why` when the table cannot price it.
    """
    rate = RATES.get(provider)
    seconds = max(seconds, 0.0)
    cpus = cpus or (rate.default_cpus if rate else None)
    memory_mb = memory_mb or (rate.default_memory_mb if rate else None)
    line: dict[str, Any] = {"provider": provider, "seconds": round(seconds, 1), "cpus": cpus,
                            "memory_gib": round(memory_mb / 1024, 3) if memory_mb else None}
    disk_mb = storage_mb or (rate.default_disk_mb if rate else None)
    # Disk on the line where it is priced, and wherever it is known with no rates: an unpriced line keeps its whole size.
    if (rate and rate.disk_gib_second) or (rate is None and disk_mb):
        line["disk_gib"] = round(disk_mb / 1024, 3) if disk_mb else None
    if gpus:
        line.update(gpus=gpus, gpu_type=gpu_type)
    gpu = (gpu_type or "").strip().lower()
    # A provider whose every rate is 0 (the local Docker) is free, whatever the sandbox holds, GPUs included.
    free = rate is not None and not (rate.vcpu_second or rate.gib_second or rate.disk_gib_second or rate.gpu_second)
    why = (
        f"no rates for {provider}" if rate is None
        else f"no price for {gpus} GPU of type {gpu_type or 'any'} on {provider}" if gpus and not free and gpu not in rate.gpu_second
        else "the sandbox's size is not known" if (
            (rate.vcpu_second and not cpus) or (rate.gib_second and not memory_mb) or (rate.disk_gib_second and not disk_mb)
        )
        else None
    )
    if rate is not None:
        line["rates"] = f"{provider}@{rate.read_on}"
    if why:
        return {**line, "usd": None, "unpriced": True, "why": why}
    usd = seconds * (
        (cpus or 0) * rate.vcpu_second + (memory_mb or 0) / 1024 * rate.gib_second
        + (disk_mb or 0) / 1024 * rate.disk_gib_second + (gpus * rate.gpu_second[gpu] if gpus and not free else 0)
    )
    return {**line, "usd": round(usd, 8)}
