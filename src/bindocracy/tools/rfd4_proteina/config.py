"""RFD4-Proteina's authored configuration.

Every value the harness owns is a Hydra `key=value` override, so there is no driver and nothing
here is rendered per task. What this file is for instead is the set of RFD4 defaults that are wrong
for a campaign: four of them are silent rather than loud, so each is a required or
explicitly-defaulted field with the reason beside it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from bindocracy.config.models import ConfigModel, ToolConfig


class RFD4ProteinaSpecConfig(ConfigModel):
    """RFD4 is driven by a condition-spec YAML, and it carries the science.

    The target structure, the contig (and so the binder length), the epitope and every other
    condition live in that one file -- `rfd4-generate` takes it as `inputs=` and has no flag that
    can override anything inside it. It is archived per run and run from the archive, exactly as
    BoltzGen's spec and PXDesign's input spec are.
    """

    template: Path
    # Filled from `template` at load so the stored JSON holds the specification itself, not a path
    # to it. Authors leave it out; a recovered config carries it and still validates.
    contents: dict | None = None

class RFD4ProteinaSamplingConfig(ConfigModel):
    """What one task draws, and what makes two tasks differ.

    RFD4 applies no filter of its own, so this is also exactly how many rows
    `per_example_metrics.csv` will have: designs requested and designs produced are the same
    question here, unlike PXDesign or BoltzGen.
    """

    jobs: int = Field(default=1, gt=0)
    # `num_replicates`.
    designs_per_job: int = Field(gt=0)
    # How many designs share one forward pass. Raising it is the main throughput knob and the main
    # consumer of VRAM: 8 was measured on an 80 GB H100 for a 276-token complex.
    batch_size: int = Field(default=1, gt=0)
    # Passed as `seed=`. RFD4's own default is null, which seeds from `time.time()` and makes a run
    # unreproducible; with this, two tasks provably sample different things. The effective seed is
    # `seed + job_id`, and `job_id` is deliberately left unset -- see launch.py.
    seed_base: int = Field(ge=0)

class RFD4ProteinaRuntimeConfig(ConfigModel):
    container: Path
    # A staged Hugging Face bundle, not a repo id: the run is offline, so `nvidia/RFD4-Proteina`
    # would fail at the download rather than here. Preflight requires config.json and
    # model.safetensors inside it.
    checkpoint_dir: Path
    # Pinned, and recorded per run. The weights are what the model *is*, and a bundle re-staged
    # from a moving ref would change the science without changing model_config_id.
    checkpoint_revision: str = Field(min_length=1)
    # How much recycling the sampler does, as one of RFD4's composed config groups
    # (`thinking_{low,medium,high}`, or `{low,medium,high}/{flat,front_loaded,midpeak}`). The
    # root default is `thinking_medium`; `high/front_loaded` is what the verified H100 run used.
    recycle_strategy: str = Field(
        default="thinking_medium", pattern=r"^[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*$"
    )
    # torch.compile padding buckets. RFD4's default is fifteen of them, and compiling buckets a run
    # never uses costs minutes of GPU time per task for nothing. Name the one bucket that fits
    # (target + binder tokens, rounded up to a multiple of 16), or None to disable compilation
    # entirely -- which is the right answer for a smoke run, where warm-up dominates.
    compile_lengths: tuple[int, ...] | None = None
    # Node-local scratch root. TMPDIR must NOT be on Lustre: this image compiles C++ and CUDA glue
    # through Inductor and Triton at run time, and Triton's temp-dir cleanup fails on Lustre with
    # Errno 39. See docs/known-issues.md section 2.1.
    node_tmp_root: Path = Path("/tmp")
    # Locks cuDNN/cuBLAS to deterministic algorithms. Off by default because it costs significant
    # throughput, and a seeded run is already reproducible enough for provenance; turn it on when
    # bitwise reproducibility is the point.
    torch_deterministic: bool = False

    @field_validator("checkpoint_revision")
    @classmethod
    def validate_checkpoint_revision(cls, value: str) -> str:
        if "${" in value or any(ord(char) < 32 for char in value):
            raise ValueError("checkpoint_revision must be a literal string, not an interpolation")
        return value

    @field_validator("compile_lengths")
    @classmethod
    def validate_compile_lengths(cls, value: tuple[int, ...] | None) -> tuple[int, ...] | None:
        """RFD4 pads to multiples of 16; anything else is silently unusable as a bucket."""
        if value is None:
            return None
        if not value:
            raise ValueError("compile_lengths must name at least one bucket, or be omitted")
        bad = [length for length in value if length <= 0 or length % 16]
        if bad:
            raise ValueError(f"compile_lengths must be positive multiples of 16; got {bad}")
        return value

class RFD4ProteinaConfig(ToolConfig):
    schema_version: Literal[1]
    tool: Literal["rfd4_proteina"]
    spec: RFD4ProteinaSpecConfig
    sampling: RFD4ProteinaSamplingConfig
    runtime: RFD4ProteinaRuntimeConfig
