"""What a scoring run's YAML is allowed to say.

DRAFT -- not registered yet. See docs/scoring-stage.md.

**A scorer is an ordinary tool, and this is an ordinary model config.** That is
the whole design decision. `bindocracy config load`, `config export`, the
workflow index, provenance archiving and the config-hash identity all work
unchanged, and `docs/adding-a-tool.md`'s "one package and one line" still
holds. Nothing about scoring needed a third kind of config document.

**One plugin, not six.** The structural model is a *field*, not a tool name.
Six plugins named `boltz2_scorer`, `esmfold2_scorer` and so on would be six
copies of one adapter and one launch path differing by a string, and a bug
fixed in the adapter would need fixing six times. What genuinely differs
between models is which knobs are valid, and that is validation, not
architecture. `MetricSpec.stored_name(model)` already makes the stored metric
name follow the field.

**The protocol knobs have no defaults on purpose.** `mosaic_setup/benchmark`
documents six knobs that move model-to-model correlations more than the model
differences being measured, and two of them are traps that only bite through
defaults: Protenix's diffusion sampler defaults to *2 steps* against Boltz's
25, and OpenFold3 and ESMFold2 each add one trunk pass internally, so
`recycling 3` gave three models three passes and two of them four. A config
that may omit these is a config that silently ran a different experiment. So
they are required fields, and the resolved values are echoed into the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Self

from pydantic import Field, JsonValue, model_validator

from bindocracy.config.load import sha256_file
from bindocracy.config.models import ConfigModel, ToolConfig
from bindocracy.paths import DRIVER_ROOT
from bindocracy.store.records import canonical_json, sha256_text

# Models reachable through mosaic.sif today, confirmed by its own model audit.
# Adding one is a literal here plus whatever validation its knobs need; it is
# not a new plugin.
ScoringModelName = Literal[
    "boltz2", "boltz1", "af2", "esmfold2", "of3", "protenix", "promera"
]

# Models kept selectable so archived configs still load, but refused for new
# runs. `configs_of()` reads a manifest's stored config with a bare
# `model_validate` and never calls preflight, so a historical run stays
# relaunchable and collectable; `load()` does call preflight, so a new run is
# stopped. That split is why this lives in preflight rather than in a validator.
DEPRECATED_MODELS: dict[str, str] = {
    "of3": (
        "mosaic's jopenfold3 port does not fold correctly. On GFP it returns "
        "pLDDT 38.5 and a structure 24 A from the six-model consensus, where "
        "the official OpenFold3 image returns 88.7 and 3.9 A; the two disagree "
        "with each other by 24.6 A. On the labelled Nipah-G set it scored 0.597, "
        "below the 0.642 a sequence-only control reaches. That number was "
        "measuring the port, not the model.\n"
        "  Use tool `of3_upstream` instead -- the official "
        "openfoldconsortium/openfold3 image, already on disk. See "
        "docs/benchmark-nipah.md."
    ),
}

# Protenix checkpoints present under `mosaic_setup/weights/protenix/`. `tiny`
# has a loader in mosaic but no weights here, so it is not offered.
PROTENIX_VARIANT = Literal["mini", "base"]

# Which backends read a supplied target alignment. OpenFold3, Protenix and
# ESMFold2 historically accepted `msa_path` and silently queried a public
# server instead, so every cross-family comparison measured a change of
# alignment as well as a change of model. mosaic now routes all of them
# through `require_msa`, which raises rather than falling back; this table is
# the harness-side assertion that the campaign's alignment is the one used.
#
# af2 became True on 2026-09-09, and the history is worth keeping because the
# same fact was read three different ways.
#
# It was False, on evidence: a complex run raised
# `AssertionError: AF2 interface does not support MSA yet` on all 20 designs of
# the first scoring run (2026-09-07). That assertion is real -- it still sits
# at `/opt/mosaic/src/mosaic/models/af2.py:391` inside the current mosaic.sif.
#
# But it is a fact about the IMAGE, not about mosaic. The checkout that
# `runtime.dev_source` binds over it gained `models/af2_msa.py` on 2026-08-18,
# three weeks before that run, and its `af2.py:341-359` builds per-chain MSAs
# and merges them. Verified by running it: af2 with the campaign a3m scored
# 3/3 designs across both readers, no assertion (2026-09-09).
#
# So this is True *conditionally*: on the dev source, or on an image rebuilt
# from it. Running af2 with use_target_msa against the un-rebuilt mosaic.sif
# and no dev_source will still assert -- which is one more reason the rebuild
# in docs/scoring-stage.md is not cosmetic.
ACCEPTS_TARGET_MSA: dict[str, bool] = {
    "boltz2": True,
    "boltz1": True,
    "af2": True,  # dev_source or a rebuilt image; the shipped .sif asserts
    "esmfold2": True,  # Full only; Fast has no MSA encoder and raises
    "of3": True,
    "protenix": True,
    # False, and not for want of routing. `models/promera.py:77-85` raises
    # NotImplementedError when any chain carries an msa_path: Promera resolves
    # alignments through tinyprot's own sequence-keyed cache and cannot be
    # pointed at a caller-supplied a3m. Observed 2026-09-09 -- I had set this
    # True from reading `require_msa` in its imports, which is the same
    # source-over-observation mistake af2 above records, in the other
    # direction. Promera can still be scored MSA-free; it just cannot fold
    # against the campaign alignment, so its numbers are not comparable to the
    # others on alignment terms.
    "promera": False,
}

# Backends with a diffusion sampler. AF2 has none and asserts that it is not
# handed one, so `sampling_steps` must be absent for it and present for
# everything else.
HAS_SAMPLER: dict[str, bool] = {
    "boltz2": True,
    "boltz1": True,
    "af2": False,
    "esmfold2": True,
    "of3": True,
    "protenix": True,
    "promera": True,
}


class ScoringModel(ConfigModel):
    """The structural model and the exact protocol it runs.

    Every field that changes the numbers is required. There is no `= 25` here
    and there should never be one: a default is how two runs come to disagree
    while appearing to say the same thing.
    """

    name: ScoringModelName

    # Trunk passes, as the *user* means them. Backends that add one internally
    # are normalised by the driver, so this number means the same thing for
    # every model -- which is the whole point of stating it here.
    recycling_steps: int = Field(ge=1, le=20)

    # Diffusion steps. Required for every sampler-bearing backend, refused for
    # AF2. Protenix's own default is 2 and scoring it there put it last in the
    # benchmark for reasons that were the harness's fault, not the model's.
    sampling_steps: int | None = Field(default=None, ge=1, le=200)

    # Independent samples per design. Each becomes one `replicate` in the
    # metrics table; nothing is averaged at write time.
    num_samples: int = Field(ge=1, le=32)

    seed: int = 42

    # Protenix ships mini, tiny, base, 2025 and v2. Two are on disk: `mini`
    # (v0.5.0, 2 diffusion steps) and `base` (v1.0.0, 20). Naming an absent one
    # would trigger a download, which offline mode turns into a crash deep
    # inside a constructor, so the choice is closed rather than free. The
    # stored metric prefix follows this, so `protenix_mini_iptm` and
    # `protenix_base_iptm` are different columns -- they are different models
    # and averaging them would be nonsense.
    variant: PROTENIX_VARIANT | None = None

    # Whether the campaign's target alignment is passed in. Required to be
    # explicit rather than inferred, because "the model ignored the MSA I gave
    # it" is invisible in the output and changes every cross-family number.
    use_target_msa: bool

    @model_validator(mode="after")
    def check_model_specific_knobs(self) -> Self:
        has_sampler = HAS_SAMPLER[self.name]
        if has_sampler and self.sampling_steps is None:
            raise ValueError(
                f"{self.name} has a diffusion sampler, so sampling_steps is required; "
                "leaving it unset means taking whichever default that backend ships, "
                "and those differ by more than an order of magnitude"
            )
        if not has_sampler and self.sampling_steps is not None:
            raise ValueError(f"{self.name} has no diffusion sampler; drop sampling_steps")

        if self.variant is not None and self.name != "protenix":
            raise ValueError(f"variant applies to protenix only, not {self.name}")

        if self.use_target_msa and not ACCEPTS_TARGET_MSA[self.name]:
            raise ValueError(
                f"{self.name} cannot consume a supplied target MSA; set "
                "use_target_msa: false, or score with a model that can"
            )
        if self.name == "af2" and self.num_samples > 1:
            raise ValueError(
                "af2 is deterministic, so num_samples > 1 folds the same structure "
                "repeatedly; use one sample, or vary the MSA seed instead"
            )
        return self


# `readers.epitope` and `readers.inverse_folding` are not conditions: they do
# not fold anything. They were accepted here, validated, launched, and then
# dropped by `launch.py::_readers`, which only ever emitted `complex` and
# `monomer` -- so a run asking for them succeeded and measured nothing, with no
# error anywhere. They moved to the `functions` block on 2026-09-11.
#
# The fields stay on this model because `configs_of()` validates a manifest's
# stored config with `extra="forbid"`, and all twelve archived scorer configs
# name all four keys. Removing them would strand every historical run to save
# two lines. Preflight refuses them when true instead -- and no archived config
# ever set either true, so nothing that once worked stops working.
MOVED_TO_FUNCTIONS = {
    "epitope": "geometry over a saved pose; costs no GPU",
    "inverse_folding": "loads a second model",
}


class Readers(ConfigModel):
    """Which CONDITIONS are folded. Each costs a GPU pass per design.

    A reader is a thing that gets folded, not a thing that is computed. That
    distinction is the whole reason the block was split: `complex` and
    `monomer` are inference, while epitope geometry reads a pose already on
    disk and costs nothing. Putting three cost classes behind one name is what
    let two of them be silently unimplemented for a month.
    """

    complex: bool = True
    monomer: bool = False
    # Accepted, never honoured. See MOVED_TO_FUNCTIONS.
    epitope: bool = False
    inverse_folding: bool = False

    @model_validator(mode="after")
    def require_one(self) -> Self:
        if not (self.complex or self.monomer):
            raise ValueError(
                "a scoring run with no conditions enabled would fold nothing; "
                "set readers.complex or readers.monomer"
            )
        return self


SAVE_STRUCTURES_NOTE = """Whether each predicted pose is written beside its metrics.

Deliberately outside `protocol`: writing a file does not change the number, so
two runs that differ only here measured the same thing and must stay
comparable. It is on by default because the alternative is what the first four
scoring runs did -- keep the scalars, discard the pose, and make every later
epitope, contact or clash question a reason to fold everything again.

Cost is real and worth stating: roughly 100 KB per pose, so one model over
3,302 designs at six samples and two readers is order 4 GB.
"""


class ScorerDriver(ConfigModel):
    """The script executed inside the container.

    Archived per run and run from the archive, so the code that produced a
    number stays beside the number even after the working tree moves on.
    """

    script: Path = DRIVER_ROOT / "scorer" / "score_designs.py"


class ScorerRuntime(ConfigModel):
    """Where the container and its weights are, exactly as Mosaic's config does."""

    container: Path
    weights: Path
    exec_wrapper: Path
    scratch: Path

    # A source tree bound over the image's `/opt/mosaic/src`.
    #
    # Needed because `mosaic.sif` embeds a build that predates the MSA-routing
    # fix: its OpenFold3, ESMFold2 and Protenix wrappers read `use_msa` to
    # decide a chain needs an alignment and then fetch one from ColabFold,
    # never consulting `msa_path`. The image ships `mosaic/msa.py` and imports
    # `require_msa` in exactly zero files. Boltz-1 and Boltz-2 read the local
    # a3m; AF2 asserts rather than substituting. So three of six backends
    # silently scored against a different alignment (2026-09-07).
    #
    # This is a stopgap and is typed as one. `mosaic-exec.sh` announces the
    # override loudly because a run using it is not reproducible from the
    # container digest alone -- so preflight digests the tree and the run
    # records that digest beside the container, the same rule
    # `known-issues.md` §2.3 sets for the Genie 3 JAX overlays. The durable
    # fix is rebuilding the image; then this field goes away.
    dev_source: Path | None = None


class ScorerSharding(ConfigModel):
    """How the design set splits across tasks.

    `jobs` is a task count, not a batch size. Entries are ordered by binder
    length and cut into contiguous blocks, so raising this lowers wall clock
    without widening the JIT recompilation each task pays.
    """

    jobs: int = Field(default=1, ge=1, le=256)


class ObjectiveMetric(ConfigModel):
    """A custom scalar's native direction; no sign conversion is performed."""

    direction: Literal["min", "max"]
    unit: str | None = None
    description: str = ""


class ScorerObjective(ConfigModel):
    """Trusted container callback, evaluated on the already predicted output.

    The script exports evaluate(*, pssm, output, key, condition, binder_length,
    target, parameters), returning exactly the declared scalar metrics.
    LossTerms may be composed and called inside evaluate; no gradients are
    computed or stored by the scorer. Only this script is archived: keep local
    helpers in it, and use imports supplied by the Mosaic container.
    """

    script: Path
    parameters: dict[str, JsonValue] = Field(default_factory=dict)
    metrics: dict[str, ObjectiveMetric] = Field(min_length=1)
    conditions: tuple[Literal["complex", "monomer"], ...] = ("complex",)
    # Filled by the plugin, making code edits change the stored config identity.
    script_sha256: str | None = Field(default=None, pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def check_declarations(self) -> Self:
        import json
        import re

        if not self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("objective.conditions must be nonempty and unique")
        for name in self.metrics:
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                raise ValueError(f"objective metric {name!r} must be lower_snake_case")
        # JSON permits NaN in Python by default, but it is not a reproducible
        # callback parameter and cannot be passed as portable JSON.
        json.dumps(self.parameters, allow_nan=False)
        return self

    @property
    def protocol(self) -> dict[str, Any]:
        return {
            "script_sha256": self.script_sha256 or sha256_file(self.script),
            "parameters": self.parameters,
            "metrics": {
                name: spec.model_dump(mode="json") for name, spec in self.metrics.items()
            },
            "conditions": list(self.conditions),
        }


class ScorerConfig(ToolConfig):
    """One scoring run: one model, one protocol, one design set."""

    schema_version: Literal[1]
    tool: Literal["scorer"]

    # The frozen candidate set. A path to a design-set manifest written by
    # `bindocracy designset build`; its digest is what a rank decision is
    # scoped to, and `ToolPlan.inputs` digests the file so the run records the
    # bytes it scored rather than the path it read them from.
    design_set: Path

    model: ScoringModel
    readers: Readers = Readers()
    sharding: ScorerSharding = ScorerSharding()
    driver: ScorerDriver = ScorerDriver()
    runtime: ScorerRuntime
    objective: ScorerObjective | None = None

    # See SAVE_STRUCTURES_NOTE. Outside `protocol` on purpose.
    save_structures: bool = True

    # Opt back in to a model listed in DEPRECATED_MODELS. There is one honest
    # reason to: reproducing a historical comparison on purpose. It is a
    # separate field rather than a force flag on the model so that the config
    # says out loud that a known-bad scorer was chosen deliberately.
    allow_deprecated: bool = False

    @property
    def driver_script(self) -> Path:
        return self.driver.script

    @model_validator(mode="after")
    def check_runtime_fits(self) -> Self:
        if self.resources.gpus < 1:
            raise ValueError("a scoring run folds structures and needs a GPU")
        if self.objective is not None:
            disabled = [
                name for name in self.objective.conditions if not getattr(self.readers, name)
            ]
            if disabled:
                raise ValueError(f"objective conditions have no enabled reader: {disabled}")
        return self

    @property
    def protocol(self) -> dict[str, Any]:
        """Everything that decides what the numbers mean, and nothing else.

        Deliberately excludes the design set, the run name and the resources. Two
        runs sharing this dictionary measured the same quantity the same way, so
        their metrics are comparable even though they scored different designs
        -- which is what makes incremental scoring safe. Two runs that differ
        here are not comparable however similar the YAML looks.
        """
        protocol = {
            "model": self.model.model_dump(mode="json"),
            "readers": self.readers.model_dump(mode="json"),
        }
        if self.objective is not None:
            protocol["objective"] = self.objective.protocol
        return protocol

    @property
    def protocol_hash(self) -> str:
        """The comparability key, stamped into `runs.workflow_metadata`.

        `model_config_id` cannot serve this purpose because it also covers the
        design set, so scoring two different sets under one protocol yields two
        config IDs and no way to tell they agree. This hash is that way.
        """
        return sha256_text(canonical_json(self.protocol))

    @property
    def metric_prefix(self) -> str:
        """What every metric this run writes is named with.

        Protenix's variants are genuinely different models with different
        weights, so the variant is part of the prefix; folding them into one
        `protenix_iptm` column would silently mix mini and base.
        """
        if self.model.name == "protenix" and self.model.variant:
            return f"protenix_{self.model.variant}"
        return self.model.name
