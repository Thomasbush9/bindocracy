"""RFD4-Proteina: condition a flow-matching model on a target and an epitope, keep everything.

RFD4 co-generates sequence and structure, so a design arrives as a complex rather than a backbone
needing inverse folding -- but unlike Proteina-Complexa it runs no reward model and applies no
filter, so requested, attempted and produced are one number, and a run carries no verdicts at all.
Scoring is this harness's own evaluators, deliberately: RFD4's in-line metrics need an AF3/OF3
oracle environment the image does not carry.

Everything it designs against lives in one condition-spec file -- target, contig, epitope -- which
no command-line flag can reach into, so that file is archived, run from the archive, and folded
into the stored config. None of that reaches the generic machinery.
"""

from __future__ import annotations

from typing import Any

from bindocracy.config.load import LoadedConfigs
from bindocracy.config.models import GeneralConfig
from bindocracy.runs.launch import LaunchSpec, slurm_resources
from bindocracy.runs.manifest import RunManifest, ToolPlan
from bindocracy.tools.base import ToolPlugin
from bindocracy.tools.rfd4_proteina import template
from bindocracy.tools.rfd4_proteina.adapter import RFD4ProteinaOutputAdapter
from bindocracy.tools.rfd4_proteina.config import RFD4ProteinaConfig
from bindocracy.tools.rfd4_proteina.launch import DESIGNS_FILE, rfd4_proteina_launch_spec
from bindocracy.tools.rfd4_proteina.preflight import (
    RFD4ProteinaPreflight,
    preflight_rfd4_proteina,
)

# What a design's sequence *is* here: the model's own, not an inverse-folding redesign of it.
# Recorded because it is what makes this tool comparable with the others at all.
SEQUENCE_SOURCE = "self"


class RFD4ProteinaPlugin(ToolPlugin):
    authoring = template
    tool = "rfd4_proteina"
    config_type = RFD4ProteinaConfig
    adapter_type = RFD4ProteinaOutputAdapter

    def preflight(
        self, general: GeneralConfig, model: RFD4ProteinaConfig
    ) -> RFD4ProteinaPreflight:
        return preflight_rfd4_proteina(general, model)

    def resolve(self, loaded: LoadedConfigs) -> RFD4ProteinaConfig:
        """Fold the condition spec into the config that gets stored.

        The target, the contig that fixes the binder length, and the epitope all live in that file,
        and the config only names its path. Left alone, the configs table cannot answer what a run
        asked for, and editing the spec in place would change the science without changing
        model_config_id.
        """
        model = loaded.model
        if model.spec.contents == loaded.preflight.spec:
            return model
        return model.model_copy(update={
            "spec": model.spec.model_copy(update={"contents": loaded.preflight.spec})
        })

    def tool_plan(self, loaded: LoadedConfigs) -> ToolPlan:
        model = loaded.model
        sampling = model.sampling
        runtime = model.runtime
        preflight: RFD4ProteinaPreflight = loaded.preflight

        return ToolPlan(
            jobs=sampling.jobs,
            # RFD4 filters nothing, so this is also exactly how many rows the table will have.
            # `generated_per_task` is left unset: attempted and produced are the same question.
            designs_per_task=sampling.designs_per_job,
            designs_file=DESIGNS_FILE,
            # The spec is passed to the container as `inputs=` and consumed by the run, so it is
            # archived where BoltzGen archives its own. The Hydra tree and the model code are in
            # the image; the weights are the pinned bundle.
            archives={"spec": model.spec.template},
            # The structure is the only file the tool opens that the harness owns. The weight
            # bundle is named in the config and checked by preflight, not digested here: it is
            # 1.7 GB and pinned by revision.
            inputs=dict(preflight.input_files),
            container=runtime.container,
            workflow={
                "target_length": preflight.target_length,
                "example_name": preflight.example_name,
                # The contig decides what the run designs and what it preserves, and a campaign
                # target with a contig that trims it are different proteins to this tool.
                "contig": preflight.contig,
                # Binder length is in the contig, not in any harness field.
                "binder_min_length": preflight.binder_min_length,
                "binder_max_length": preflight.binder_max_length,
                # Both numberings. The first is what a person asked for; the second is what the
                # model was actually conditioned on, because RFD4 reads residue ids as
                # label_seq_id rather than the author numbering a campaign writes.
                "hotspots": list(preflight.hotspots),
                "hotspot_label_ids": list(preflight.hotspot_label_ids),
                "recycle_strategy": runtime.recycle_strategy,
                # Part of what a run cost rather than what it meant, but the one knob that
                # silently wastes GPU minutes when it is wrong.
                "compile_lengths": (
                    list(runtime.compile_lengths)
                    if runtime.compile_lengths is not None
                    else None
                ),
                "batch_size": sampling.batch_size,
                "seed_base": sampling.seed_base,
                "torch_deterministic": runtime.torch_deterministic,
                # The weights are what the model is, so the revision is part of the run.
                "checkpoint_revision": runtime.checkpoint_revision,
                "sequence_source": SEQUENCE_SOURCE,
                # Recorded so a run row says why it holds no verdicts, rather than leaving that to
                # be inferred from their absence.
                "metrics": "none",
            },
        )

    def launch_spec(self, manifest: RunManifest, task_id: int) -> LaunchSpec:
        general, model = self.configs_of(manifest)
        return rfd4_proteina_launch_spec(general, model, manifest, task_id)

    def resources(self, loaded: LoadedConfigs) -> dict[str, Any]:
        return slurm_resources(loaded.general.cluster, loaded.model.resources)
