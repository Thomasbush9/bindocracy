"""Build the command for one RFD4-Proteina task.

There is no driver. RFD4's Hydra CLI has an override for every value the harness owns -- the
output directory, the seed, the sample count, the batch size, the checkpoint -- so a task is one
`singularity exec` and nothing else. Unlike Proteina-Complexa, `out_dir` is a real key, so nothing
depends on the process's working directory.

Four of the flags below look redundant and are not. Each turns off a default that fails quietly:

* `delete_failing_pre_oracle=false` -- the default is **true**, and it deletes the structure files
  of designs a pre-oracle filter rejected. Collection would then read a metrics row whose CIF is
  gone and count a shortfall that never happened.
* `~metrics` -- RFD4's in-line scoring needs an AF3/OF3 oracle environment this image does not
  carry. It is also tag-gated, so composing it without tags runs filters whose metrics never ran,
  and a filter that sees a missing key fails every design. This harness scores with its own
  evaluators; RFD4 is a generator here.
* `seed=` -- without it RFD4 seeds from `time.time()`, so a run is unreproducible and two tasks
  differ only by when they happened to start.
* `prevalidate_inputs=true` -- checks each input once before generation rather than failing part
  way through a task.

And one thing nothing may do: write a file named `results_<config>_<job_id>.csv` in the **parent**
of `out_dir`. `generate.py` exits 0 if it finds one, before loading the model. Every task of a run
shares one parent (`<run>/tasks/`) and every task runs with `job_id` unset, so one such file would
make *all* of them no-ops. `generate.py` only ever reads that path -- nothing here or in the image
writes it -- and if it ever appeared, collection would see a task with no metrics table and report
a shortfall rather than a success. Both halves of that have to stay true.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from bindocracy.config.models import GeneralConfig
from bindocracy.runs.launch import LaunchSpec, slurm_resources, task_of
from bindocracy.runs.manifest import RunManifest
from bindocracy.tools.rfd4_proteina.config import RFD4ProteinaConfig
from bindocracy.tools.rfd4_proteina.preflight import require_bind_path

# Where RFD4 writes the one table with a row per design, relative to `out_dir`.
METRICS_DIR = "inference_metrics"
DESIGNS_FILE = f"{METRICS_DIR}/per_example_metrics.csv"
# One directory per design, each holding `<example_id>_generated.cif`.
SAMPLES_DIR = "inference_samples"
# Torch multiprocessing creates AF_UNIX sockets beneath TMPDIR. Host project
# paths can exceed the kernel's socket-name limit, regardless of free disk space.
_CONTAINER_TMP = Path("/bindocracy-tmp")


def rfd4_proteina_launch_spec(
    general: GeneralConfig, model: RFD4ProteinaConfig, manifest: RunManifest, task_id: int
) -> LaunchSpec:
    """One RFD4 task: `singularity exec <sif> rfd4-generate inputs=<spec> out_dir=<task>`."""
    task = task_of(manifest, task_id)
    run_dir = manifest.directory
    task_dir = run_dir / task.directory
    # The archived spec, not the authored one: the working tree may have moved since planning.
    spec = run_dir / manifest.provenance["spec"].path
    sampling = model.sampling
    runtime = model.runtime
    # Keep bundle-relative and absolute internal symlinks valid even when the
    # configured directory itself is a symlink.
    checkpoint_dir = runtime.checkpoint_dir.resolve()
    if model.spec.contents is None:
        raise ValueError("RFD4-Proteina launch requires a resolved specification")
    # Bind the name the archived spec opens, not merely the campaign's spelling
    # of the same file. The two may be different symlinks to one structure.
    example = next(iter(model.spec.contents.values()))
    target = Path(example["input"])
    node_tmp = _node_tmp(model, manifest, task_id)

    argv = [
        # `exec`, not `run`: the image's runscript is a bare `exec "$@"`, so the two are the same
        # thing here, and `exec` says what is happening.
        "singularity", "exec", "--cleanenv", "--no-eval", "--nv",
        # Same-path mounts keep paths written into native outputs meaningful on
        # the host. No cluster-wide system bind or source checkout is required.
        "--bind", _bind(run_dir, "rw"),
        "--bind", _bind(target, "ro", source=general.target.structure_cif),
        "--bind", _bind(checkpoint_dir, "ro"),
        "--bind", _bind(_CONTAINER_TMP, "rw", source=node_tmp),
        "--pwd", str(task_dir),
        str(runtime.container),
        "rfd4-generate",
        f"inputs={_hydra_string(str(spec))}",
        f"out_dir={_hydra_string(str(task_dir))}",
        # Hydra's own snapshot of the composed config. Left alone it lands in `./hydra_outputs`
        # relative to the working directory, which is shared; under the task it is the record of
        # what this task actually ran.
        f"hydra.run.dir={_hydra_string(str(task_dir / 'hydra'))}",
        # A staged bundle directory, so `snapshot_download` is never called. Preflight has
        # already checked it holds config.json and model.safetensors.
        f"hf_ckpt_path={_hydra_string(str(checkpoint_dir))}",
        f"hf_ckpt_revision={_hydra_string(runtime.checkpoint_revision)}",
        f"recycle_strategy={runtime.recycle_strategy}",
        f"num_replicates={sampling.designs_per_job}",
        f"batch_size={sampling.batch_size}",
        # The effective seed is `seed + job_id`. `job_id` is deliberately left unset -- it
        # defaults to 0 -- so the seed recorded on the run is the seed that ran.
        f"seed={sampling.seed_base + task_id}",
        f"compile_lengths={_compile_lengths(runtime.compile_lengths)}",
        f"torch_deterministic={_flag(runtime.torch_deterministic)}",
        "prevalidate_inputs=true",
        "delete_failing_pre_oracle=false",
        # The binder chain on its own, as a separate CIF. Its path is a column in the metrics
        # table, which is how collection finds it -- it does not land beside the design.
        "save_chain_of_interest=true",
        # `.cif.zst` otherwise, which collection and every downstream reader would have to
        # decompress.
        "compress_outputs=false",
        # Hydra group deletion: do not compose the metrics tree at all. See the module docstring.
        "~metrics",
    ]

    return LaunchSpec(
        argv=tuple(argv),
        env=_rfd4_environment(node_tmp),
        mkdirs=(node_tmp,),
        resources=slurm_resources(general.cluster, model.resources),
        log=run_dir / task.log,
        outputs=(run_dir / task.designs,),
    )


def _bind(path: Path, mode: str, *, source: Path | None = None) -> str:
    """Mount verified host bytes at the exact path the frozen configuration uses.

    For the target, use the campaign input whose digest the manifest verifies,
    even if the spec's alternate symlink has since been repointed.
    """
    require_bind_path(path)
    resolved = (source if source is not None else path).resolve()
    require_bind_path(resolved)
    return f"{resolved}:{path}:{mode}"


def _hydra_string(value: str) -> str:
    """Quote a string for Hydra, separately from LaunchSpec's shell quoting.

    Hydra only unescapes backslash runs immediately before a quote or the
    closing delimiter; doubling other backslashes would change the value.
    """
    escaped = re.sub(r'\\+(?="|$)', lambda match: match.group() * 2, value)
    return '"' + escaped.replace('"', r'\"') + '"'


def _flag(value: bool) -> str:
    """Hydra parses these as booleans from lower case."""
    return "true" if value else "false"


def _compile_lengths(lengths: tuple[int, ...] | None) -> str:
    """Hydra list syntax, or `null` to compile nothing.

    RFD4's default is fifteen padding buckets, and compiling a bucket no batch ever uses costs
    minutes of GPU time per task for nothing.
    """
    if lengths is None:
        return "null"
    return "[" + ",".join(str(length) for length in lengths) + "]"


def _node_tmp(model: RFD4ProteinaConfig, manifest: RunManifest, task_id: int) -> Path:
    """Node-local scratch for one task, unique so two jobs cannot collide."""
    return (
        model.runtime.node_tmp_root
        / f"bindocracy-rfd4-{manifest.run_id[:8]}-{task_id:04d}"
    )


def _rfd4_environment(node_tmp: Path) -> dict[str, str]:
    """Every cache this image writes, moved off Lustre, and the network turned off.

    The image installs build-essential because torch.compile's Inductor and Triton compile C++ and
    CUDA glue at *run* time. Both want a writable temporary directory, and Triton's temp-dir
    cleanup fails on Lustre with Errno 39 on its first kernel. See docs/known-issues.md section
    2.1.

    HF_HUB_OFFLINE is what makes a half-staged checkpoint bundle a loud failure instead of a
    silent download of something the config does not pin. Preflight checks the bundle, so this is
    the second half of the same guarantee.
    """
    return {
        "TMPDIR": str(node_tmp),
        "SINGULARITYENV_TMPDIR": str(_CONTAINER_TMP),
        "SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR": str(_CONTAINER_TMP / "inductor"),
        "SINGULARITYENV_TRITON_CACHE_DIR": str(_CONTAINER_TMP / "triton"),
        "SINGULARITYENV_HF_HUB_OFFLINE": "1",
        "SINGULARITYENV_TRANSFORMERS_OFFLINE": "1",
        **_allocated_devices(),
    }


def _allocated_devices() -> dict[str, str]:
    """`--cleanenv` drops the variable Slurm sets to name the allocated GPU."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    return {"SINGULARITYENV_CUDA_VISIBLE_DEVICES": devices} if devices else {}
