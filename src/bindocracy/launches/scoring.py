"""Exact-protocol, missing-only scoring of committed campaign candidates."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from bindocracy.adapters.scoring import COMPLEX_METRICS, MONOMER_METRICS
from bindocracy.campaign import control
from bindocracy.launches.authoring import load_campaign
from bindocracy.launches.execution import _materialize
from bindocracy.launches.runs import authored_lock, dispatch_pipeline, load_scorer, publish_native
from bindocracy.launches.selections import (
    _sources,
    freeze_selection,
    load_frozen_selection,
    review_selection,
    show_selection,
)
from bindocracy.pipelines.planning import _document
from bindocracy.runs.selection import read_only
from bindocracy.store.inspection import ResultsQuery
from bindocracy.store.query import DesignQuery, select_designs, select_metrics
from bindocracy.store.records import canonical_json, sha256_text


def protocol_identity(tool, workflow, config, target):
    """Native measurement identity, excluding candidate membership and resources."""
    if tool == "function":
        protocol = {key: workflow.get(key) for key in ("function", "script_sha256", "kit")}
        protocol.update({key: config.get(key) for key in ("metric_inputs", "structures_from", "missing_metrics")})
    else:
        protocol = workflow.get("protocol_sha256")
        if not protocol:
            raise ValueError(f"{tool} has no native scoring protocol identity")
    return sha256_text(canonical_json({"tool": tool, "protocol": protocol, "target": target}))


def expected_measurements(tool, workflow, config):
    """Required native metric/replica cells, not names discovered from partial output."""
    if tool == "function":
        function = workflow["function"]
        keys = function.get("metric_keys") or function.get("metrics", {}).keys()
        optional = set(function.get("optional_metrics", ()))
        prefix = function["name"]
        if function.get("prefix") == "source_model":
            prefixes = {source["source_model"] for source in workflow["source_artifacts"].values()}
            if len(prefixes) != 1:
                raise ValueError("Function requires one exact source-model metric prefix")
            prefix = prefixes.pop()
        return frozenset((f"{prefix}_{key}", 0) for key in keys if key not in optional)
    prefix = workflow["metric_prefix"]
    readers = config.get("readers", {"complex": True})
    if tool == "scorer":
        # Registry extends Mosaic's native complex fields with other backends'
        # outputs; those must not be invented as required Mosaic measurements.
        other_backends = {"complex_ptm", "aggregate_score", "has_clashes", "n_clashing_chain_pairs",
                          "binder_intra_clashes", "tb_iptm", "iptm_min"}
        keys = [spec.key for spec in COMPLEX_METRICS if spec.key not in other_backends] if readers.get("complex", True) else []
        if readers.get("monomer", False):
            keys.extend(spec.key for spec in MONOMER_METRICS)
        objective = workflow.get("objective")
        if objective:
            keys.extend(f"objective_{condition}_{key}" for condition in objective["conditions"] for key in objective["metrics"])
        samples = config["model"]["num_samples"]
    else:
        common = {"complex_ptm", "iptm", "bt_iptm", "binder_ptm", "complex_plddt", "binder_plddt", "aggregate_score", "has_clashes"}
        if tool in {"af3", "chai1"}:
            common.update({"tb_iptm", "iptm_min", "bt_pae", "tb_pae"})
        if tool == "chai1":
            common.update({"n_clashing_chain_pairs", "binder_intra_clashes"})
        keys = sorted(common)
        protocol = config["protocol"]
        samples = (protocol["num_diffn_samples"] * protocol["num_trunk_samples"] if tool == "chai1" else
                   protocol["num_diffn_samples"] if tool == "af3" else protocol["num_diffusion_samples"])
    return frozenset((f"{prefix}_{key}", replica) for key in keys for replica in range(samples))


def complete_candidates(connection, *, tool, identity, required):
    """Require one successful native evaluator to supply every finite required cell.

    Never pool partial runs, protocols, metric names or replicas to manufacture a
    complete measurement. Failed/partial run status does not qualify even when
    a subset of its rows happens to be finite.
    """
    import math

    if not required:
        raise ValueError("Scoring protocol declares no required measurements")
    rows = connection.execute(
        "SELECT r.run_id, r.workflow_metadata, c.model_config_json, c.general_config_json "
        "FROM runs r JOIN configs c USING (model_config_id) "
        "WHERE r.kind = 'evaluate' AND r.tool = ? AND r.status = 'succeeded'", [tool],
    ).fetchall()
    completed = set()
    for run_id, workflow, config, general in rows:
        workflow, config, general = map(_json, (workflow, config, general))
        if protocol_identity(tool, workflow, config, general["target"]) != identity:
            continue
        valid = {}
        for metric in select_metrics(connection, run_ids=(run_id,), names=tuple({name for name, _ in required})):
            if metric.status == "ok" and metric.value is not None and math.isfinite(metric.value):
                valid.setdefault(metric.design_id, set()).add((metric.name, metric.replicate))
        completed.update(design_id for design_id, cells in valid.items() if required <= cells)
    return completed


def _json(value):
    return json.loads(value) if isinstance(value, str) else value


def _selection(root, name, identifiers):
    path = root / "selections" / name / "review.json"
    review = show_selection(root, name) if path.exists() else review_selection(
        root, name, ResultsQuery(designs=tuple(identifiers)),
    )
    freeze_selection(root, name, review["digest"])
    return load_frozen_selection(root, name)


def _describe(campaign, root, launch, selection):
    # Same native preflight and protocol resolution as the eventual evaluator;
    # no scheduler or inference occurs while determining missingness.
    with tempfile.TemporaryDirectory(prefix="bindocracy-score-scope-") as temporary:
        directory = Path(temporary)
        plan, _, target = _materialize(campaign, root, launch, directory, None, selection=selection)
        import yaml
        config = yaml.safe_load((directory / "model.yaml").read_text())
        identity = protocol_identity(launch.tool, plan.workflow, config, target.model_dump(mode="json"))
        required = expected_measurements(launch.tool, plan.workflow, config)
    return identity, required


def score_database(directory, *, scorer=None, scheduler=None):
    campaign, root = load_campaign(directory)
    with authored_lock(root):
        with read_only(root / "campaign.duckdb") as connection:
            if not connection.execute("SELECT count(*) FROM designs").fetchone()[0]:
                raise ValueError("Campaign database has no candidates. Run an authored generator/scorer run first")
            candidates = select_designs(connection, DesignQuery())
            sources = _sources(connection, sorted({row.run_id for row in candidates}))
        if not candidates:
            raise ValueError("Campaign database has no sequence candidates suitable for scoring")
        names = [scorer] if scorer else sorted(path.parent.name for path in (root / "scorers").glob("*/config.yaml"))
        if not names:
            raise ValueError("No campaign scorer configured. Use bindocracy add-scorer NAME --config TOOL.yaml")
        campaign.require_execution()
        contexts = {source["run_id"]: _json(source["general_config_json"])["target"] for source in sources}
        groups = {}
        for candidate in candidates:
            context = canonical_json(contexts[candidate.run_id])
            groups.setdefault(context, []).append(candidate.design_id)
        results = []
        intents = root / ".bindocracy" / "database-scoring"
        intents.mkdir(exist_ok=True)
        for name in names:
            launch = load_scorer(root, name)
            for context, identifiers in groups.items():
                membership = sha256_text(canonical_json([context, identifiers])).removeprefix("sha256:")
                selected = _selection(root, "score-source-" + membership[:24], identifiers)
                identity, required = _describe(campaign, root, launch, selected)
                with read_only(root / "campaign.duckdb") as connection:
                    complete = complete_candidates(connection, tool=launch.tool, identity=identity, required=required)
                missing = set(identifiers) - complete
                prior = []
                reserved = set()
                for path in sorted(intents.glob("*.json")):
                    saved = json.loads(path.read_text())
                    if saved["identity"] != identity:
                        continue
                    members = set(saved["candidates"]) & missing
                    if not members:
                        continue
                    reserved.update(members)
                    # Reconcile only this exact durable attempt. Failed or partial
                    # science stays missing; repeated score never retries it silently.
                    status = dispatch_pipeline(Path(saved["plan"]), scheduler=scheduler)
                    prior.append({"plan": saved["plan"], "state": status["state"],
                                  "stages": status["stages"], "missing": len(members)})
                pending = [identifier for identifier in identifiers if identifier in missing - reserved]
                if pending:
                    key = sha256_text(canonical_json([identity, pending])).removeprefix("sha256:")
                    selection_name = "score-missing-" + key[:24]
                    _selection(root, selection_name, pending)
                    native_name = "score-" + key[:24]
                    document = _document(campaign, native_name, [{"name": "score", "launch": "score", "source": "source"}])
                    document["selection_name"] = selection_name
                    path = publish_native(root, native_name, document, {"score": launch})
                    control._atomic(intents / f"{key}.json", {
                        "identity": identity, "scorer": name, "candidates": pending,
                        "required": sorted(required), "plan": str(path),
                    })
                    status = dispatch_pipeline(path, scheduler=scheduler)
                    prior.append({"plan": str(path), "state": status["state"], "stages": status["stages"], "missing": len(pending)})
                results.append({"scorer": name, "protocol": identity, "candidates": len(identifiers),
                                "complete": len(set(identifiers) & complete), "missing": len(missing),
                                "new_candidates": len(pending), "state": "DONE" if not missing else "MISSING",
                                "executions": prior})
        return {"scorers": results}
