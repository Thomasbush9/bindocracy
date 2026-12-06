"""CPU regressions for autosearch publication and native structure reuse."""
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from bindocracy.store import CampaignStore
from bindocracy.tools.optimize.preflight import _resolve_structures

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.skipif(
    not (ROOT / "loss-autosearch").is_dir(),
    reason="integration suite requires a sibling loss-autosearch workspace",
)


@pytest.fixture
def scored_batch(tmp_path):
    spec = importlib.util.spec_from_file_location("autosearch_results", ROOT / "loss-autosearch/results.py")
    results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(results)
    target = tmp_path / "target.fasta"
    target.write_text(">target\nG\n")
    campaign = {"repository_root": str(ROOT), "target_fasta": str(target), "hotspots": [1],
                    "seed": 42, "binder_length": 1, "scoring": {"num_samples": 1},
                    "placement_contact_angstrom": 5, "placement_decay_angstrom": 5}
    timestamp = "2026-10-19T00:00:00+00:00"
    runs = []
    for index in range(2):
        run = tmp_path / f"run-{index}"
        run.mkdir()
        script = "# Frozen fixture: only its integrity is relevant to result ingestion.\n"
        (run / "optimizer.py").write_text(script)
        payloads = {
            "manifest.json": {"id": str(index), "agent": index + 1, "round": 1, "seed": 42,
                                  "created_at": timestamp, "script_sha256": hashlib.sha256(script.encode()).hexdigest()},
            "context.json": {"target_sequence": "G", "hotspots": [1], "seed": 42},
            "inputs.jsonl": {"index": 0, "sequence": "A", "length": 1},
            "outputs.jsonl": {"parent_index": 0, "child": 0, "sequence": "A", "metrics": {}},
        }
        for name, payload in payloads.items():
            (run / name).write_text(json.dumps(payload) + "\n")
        runs.append(run)
    batch = tmp_path / "batch"
    batch.mkdir()
    results.prepare_batch(batch, runs, campaign)
    pose = (
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 90.00           C\n"
        "ATOM      2  CA  GLY B   1       3.000   0.000   0.000  1.00 90.00           C\n"
        "END\n"
    )
    for model in results.MODELS:
        scores = batch / "scores" / model
        (scores / "structures/complex").mkdir(parents=True)
        rows = []
        for index in range(2):
            name = f"structures/complex/design-{index:06d}_s0.pdb"
            (scores / name).write_text(pose)
            rows.append({"index": index, "condition": "complex", "replicate": 0,
                             "structure": name, "metrics": {"iptm": 0.6}})
        (scores / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        (scores / "status.json").write_text(json.dumps({
            "status": "succeeded", "n_attempted": 2, "n_produced": 2, "produced_by_reader": {"complex": 2},
            "started_at": timestamp, "finished_at": timestamp,
        }))
    return results, campaign, runs, batch


@pytest.mark.parametrize("interrupt_at", [1, 2])
def test_interrupted_attachment_publication_is_retryable(scored_batch, monkeypatch, interrupt_at):
    results, campaign, runs, batch = scored_batch
    dumps = json.dumps
    calls = 0

    def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == interrupt_at:
            raise KeyboardInterrupt
        return dumps(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(results.json, "dumps", interrupted)
        with pytest.raises(KeyboardInterrupt):
            results.attach_batch(batch, campaign)
    for index, run in enumerate(runs):
        path = run / "scoring.json"
        if index < interrupt_at - 1:
            assert json.loads(path.read_text())["index"] == index
        else:
            assert not path.exists()
    results.attach_batch(batch, campaign)
    for index, run in enumerate(runs):
        assert json.loads((run / "scoring.json").read_text())["index"] == index
    conflict = runs[1] / "scoring.json"
    conflict.write_text('{"batch_directory":"different","index":1,"seed":42}')
    before = conflict.read_bytes()
    with pytest.raises(ValueError, match="different scoring batch"):
        results.attach_batch(batch, campaign)
    assert conflict.read_bytes() == before


def test_ingested_structures_are_native_optimizer_inputs(scored_batch, tmp_path):
    results, campaign, runs, batch = scored_batch
    results.attach_batch(batch, campaign)
    database = tmp_path / "designs.duckdb"
    with CampaignStore.create(database):
        pass
    design_id, measured = results.ingest_result(database, runs[0], campaign)
    assert measured["score"] == pytest.approx((0.6 + 0.6 + 1) / 3)
    assert results.ingest_result(database, runs[0], campaign)[0] == design_id
    design_set = SimpleNamespace(database=str(database), n_designs=1,
                                 entries=[SimpleNamespace(index=0, design_id=design_id, native_id="0")])
    for model, directory in (("esmfold2", "esmfold2"), ("protenix_base", "protenix")):
        config = SimpleNamespace(inputs=("sequence", "structure"), structures_from=model, allow_unfolded=False)
        paths, missing = _resolve_structures(config, design_set)
        assert missing == 0
        assert paths == {0: str(batch / "scores" / directory / "structures/complex/design-000000_s0.pdb")}


@pytest.fixture
def proposal_search(tmp_path):
    """Exercise proposal acceptance without calling an agent or reserving a GPU."""
    import ast

    spec = importlib.util.spec_from_file_location("autosearch_search", ROOT / "loss-autosearch/search.py")
    search = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(search)
    target, msa = tmp_path / "target.fasta", tmp_path / "target.a3m"
    target.write_text(">target\nG\n")
    msa.write_text(">target\nG\n")
    campaign = json.loads((ROOT / "loss-autosearch/campaign.json").read_text())
    campaign.update(repository_root=str(ROOT), target_fasta=str(target), target_msa=str(msa),
                    hotspots=[1], agents=2, rounds=3, seed=42)
    config = tmp_path / "campaign.json"
    config.write_text(json.dumps(campaign))
    work = tmp_path / "work"
    search.prepare(work, config)
    db = search.connect(work)
    controller = search.Search(work, db, search.load(work / "campaign.json"))

    def candidate(agent, round_number, weight, parent=None, family=None, comment=""):
        tree = ast.parse((ROOT / "loss-autosearch/optimizer.py").read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
                    and isinstance(node.right, ast.Call) and isinstance(node.right.func, ast.Attribute)
                    and node.right.func.attr == "IPTMLoss"):
                node.left = ast.Constant(weight)
            if family and isinstance(node, ast.ImportFrom) and node.module == "mosaic.models.boltz2":
                node.module, model = family
                node.names = [ast.alias(name=model, asname="Boltz2")]
        source = comment + ast.unparse(ast.fix_missing_locations(tree)) + "\n"
        workspace = work / "agents" / str(agent)
        (workspace / "optimizer.py").write_text(source)
        search.save(workspace / "proposal.json", {"rationale": "independent hypothesis", "parent_experiment": parent})
        identifier = f"agent-{agent}-round-{round_number}"
        directory = work / "runs" / identifier
        directory.mkdir()
        db.execute("INSERT INTO experiments(id,agent,round,status,directory,created_at) VALUES (?,?,?,'proposing',?,?)",
                   (identifier, agent, round_number, str(directory), search.now()))
        db.commit()
        return directory

    yield controller, candidate
    db.close()


def test_proposal_cannot_adopt_another_agents_winner(proposal_search):
    controller, candidate = proposal_search
    for agent in (1, 2):
        controller.freeze_proposal(agent, candidate(agent, 1, agent * 0.2))
        controller.db.execute("UPDATE experiments SET status='succeeded',manifest_json='{}' WHERE agent=?", (agent,))
    controller.db.commit()
    directory = candidate(1, 2, 0.7, parent="agent-2-round-1")
    with pytest.raises(ValueError, match="own previous scored"):
        controller.freeze_proposal(1, directory)
    assert not (directory / "optimizer.py").exists()


def test_documentation_changes_do_not_make_a_distinct_recipe(proposal_search):
    controller, candidate = proposal_search
    controller.freeze_proposal(1, candidate(1, 1, 0.7))
    controller.db.execute("UPDATE experiments SET status='deferred',manifest_json='{}' WHERE agent=1")
    controller.db.commit()
    directory = candidate(2, 1, 0.7, comment="# Independently worded explanation\n\n")
    with pytest.raises(ValueError, match="duplicate recipe"):
        controller.freeze_proposal(2, directory)
    assert not (directory / "optimizer.py").exists()


@pytest.mark.parametrize("family", [
    ("mosaic.models.esmfold2", "ESMFold2Fast"),
    ("mosaic.models.protenix", "ProtenixMini"),
])
def test_scoring_families_cannot_enter_optimization(proposal_search, family):
    controller, candidate = proposal_search
    directory = candidate(1, 1, 0.7, family=family)
    with pytest.raises(ValueError, match="held-out scoring"):
        controller.freeze_proposal(1, directory)
    assert not (directory / "optimizer.py").exists()


def _novelty_source(terms, weight=1):
    expression = " + ".join(f"sp.{term}()" for term in terms)
    return (
        "def build_objective(length, target, msa, hotspots, *, models=None):\n"
        "    import mosaic.losses.structure_prediction as sp\n"
        f"    structural_loss = {weight} * ({expression})\n"
        "    return model.build_loss(loss=structural_loss, features=features), []\n"
    )


def test_novelty_traces_used_terms_not_imports_names_or_models(proposal_search):
    controller, _ = proposal_search
    extract = controller.freeze_proposal.__globals__["native_loss_terms"]
    source = _novelty_source(["IPTMLoss", "PLDDTLoss"])
    changed = source.replace("as sp", "as native").replace("sp.", "native.")
    changed = changed.replace("structural_loss", "renamed_objective").replace("1 *", "0.003 *")
    changed = changed.replace(
        "    renamed_objective =",
        "    from mosaic.losses.structure_prediction import HelixLoss\n"
        "    unused = native.WithinBinderPAE()\n"
        "    dead = model.build_loss(loss=unused, features=features)\n"
        "    # HelixLoss() is not a constructed objective term.\n"
        "    renamed_objective =")
    changed = "from mosaic.models.af2 import AF2\nSTAGES = [1, 2, 3]\n" + changed
    assert extract(source, ROOT) == extract(changed, ROOT) == ["IPTMLoss", "PLDDTLoss"]
    aliased = source.replace("import mosaic.losses.structure_prediction as sp",
                            "from mosaic.losses.structure_prediction import IPTMLoss as I, PLDDTLoss as P")
    aliased = aliased.replace("sp.IPTMLoss", "I").replace("sp.PLDDTLoss", "P")
    assert extract(aliased, ROOT) == ["IPTMLoss", "PLDDTLoss"]


@pytest.mark.parametrize("replacement", [
    'getattr(sp, "IPTMLoss")()',
    "make_structural_loss()",
    "sp.NotANativeLoss()",
    "(sp.IPTMLoss() if hotspots else sp.PLDDTLoss())",
])
def test_novelty_unsupported_extraction_is_repairable_before_freeze(proposal_search, replacement):
    controller, candidate = proposal_search
    controller.c["novelty_bonus_max"] = 0.02
    directory = candidate(1, 1, 0.7)
    source = _novelty_source(["IPTMLoss"]).replace("sp.IPTMLoss()", replacement)
    workspace = controller.work / "agents/1/optimizer.py"
    workspace.write_text(source)
    with pytest.raises(ValueError, match="unsupported novelty extraction"):
        controller.freeze_proposal(1, directory)
    assert not (directory / "optimizer.py").exists()
    controller.c["novelty_bonus_max"] = 0
    controller.freeze_proposal(1, directory)
    assert (directory / "optimizer.py").read_text() == source


def test_novelty_weight_only_native_starter_refinements_receive_zero(proposal_search):
    controller, candidate = proposal_search
    controller.c["novelty_bonus_max"] = 0.02
    for agent in (1, 2):
        controller.freeze_proposal(agent, candidate(agent, 1, agent * 0.2))
        controller.db.execute("UPDATE experiments SET manifest_json='{}' WHERE agent=?", (agent,))
    controller.db.commit()
    controller.assign_novelty(1)
    records = [json.loads(row[0]) for row in controller.db.execute("SELECT novelty_json FROM experiments")]
    assert len(records[0]["terms"]) == 7
    assert records[0]["terms"] == records[1]["terms"]
    assert all(record["value"] == record["bonus"] == 0 for record in records)


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_novelty_round_symmetry_prior_neighbors_and_immutable_accounting(proposal_search, order):
    controller, candidate = proposal_search
    controller.c["novelty_bonus_max"] = 0.02

    def accept(agent, round_number, terms):
        parent = f"agent-{agent}-round-{round_number - 1}" if round_number > 1 else None
        directory = candidate(agent, round_number, agent * 0.2, parent=parent)
        (controller.work / "agents" / str(agent) / "optimizer.py").write_text(
            _novelty_source(terms, weight=round_number))
        controller.freeze_proposal(agent, directory)
        controller.db.execute(
            "UPDATE experiments SET manifest_json='{}',status='succeeded',score=0.4 WHERE agent=? AND round=?",
            (agent, round_number))
        controller.db.commit()
        return directory

    directories = [accept(agent, 1, ["IPTMLoss"] if agent == 1 else ["IPTMLoss", "PLDDTLoss"])
                   for agent in order]
    frozen = [(directory / "optimizer.py").read_bytes() for directory in directories]
    controller.assign_novelty(1)
    original = dict(controller.db.execute("SELECT id,novelty_json FROM experiments").fetchall())
    for identifier, serialized in original.items():
        record = json.loads(serialized)
        peer = "agent-2-round-1" if identifier == "agent-1-round-1" else "agent-1-round-1"
        assert record["reference_distances"] == {peer: 0.5}
        assert record["value"] == 0.5
        assert record["bonus"] == pytest.approx(0.01)
    accept(1, 2, ["IPTMLoss"])
    accept(2, 2, ["WithinBinderPAE"])
    controller.assign_novelty(2)
    latest = {row["agent"]: json.loads(row["novelty_json"]) for row in controller.db.execute(
        "SELECT agent,novelty_json FROM experiments WHERE round=2")}
    assert latest[1]["value"] == latest[1]["bonus"] == 0
    assert latest[2]["value"] == 1
    assert latest[2]["bonus"] == 0.02
    assert set(latest[2]["reference_distances"]) == {
        "agent-1-round-1", "agent-2-round-1", "agent-1-round-2"}
    controller.assign_novelty(1)
    assert dict(controller.db.execute("SELECT id,novelty_json FROM experiments WHERE round=1")) == original
    assert [(directory / "optimizer.py").read_bytes() for directory in directories] == frozen


def test_novelty_requires_full_round_and_commits_nothing_on_bad_source(proposal_search):
    controller, candidate = proposal_search
    controller.c["novelty_bonus_max"] = 0.02
    controller.freeze_proposal(1, candidate(1, 1, 0.2))
    controller.db.execute("UPDATE experiments SET manifest_json='{}' WHERE agent=1")
    controller.db.commit()
    with pytest.raises(ValueError, match="every agent"):
        controller.assign_novelty(1)
    directory = candidate(2, 1, 0.4)
    controller.freeze_proposal(2, directory)
    controller.db.execute("UPDATE experiments SET manifest_json='{}' WHERE agent=2")
    controller.db.commit()
    # Simulate a legacy accepted recipe that cannot be statically attributed.
    (directory / "optimizer.py").write_text(_novelty_source(["IPTMLoss"]).replace("sp.IPTMLoss()", "factory()"))
    with pytest.raises(ValueError, match="unsupported novelty extraction"):
        controller.assign_novelty(1)
    assert all(row[0] is None for row in controller.db.execute("SELECT novelty_json FROM experiments"))


def test_novelty_publication_keeps_raw_score_and_result_unchanged(proposal_search, monkeypatch):
    import sys

    controller, candidate = proposal_search
    directory = candidate(1, 1, 0.2)
    record = {"method": "native-term-jaccard-v1", "terms": ["IPTMLoss"],
                  "reference_distances": {"peer": 1.0}, "value": 1.0, "bonus_max": 0.02, "bonus": 0.02}
    controller.db.execute("UPDATE experiments SET novelty_json=?", (json.dumps(record),))
    controller.db.commit()
    raw_result = {"score": 0.4, "iptm": 0.6}
    monkeypatch.setitem(sys.modules, "results", SimpleNamespace(
        ingest_result=lambda *args: ("design-id", raw_result)))
    row = controller.db.execute("SELECT * FROM experiments").fetchone()
    controller.publish(row)
    published = controller.db.execute("SELECT * FROM experiments").fetchone()
    assert published["score"] == 0.4
    assert json.loads(published["result_json"]) == raw_result
    records = controller.freeze_proposal.__globals__["history"](controller.db)
    assert records[0]["score"] == 0.4
    assert records[0]["novelty"] == record
    assert records[0]["novelty_bonus"] == 0.02
    assert records[0]["exploration_score"] == pytest.approx(0.42)
    assert records[0]["result"] == raw_result
    assert Path(records[0]["directory"]) == directory


def test_novelty_schema_migration_preserves_historical_provenance(proposal_search, tmp_path):
    import sqlite3

    controller, _ = proposal_search
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    with sqlite3.connect(legacy / "search.sqlite") as db:
        db.execute("CREATE TABLE experiments(id TEXT PRIMARY KEY, score REAL, manifest_json TEXT, result_json TEXT)")
        db.execute("INSERT INTO experiments VALUES ('old', 0.4, 'frozen manifest', 'frozen raw results')")
    connect = controller.freeze_proposal.__globals__["connect"]
    for _ in range(2):
        with connect(legacy) as db:
            row = db.execute("SELECT * FROM experiments").fetchone()
            assert dict(row) == {"id": "old", "score": 0.4, "manifest_json": "frozen manifest",
                                     "result_json": "frozen raw results", "novelty_json": None}
            presentation = controller.freeze_proposal.__globals__["exploration_record"](row)
            assert presentation["novelty"] is None
            assert presentation["novelty_bonus"] == 0
            assert presentation["exploration_score"] == presentation["score"] == 0.4


@pytest.fixture
def recovery_case(proposal_search, monkeypatch):
    import sys

    controller, candidate = proposal_search
    controller.agent_max_tokens = 10000000
    controller.c.update(agent_max_budget_usd=10, max_proposal_attempts=3,
                        agent_max_turns=12, agent_call_max_budget_usd=0.5,
                        agent_budget_headroom_usd=0.5, agent_token_headroom=1000000)
    monkeypatch.setitem(sys.modules, "results", SimpleNamespace(ingest_input=lambda *args: None))
    return controller, candidate


def recovery_response(cost, *, subtype="success", tokens=100000):
    return {"usage": {"input_tokens": tokens - 100, "output_tokens": 100},
                "session_id": "same-agent-session", "total_cost_usd": cost,
                "subtype": subtype, "is_error": subtype != "success", "result": "draft completed"}


def test_recovery_rejected_draft_repairs_same_round_and_preserves_attempts(recovery_case, monkeypatch):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)
    calls = []

    async def paid_call(args, *, cwd, log, **kwargs):
        calls.append(args)
        proposal = {"rationale": f"measured evidence; repair {len(calls)}",
                        "parent_experiment": "wrong-parent" if len(calls) == 1 else None}
        (cwd / "proposal.json").write_text(json.dumps(proposal))
        raw = json.dumps(recovery_response(len(calls) * 0.1))
        log.write_text(raw)
        return raw

    monkeypatch.setitem(controller.propose.__globals__, "command", paid_call)
    asyncio.run(controller.propose_round(1, 1))
    row = controller.db.execute("SELECT * FROM experiments WHERE agent=1").fetchone()
    assert row["status"] == "deferred"
    assert len(calls) == 2
    assert "--resume" not in calls[0]
    assert calls[1][calls[1].index("--resume") + 1] == "same-agent-session"
    attempts = sorted((directory / "proposal-attempts").iterdir())
    assert len(attempts) == 2
    for attempt in attempts:
        assert (attempt / "optimizer.py").is_file()
        assert (attempt / "proposal.json").is_file()
        assert (attempt / "agent.json").is_file()
        assert "history" in json.loads((attempt / "decision-context.json").read_text())
    repaired = json.loads((attempts[1] / "decision-context.json").read_text())
    assert "first-round parent must be null" in repaired["feedback"]
    assert "first-round parent must be null" in repaired["prompt"]
    assert json.loads((attempts[0] / "proposal.json").read_text())["parent_experiment"] == "wrong-parent"
    account = controller.db.execute("SELECT * FROM agents WHERE id=1").fetchone()
    assert account["tokens"] == 200000
    assert account["dollars"] == pytest.approx(0.2)
    frozen = (directory / "optimizer.py").read_bytes()
    asyncio.run(controller.propose_round(1, 1))
    assert len(calls) == 2
    assert (directory / "optimizer.py").read_bytes() == frozen


@pytest.mark.parametrize("subtype", ["error_max_turns", "error_max_budget_usd"])
def test_recovery_bounded_stop_accepts_only_fresh_valid_draft(recovery_case, monkeypatch, subtype):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)

    async def paid_call(args, *, cwd, log, **kwargs):
        (cwd / "proposal.json").write_text(json.dumps({"rationale": "fresh bounded draft", "parent_experiment": None}))
        log.write_text(json.dumps(recovery_response(0.2, subtype=subtype)))
        raise RuntimeError("CLI exited with bounded-turn error")

    monkeypatch.setitem(controller.propose.__globals__, "command", paid_call)
    asyncio.run(controller.propose_round(1, 1))
    assert controller.db.execute("SELECT status FROM experiments WHERE agent=1").fetchone()[0] == "deferred"
    assert len(list((directory / "proposal-attempts").iterdir())) == 1
    assert controller.db.execute("SELECT tokens FROM agents WHERE id=1").fetchone()[0] == 100000


def test_recovery_attempt_limit_survives_resume_and_stale_proposal_is_not_accepted(recovery_case, monkeypatch):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)
    calls = []

    async def stalled(args, *, log, **kwargs):
        calls.append(args)
        raw = json.dumps(recovery_response(len(calls) * 0.1, subtype="error_max_turns"))
        log.write_text(raw)
        return raw

    monkeypatch.setitem(controller.propose.__globals__, "command", stalled)
    asyncio.run(controller.propose_round(1, 1))
    asyncio.run(controller.propose_round(1, 1))
    assert len(calls) == 3
    assert not (directory / "manifest.json").exists()
    assert controller.db.execute("SELECT tokens FROM agents WHERE id=1").fetchone()[0] == 300000
    assert controller.db.execute("SELECT status FROM experiments WHERE agent=1").fetchone()[0] == "failed"


@pytest.mark.parametrize("failure", ["timeout", "cancelled", "invalid_usage"])
def test_recovery_unknown_usage_retains_reservation_and_attempt(recovery_case, monkeypatch, failure):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)

    async def interrupted(args, *, cwd, log, **kwargs):
        (cwd / "proposal.json").write_text('{"rationale":"unfinished","parent_experiment":null}')
        log.write_text('{"partial":true}')
        if failure == "timeout":
            raise TimeoutError("stalled generation")
        if failure == "cancelled":
            raise asyncio.CancelledError()
        return log.read_text()

    monkeypatch.setitem(controller.propose.__globals__, "command", interrupted)
    with pytest.raises((ValueError, KeyError, asyncio.CancelledError)):
        asyncio.run(controller.propose(1, directory))
    account = controller.db.execute("SELECT * FROM agents WHERE id=1").fetchone()
    assert account["tokens"] == 10000000
    assert account["dollars"] == 10
    with pytest.raises(RuntimeError, match="unresolved call accounting"):
        controller.call_limits(1)
    attempt, = (directory / "proposal-attempts").iterdir()
    assert json.loads((attempt / "proposal.json").read_text())["rationale"] == "unfinished"
    assert (attempt / "agent.json").read_text() == '{"partial":true}'
    assert "settled_at" not in json.loads((attempt / "accounting.json").read_text())
    assert not (directory / "manifest.json").exists()


def test_recovery_resumed_calls_use_remaining_cost_and_never_reset_usage(recovery_case, monkeypatch):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)
    controller.c["agent_max_budget_usd"] = 1.2
    calls = []

    async def paid_review(args, *, log, env, **kwargs):
        calls.append(args)
        assert env["CLAUDE_CODE_DISABLE_1M_CONTEXT"] == "1"
        assert args[args.index("--max-turns") + 1] == "12"
        raw = json.dumps(recovery_response(len(calls) * 0.4))
        log.write_text(raw)
        return raw

    monkeypatch.setitem(controller.propose.__globals__, "command", paid_review)
    asyncio.run(controller.propose(1, directory, review=True))
    asyncio.run(controller.propose(1, directory, review=True))
    assert float(calls[0][calls[0].index("--max-budget-usd") + 1]) == pytest.approx(0.5)
    assert float(calls[1][calls[1].index("--max-budget-usd") + 1]) == pytest.approx(0.3)
    account = controller.db.execute("SELECT * FROM agents WHERE id=1").fetchone()
    assert account["dollars"] == pytest.approx(0.8)
    assert account["tokens"] == 200000
    with pytest.raises(RuntimeError, match="dollar budget/headroom"):
        asyncio.run(controller.propose(1, directory, review=True))
    assert len(calls) == 2


def test_recovery_dynamic_token_headroom_and_deadline_block_calls(recovery_case):
    controller, _ = recovery_case
    controller.db.execute("INSERT INTO metadata VALUES ('largest_agent_call_tokens_1','3000000')")
    controller.db.execute("UPDATE agents SET tokens=6000000 WHERE id=1")
    controller.db.commit()
    with pytest.raises(RuntimeError, match="token budget/headroom"):
        controller.call_limits(1)
    controller.deadline = 0
    with pytest.raises(RuntimeError, match="deadline"):
        controller.call_limits(2)


def test_recovery_run_retries_unfrozen_failure_without_partial_scoring(recovery_case, monkeypatch):
    import asyncio

    controller, candidate = recovery_case
    candidate(1, 1, 0.7)
    controller.db.execute("UPDATE experiments SET status='failed',error='invalid draft' WHERE agent=1")
    controller.db.commit()
    calls = []

    async def retry(agent, round_number):
        calls.append((agent, round_number))

    async def forbidden_scoring(*args):
        pytest.fail("incomplete round must not launch GPU scoring")

    monkeypatch.setattr(controller, "propose_round", retry)
    monkeypatch.setattr(controller, "staged", forbidden_scoring)
    monkeypatch.setattr(controller, "assign_novelty", lambda _: pytest.fail("incomplete novelty barrier"))
    asyncio.run(controller.run())
    assert calls == [(1, 1), (2, 1)]


@pytest.mark.parametrize("zero", ["0", "0.0", "-0.0", "(1 - 1)", "ZERO"])
def test_novelty_excludes_zero_weight_terms_without_small_weight_threshold(proposal_search, zero):
    controller, _ = proposal_search
    extract = controller.freeze_proposal.__globals__["native_loss_terms"]
    source = "ZERO = 0\n" + _novelty_source(["IPTMLoss"])
    source = source.replace("sp.IPTMLoss()", f"sp.IPTMLoss() + {zero} * sp.PLDDTLoss()")
    assert extract(source, ROOT) == ["IPTMLoss"]
    tiny = _novelty_source(["IPTMLoss"]).replace(
        "sp.IPTMLoss()", "sp.IPTMLoss() + 1e-30 * sp.PLDDTLoss()")
    assert extract(tiny, ROOT) == ["IPTMLoss", "PLDDTLoss"]


def test_recovery_failed_unfrozen_attempt_resumes_without_resetting_account(recovery_case, monkeypatch):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)
    calls = []

    async def paid_call(args, *, cwd, log, **kwargs):
        calls.append(args)
        if len(calls) == 2:
            (cwd / "proposal.json").write_text('{"rationale":"repair after restart","parent_experiment":null}')
        raw = json.dumps(recovery_response(len(calls) * 0.2, subtype="error_max_turns" if len(calls) == 1 else "success"))
        log.write_text(raw)
        return raw

    monkeypatch.setitem(controller.propose.__globals__, "command", paid_call)
    with pytest.raises(FileNotFoundError):
        asyncio.run(controller.propose(1, directory))
    controller.update("agent-1-round-1", status="failed", error="generation hit turn limit before writing proposal")
    asyncio.run(controller.propose_round(1, 1))
    assert controller.db.execute("SELECT status FROM experiments WHERE agent=1").fetchone()[0] == "deferred"
    assert controller.db.execute("SELECT tokens FROM agents WHERE id=1").fetchone()[0] == 200000
    assert len(list((directory / "proposal-attempts").iterdir())) == 2
    context = json.loads((sorted((directory / "proposal-attempts").iterdir())[1] / "decision-context.json").read_text())
    assert "turn limit" in context["feedback"]


def test_recovery_regressing_cumulative_cost_does_not_release_reservation(recovery_case, monkeypatch):
    import asyncio

    controller, candidate = recovery_case
    directory = candidate(1, 1, 0.7)
    controller.db.execute("UPDATE agents SET session='same-agent-session',tokens=100000,dollars=0.5 WHERE id=1")
    controller.db.commit()

    async def zeroed_cost(args, *, log, **kwargs):
        raw = json.dumps(recovery_response(0.1))
        log.write_text(raw)
        return raw

    monkeypatch.setitem(controller.propose.__globals__, "command", zeroed_cost)
    with pytest.raises(ValueError, match="inconsistent session/cumulative cost"):
        asyncio.run(controller.propose(1, directory, review=True))
    with pytest.raises(RuntimeError, match="unresolved call accounting"):
        controller.call_limits(1)
    assert controller.db.execute("SELECT dollars FROM agents WHERE id=1").fetchone()[0] == 10
