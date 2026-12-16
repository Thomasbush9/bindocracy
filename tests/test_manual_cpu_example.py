"""Run the documented CPU job against an external file; no Slurm or model assets."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "manual_cpu"


@pytest.mark.parametrize("changed", [False, True], ids=["external-input", "changed-after-prepare"])
def test_external_input_receipt(tmp_path, changed):
    source = tmp_path / "shared file.cif"
    source.write_bytes(b"data_fixture\n# no trailing newline")
    work = tmp_path / "experiment"
    subprocess.run([sys.executable, EXAMPLE / "prepare.py", work, "--input", source], check=True)
    if changed:
        # Same LF count; a stale file cannot pass just by producing the right number.
        source.write_bytes(b"data_changed\n# no trailing newline")
    subprocess.run(
        [sys.executable, "-m", "snakemake", "--snakefile", ROOT / "workflow/Snakefile",
         "--configfile", "index.yaml", "--executor", "local", "--cores", "1",
         "--resources", "db_writer=1"], cwd=work, check=True,
    )
    receipt = subprocess.run(
        [sys.executable, EXAMPLE / "verify.py", work], capture_output=True, text=True, check=False,
    )
    if changed:
        assert receipt.returncode != 0 and "worker did not succeed" in receipt.stderr
        task = json.loads((work / "runs/count-lf/tasks/0000/status.json").read_text())
        assert task["status"] == "failed"
    else:
        assert receipt.returncode == 0, receipt.stderr
        result = json.loads(receipt.stdout)
        assert result["status"] == "succeeded" and result["file_lf"] == 1

        # Scheduler and collection receipts still say succeeded. The verifier
        # must reject a changed stored value rather than echo expected.json.
        import duckdb

        with duckdb.connect(str(work / "campaign.duckdb")) as con:
            con.execute("UPDATE metrics SET value = 99 WHERE name = 'file_lf'")
        receipt = subprocess.run(
            [sys.executable, EXAMPLE / "verify.py", work], capture_output=True, text=True, check=False,
        )
        assert receipt.returncode != 0 and "unexpected database result" in receipt.stderr


def test_refuse_existing_dangling_destination(tmp_path):
    from bindocracy.experiment.prepare import prepare

    target = tmp_path / "other"
    work = tmp_path / "experiment"
    work.symlink_to(target)
    with pytest.raises(FileExistsError):
        prepare(work, account="account", partition="cpu")
    assert not target.exists()
