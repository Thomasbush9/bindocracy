"""The i_pDAE family: the number, and the sidecar the two drivers share.

These import the driver modules directly, which nothing else here does. They
earn it twice over. `ipdae_max` is stored so that a column here and a column in
a BindCraft 2 table are the same quantity, and that claim is only worth
anything if something checks the formula against BindCraft 2's own. And the
pose/sidecar filename is spelled out in two drivers on purpose -- they run in
different containers and share no module -- so the guard against those two
drifting apart has to live somewhere.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

DRIVERS = Path(__file__).resolve().parents[1] / "drivers"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scorer():
    return _load("_score_designs", DRIVERS / "scorer" / "score_designs.py")


@pytest.fixture(scope="module")
def epitope():
    return _load("_epitope_metrics", DRIVERS / "functions" / "epitope_metrics.py")


def _bindcraft2_ipdae(cross_pae, contact):
    """`bindcraft/filters.py:121-167`, transcribed independently of the driver.

    Kept verbatim rather than factored: a shared helper would let a change to
    the driver's formula silently change what it is being compared against.
    """
    def anchored(pae, mask):
        n = mask.sum(-1).astype(np.float64)
        d0 = np.maximum(1.24 * (np.maximum(n, 19.0) - 15.0) ** (1 / 3) - 1.8, 1.0)
        tm = 1.0 / (1.0 + (pae / d0[:, None]) ** 2)
        return np.where(mask, tm, 0.0).sum(-1) / np.maximum(n, 1.0)

    return max(anchored(cross_pae, contact).max(),
               anchored(cross_pae.T, contact.T).max())


class _Output:
    """Only the two fields the metric reads, both mandatory on every backend's
    StructureModelOutput."""

    def __init__(self, pae, ca):
        self.pae = pae
        self.atom37_coords = np.zeros((len(ca), 37, 3), dtype=np.float32)
        self.atom37_coords[:, 1] = ca  # index 1 is CA in the atom37 order


def _complex(seed, binder_length=24, target_length=40, spread=9.0):
    rng = np.random.default_rng(seed)
    n = binder_length + target_length
    ca = rng.normal(0, spread, size=(n, 3)).astype(np.float32)
    pae = rng.uniform(0.3, 28.0, size=(n, n)).astype(np.float32)
    return ((pae + pae.T) / 2).astype(np.float32), ca


@pytest.mark.parametrize("seed", range(12))
def test_ipdae_max_is_bindcraft2s_own_number(scorer, seed) -> None:
    binder_length = 24
    pae, ca = _complex(seed, binder_length)
    contact = np.linalg.norm(
        ca[:binder_length][:, None, :] - ca[binder_length:][None, :, :], axis=-1
    ) <= 8.0
    if not contact.any():
        pytest.skip("no interface in this draw")

    expected = _bindcraft2_ipdae(
        pae[:binder_length, binder_length:].astype(np.float64), contact
    )
    got = scorer.ipdae_metrics(_Output(pae, ca), binder_length)["ipdae_max"]
    assert got == pytest.approx(expected, abs=1e-9)


def test_a_failed_dock_is_absent_not_zero(scorer) -> None:
    """Zero reads as a measured bad interface; there is no interface at all."""
    binder_length = 24
    ca = np.zeros((64, 3), dtype=np.float32)
    ca[binder_length:] = 500.0
    values = scorer.ipdae_metrics(_Output(np.full((64, 64), 9.0, np.float32), ca),
                                 binder_length)
    assert set(values) == {"bt_ipdae", "tb_ipdae", "ipdae_max", "ipdae_mean"}
    assert all(np.isnan(v) for v in values.values())


def test_the_max_is_never_below_the_mean(scorer) -> None:
    pae, ca = _complex(5, spread=4.0)
    values = scorer.ipdae_metrics(_Output(pae, ca), 24)
    assert values["ipdae_max"] >= values["ipdae_mean"]
    assert values["ipdae_max"] == max(values["bt_ipdae"], values["tb_ipdae"])
    assert all(0.0 <= v <= 1.0 for v in values.values())


def test_both_drivers_name_the_sidecar_the_same(scorer, epitope) -> None:
    """The convention is written twice because the drivers share no module.
    This is what keeps the second copy honest."""
    pose = Path("/runs/t/structures/complex/design-000007_s2.pdb")
    assert scorer.interface_pae_path(pose) == epitope.interface_pae_path(str(pose))
    assert scorer.interface_pae_path(pose).name == "design-000007_s2.pae.npz"


def _write_pose(path: Path, ca, binder_length) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines, serial = [], 1
    for i, position in enumerate(ca):
        chain = "A" if i < binder_length else "B"
        resseq = i + 1 if i < binder_length else i - binder_length + 1
        for atom in ("N", "CA", "C", "O"):
            x, y, z = position + (0.0 if atom == "CA" else 0.3)
            lines.append(
                f"ATOM  {serial:>5} {atom:<4} ALA {chain}{resseq:>4}    "
                f"{x:>8.3f}{y:>8.3f}{z:>8.3f}  1.00 90.00          {atom[0]:>2}"
            )
            serial += 1
    path.write_text("\n".join(lines) + "\nTER\nEND\n")


def test_the_epitope_reduction_reads_what_the_scorer_wrote(
    scorer, epitope, tmp_path,
) -> None:
    binder_length, target_length = 12, 20
    ca = np.zeros((binder_length + target_length, 3), dtype=np.float32)
    ca[:binder_length] = np.stack([
        np.arange(binder_length) * 3.0, np.full(binder_length, 5.0),
        np.zeros(binder_length),
    ], 1)
    ca[binder_length:] = np.stack([
        np.arange(target_length) * 3.0, np.zeros(target_length),
        np.zeros(target_length),
    ], 1)
    rng = np.random.default_rng(11)
    pae = rng.uniform(0.5, 15.0, size=(ca.shape[0], ca.shape[0])).astype(np.float32)
    pae = ((pae + pae.T) / 2).astype(np.float32)

    pose = tmp_path / "structures" / "complex" / "design-000001_s0.pdb"
    _write_pose(pose, ca, binder_length)
    assert scorer.save_interface_pae(_pae_output(pae), pose, tmp_path, binder_length)

    hotspots = {2, 3, 4}
    got = epitope.ipdae_at_epitope(str(pose), binder_length, hotspots,
                                   epitope.IPDAE_CUTOFF)

    cross = pae[:binder_length, binder_length:]
    contact = np.linalg.norm(
        ca[binder_length:][:, None, :] - ca[:binder_length][None, :, :], axis=-1
    ) <= epitope.IPDAE_CUTOFF
    wanted = np.array(sorted(hotspots))
    n = contact[wanted].sum(-1).astype(np.float64)
    d0 = np.maximum(1.24 * (np.maximum(n, 19.0) - 15.0) ** (1 / 3) - 1.8, 1.0)
    tm = 1.0 / (1.0 + (cross.T[wanted] / d0[:, None]) ** 2)
    expected = float(np.mean(
        (np.where(contact[wanted], tm, 0.0).sum(-1) / np.maximum(n, 1.0))[n > 0]
    ))
    assert got == pytest.approx(expected, abs=1e-9)

    # A hotspot the binder never reaches, and a pose with no sidecar at all.
    assert np.isnan(epitope.ipdae_at_epitope(
        str(pose), binder_length, {target_length - 1}, epitope.IPDAE_CUTOFF))
    scorer.interface_pae_path(pose).unlink()
    assert np.isnan(epitope.ipdae_at_epitope(
        str(pose), binder_length, hotspots, epitope.IPDAE_CUTOFF))


def _pae_output(pae):
    class _O:
        pass

    out = _O()
    out.pae = pae
    return out


def test_a_sidecar_from_another_pose_is_refused(scorer, epitope, tmp_path) -> None:
    """The sidecar carries the binder length it was written for. Reading one
    against the wrong pose would quietly score the wrong residues."""
    binder_length = 12
    ca = np.zeros((32, 3), dtype=np.float32)
    ca[:binder_length, 1] = 5.0
    ca[:binder_length, 0] = np.arange(binder_length) * 3.0
    ca[binder_length:, 0] = np.arange(20) * 3.0
    pae = np.full((32, 32), 6.0, dtype=np.float32)

    pose = tmp_path / "structures" / "complex" / "design-000002_s0.pdb"
    _write_pose(pose, ca, binder_length)
    scorer.save_interface_pae(_pae_output(pae), pose, tmp_path, binder_length)

    with pytest.raises(ValueError, match="belongs to another pose"):
        epitope.ipdae_at_epitope(str(pose), binder_length + 3, {2},
                                 epitope.IPDAE_CUTOFF)
