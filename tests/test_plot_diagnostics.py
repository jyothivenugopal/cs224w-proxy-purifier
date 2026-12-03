"""Tests for saved diagnostic plotting script."""
import json
from pathlib import Path
import pytest

from experiments.cora_wikics import plot_diagnostics as pd_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_fmt_signed_avoids_negative_zero():
    assert pd_mod.fmt_signed(-0.0001, 3) == "0.000"
    assert pd_mod.fmt_signed(0.0001, 1) == "0.0"
    assert pd_mod.fmt_signed(0.0153, 3) == "+0.015"
    assert pd_mod.fmt_signed(-0.0153, 3) == "-0.015"


def test_aggregate_alignment_curves_averages_splits_within_seed_first():
    # Two seeds, two splits on wikics/gcn; other groups have one split each.
    evidence = {}
    for group in pd_mod.GROUPS:
        ds, arch = group.split("/")
        splits = (0, 1) if group == "wikics/gcn" else (0,)
        for seed in (101, 102):
            for split in splits:
                val = float(seed - 100) * (10.0 if split == 0 else 20.0)
                curves = {}
                for variant in ("proxy", "purifier", "full"):
                    curves[f"{variant}_alignment.json.gz"] = {
                        "points": [
                            {"epoch": 1, "loss": val, "instance": val, "kl": val * 1000.0},
                            {"epoch": 200, "loss": val / 2.0, "instance": val / 2.0, "kl": val * 500.0},
                        ]
                    }
                evidence[f"{ds}-{arch}-split{split:02d}-seed{seed}"] = {
                    "record": {"seed": seed, "split": split},
                    "curves": curves,
                }
    agg = pd_mod.aggregate_alignment_curves(evidence)
    # wikics/gcn epoch 1: seed 101 mean = (10+20)/2 = 15, seed 102 mean = (20+40)/2 = 30 -> mean 22.5
    assert agg["wikics/gcn"]["full"]["epochs"] == [1, 200]
    assert agg["wikics/gcn"]["full"]["series"]["loss"]["mean"][0] == pytest.approx(22.5)
    assert agg["wikics/gcn"]["full"]["series"]["kl"]["mean"][0] == pytest.approx(22.5)


def test_generate_all_refuses_existing_directory_and_matches_committed_inputs(tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        pd_mod.generate_all(REPO_ROOT, existing)

    out = tmp_path / "figures"
    receipt = pd_mod.generate_all(REPO_ROOT, out)
    for name in ("alignment_objective.png", "wikics_class_shift.png", "selected_overview.png", "figures.json"):
        assert (out / name).is_file()
        assert (out / name).stat().st_size > 0

    committed = json.loads((REPO_ROOT / "experiments/figures/diagnostics-2026-11-29/figures.json").read_text())
    assert receipt["inputs"] == committed["inputs"]
    assert receipt["script_sha256"] == committed["script_sha256"]
    assert set(receipt["files"]) == set(committed["files"])
