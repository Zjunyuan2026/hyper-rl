# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Exercise the offline reader with the actual CP snapshot writer and CPU AdamW."""

import json
import sys
from types import SimpleNamespace

import pytest
import torch

from examples.gsm8k.scripts import analyze_deepseek_v41_adamw as offline
from tests.st import _deepseek_v41_cp_consistency as check
from tests.st._context_parallel_gradients import _digest


def _archive(root, cp, reference, *, clipped=False, identical=False):
    folder = root / ("cp1" if cp == 1 else f"cp{cp}_replay")
    target = check.ProbeTarget(2, 1, 3, 6)
    writer = object.__new__(check._Comparison)
    writer.rank = 0
    writer.output = folder / "parameters"
    writer.output.mkdir(parents=True)
    writer.reference = root / "cp1/parameters" if reference else None
    writer.rows = [{"name": name} for name in ("a.weight", target.parameter, "b.weight")]
    writer.reference_rows = (json.loads((writer.reference / "comparison.json").read_text())["parameters"]
                             if reference else [])
    changed = cp != 1 and not identical
    # Only WKV and b fail the gradient checks. The passing tensor still contributes update error.
    sign = -1 if changed else 1
    gradients = [torch.tensor([2. if clipped else .01, sign * 1e-8]),
                 torch.tensor([[.002, .003], [sign * 1e-7, 0.], [.01, .03]]),
                 torch.tensor([sign * 1e-3, .01, 0. if changed else 1e-8])]
    params = [torch.nn.Parameter(torch.full_like(grad, .03)) for grad in gradients]
    writer.parameters = [(row["name"], param) for row, param in zip(writer.rows, params)]
    optimizer = torch.optim.AdamW(params, lr=1e-5, weight_decay=.01, foreach=False)
    for index, (param, grad) in enumerate(zip(params, gradients)):
        writer.current_digest = _digest(param.detach())
        writer.rows[index]["initial"] = writer._evaluate(index, "initial", param.detach())
        writer.rows[index]["gradient"] = writer._evaluate(index, "gradient", grad)
        param.grad = grad.clone()
    norm = float(torch.nn.utils.clip_grad_norm_(params, 1.))
    optimizer.step()
    for index, param in enumerate(params):
        writer.rows[index]["updated"] = writer._evaluate(index, "updated", param.detach())
    writer._check("updated")
    metrics = SimpleNamespace(policy_loss=0., kl_loss=0., total_loss=0., valid_tokens=2,
                              optimizer_steps=1, gradient_norm=norm)
    report = check._report(metrics, {"tokens": 2, "passed": True}, writer.rows, reference)
    report.update(cp=cp, routes={"mode": "capture" if cp == 1 else "replay"},
                  engram={"target": vars(target), "hash": [9, 10], "token_id": 13})
    sample = dict(hash=torch.tensor([9, 10]), token_id=13, embedding=torch.tensor([1., 0.]),
                  key_grad=gradients[1][1, :1])
    torch.save({"sample": sample, "gradient": gradients[1]}, folder / "engram.pt")
    (folder / "summary.json").write_text(json.dumps(report))
    return report


def _run(parent, **kwargs):
    root = parent / "cp_consistency_t4x1_cp1_r4x1_20261201_110000_1"
    ref = _archive(root, 1, None, **kwargs)
    for cp in (2, 4):
        _archive(root, cp, ref, **kwargs)
    (root / "engram_comparison.json").write_text("{}")
    return root


@pytest.mark.parametrize("clipped", [True, False])
def test_partial_coverage_and_token_effect(tmp_path, clipped):
    """Recover the exact contribution of an isolated HC flip without assigning unsaved errors."""
    root = _run(tmp_path, clipped=clipped)
    (tmp_path / "cp_consistency_t4x1_cp1_r4x1_20261202_110000_1").mkdir()
    result = offline.analyze(tmp_path, details=True)
    assert result["run"] == str(root)
    for name in ("cp2_replay", "cp4_replay"):
        measured = result[name]["measured"]
        sim = result[name]["simulation"]
        assert measured["sign_flips"] == 3
        assert measured["flips_ref_ge_1e_5"] == 1
        assert sim["verified_tensors"] == 2
        assert sim["total_tensors"] == 3
        assert not sim["missing_failed_gradients"] and not sim["rejected"]
        fractions = sim["estimated_fraction_of_total_error"]
        assert fractions["flip_large"] > 0 and fractions["other_small"] > 0
        assert fractions["flip_small"] == pytest.approx(measured["engram_error_fraction"], rel=1e-4)
        assert sum(fractions.values()) == pytest.approx(sim["measured_error_coverage"], rel=1e-4)
        assert sim["measured_error_coverage"] < 1.
        assert sim["token"]["removed_error_fraction"] == pytest.approx(fractions["flip_small"])
        assert sim["token"]["residual_update_relative_l2"] == pytest.approx(
            measured["relative_l2_excluding_engram_error"], rel=1e-4)


def test_cli_zero_error(tmp_path, capsys, monkeypatch):
    """A passing WKV is still available from the probe and zero energy has no percentage."""
    root = _run(tmp_path, identical=True)
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["analyze", str(root)])
    threads = torch.get_num_threads()
    try:
        offline.main()
    finally:
        torch.set_num_threads(threads)
    report = json.loads(capsys.readouterr().out)["cp4_replay"]
    assert report["measured"]["update_relative_l2"] == 0.
    assert report["simulation"]["verified_tensors"] == 1
    assert report["simulation"]["token"]["removed_error_fraction"] is None


def test_reject_bad_calibration_and_report_missing_snapshot(tmp_path):
    """An inconsistent CP1 delta invalidates the corresponding estimate only."""
    root = _run(tmp_path)
    torch.save(torch.zeros(3, 2), root / "cp1/parameters/0001-delta.pt")
    (root / "cp2_replay/parameters/0002-gradient.pt").unlink()
    report = offline.analyze(root)["cp2_replay"]["simulation"]
    assert report["token"] is None
    assert report["missing_failed_gradients"] == ["b.weight"]
    assert report["rejected"][0]["relative_reconstruction_errors"]["cp1_delta"] > 1.
    assert report["verified_tensors"] == 0
    assert report["estimated_fraction_of_total_error"] is None


def test_replay_norm_guard_and_signed_effect(tmp_path):
    """Reject a bad replay norm and retain negative energy reductions from cancellation."""
    root = _run(tmp_path)
    path = root / "cp2_replay/parameters/comparison.json"
    comparison = json.loads(path.read_text())
    comparison["parameters"][1]["updated"]["actual_norm"] *= 2
    path.write_text(json.dumps(comparison))
    path = root / "cp4_replay/engram.pt"
    probe = torch.load(path, weights_only=True)
    probe["sample"]["key_grad"] = torch.tensor([1e-5])
    torch.save(probe, path)
    result = offline.analyze(root)
    assert result["cp2_replay"]["simulation"]["token"] is None
    assert result["cp4_replay"]["simulation"]["token"]["removed_error_fraction"] < 0.


def test_mismatched_token_and_incomplete_run(tmp_path):
    """Never combine mismatched samples or silently analyze a non-probe run."""
    with pytest.raises(ValueError, match="CP_ENGRAM_PROBE"):
        offline.analyze(tmp_path)
    root = _run(tmp_path)
    path = root / "cp4_replay/engram.pt"
    probe = torch.load(path, weights_only=True)
    probe["sample"]["token_id"] += 1
    torch.save(probe, path)
    with pytest.raises(ValueError, match="disagrees"):
        offline.analyze(root)
