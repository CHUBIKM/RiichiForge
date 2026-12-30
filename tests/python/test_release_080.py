"""Release regressions that run without CUDA, Slurm or training data."""

import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "bench"


def test_release_versions_agree():
    project = (ROOT / "pyproject.toml").read_text()
    version = re.search(r'^version = "([^"]+)"', project, re.M)[1]
    assert (
        f"project(RiichiForge VERSION {version} LANGUAGES CXX)"
        in (ROOT / "CMakeLists.txt").read_text()
    )
    citation = (ROOT / "CITATION.cff").read_text()
    assert f'version: "{version}"' in citation and f"/tag/v{version}" in citation


def test_regenerated_trajectory_inputs(tmp_path):
    audit = runpy.run_path(str(BENCH / "continuous/audit_continuous.py"))
    work = tmp_path / "run"
    shutil.copytree(audit["DATA"], work)
    inputs = work / "inputs"
    inputs.mkdir()
    teacher = audit["read"](audit["SOURCE"] / "teacher.json")
    teacher["job"] = "new-run"
    teacher["shards"][0]["elapsed_s"] += 0.001
    manifest = inputs / "teacher.json"
    manifest.write_text(json.dumps(teacher, sort_keys=True))
    source = hashlib.sha256(manifest.read_bytes()).hexdigest()
    for kind in audit["KINDS"]:
        (inputs / kind).mkdir()
        shutil.copyfile(audit["SOURCE"] / kind / "bc.json", inputs / kind / "bc.json")
    for path in work.rglob("*.json"):
        record = audit["read"](path)
        if "source" in record:
            record["source"] = source
            path.write_text(json.dumps(record))
    assert audit["audit"](work) == audit["audit"]()
    trial = work / "low/resnet-512-93011.json"
    data = audit["read"](trial)
    for field in ("source", "initial", "bc"):
        trial.write_text(json.dumps({**data, field: "f" * 64}))
        with pytest.raises(ValueError, match="mismatched " + field):
            audit["audit"](work)
    trial.write_text(json.dumps(data))
    for field in ("labels_sha", "obs_sha", "seed"):
        fold = teacher["shards"][0]
        original = fold[field]
        fold[field] = 0
        manifest.write_text(json.dumps(teacher))
        with pytest.raises(ValueError, match="teacher data"):
            audit["audit"](work)
        fold[field] = original


@pytest.mark.parametrize(
    "script,path",
    [
        ("scaling/audit_scaling.py", "resnet-w4-n4096.json"),
        ("cross_arch/audit_cross_arch.py", "70853/mlp/train-512.json"),
    ],
)
def test_audits_fail_closed(tmp_path, script, path):
    code = BENCH / script
    audit = runpy.run_path(str(code))
    folder = tmp_path / "corrupt"
    shutil.copytree(audit["DEFAULT"], folder)
    record = folder / path
    data = json.loads(record.read_text())
    if "history" in data:
        audit["audit"](folder, rerun=True)
        data["history"][2]["ranks"][1]["after"]["p"] = "0" * 64
    else:
        data["matching_games"] = 0
    record.write_text(json.dumps(data))
    with pytest.raises(AssertionError):
        audit["audit"](folder)
    for flag in ("-O", "-OO"):
        proc = subprocess.run(
            [sys.executable, flag, str(code), str(folder)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode != 0 and "Verified" not in proc.stdout
        assert "Enable Python assertions" in proc.stderr


def test_scaling_launch_and_check_imports(tmp_path):
    # Exercise the same module paths as the torchrun worker in a clean interpreter.
    env = os.environ.copy()
    env["PYTHON"] = sys.executable
    subprocess.run(
        ["bash", "bench/scaling/launch.sh", "--help"],
        env=env,
        check=True,
        cwd=ROOT,
    )
    paths = [str(BENCH / p) for p in ("scaling", "phase_a", "continuous", "tenhou")]
    env["PYTHONPATH"] = os.pathsep.join(paths + [env.get("PYTHONPATH", "")])
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import check_single, check_update, run, torch
from pathlib import Path
import hashlib, json
for kind in ("mlp", "resnet", "transformer"):
    torch.manual_seed(72613)
    net, initial = run.initial_model(kind, None)
    torch.manual_seed(72613)
    assert run.initial_model(kind, None)[1] == initial
    folder = Path(kind)
    folder.mkdir()
    torch.save(net.state_dict(), folder / "bc.pt")
    source = Path("teacher.json")
    source.write_text("{}")
    if kind == "mlp":
        net = run.from_bc(folder, 1, device="cpu")
    meta = dict(kind=kind, teacher="open_ukeire", precision="fp32", selected=1,
                source=hashlib.sha256(source.read_bytes()).hexdigest(),
                pilot=[dict(scale=1, wins=.84, initial=run.weights(net))])
    (folder / "bc.json").write_text(json.dumps(meta))
    loaded, _ = run.initial_model(kind, Path("."))
    assert run.weights(loaded) == run.weights(net)
""",
        ],
        cwd=tmp_path,
        env=env,
        check=True,
    )
