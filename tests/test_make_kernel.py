"""Kaggle kernel generator (plan Task 5): the q4/q5 flow as code."""
import ast
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("make_kernel", os.path.join(ROOT, "tools", "kaggle", "make_kernel.py"))
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)

QUEUE = ["gate --config configs/models/smollm2_1p7b.yaml --n 30",
         "baseline --config configs/models/smollm2_1p7b.yaml --no-difficulty --no-head-stats",
         "latency --config configs/models/smollm2_1p7b.yaml",
         "sweep --config configs/replication_smollm2.yaml --minimum --skip-existing"]


def _src(**kw):
    args = dict(qid="r1", queue=QUEUE, results_dirname="results_smollm2", archive_name=None, gates=2)
    args.update(kw)
    return mk.render_runner(**args)


def test_render_runner_parses_and_pins():
    src = _src()
    ast.parse(src)
    for c in QUEUE:
        assert c in src
    for s in ("results_smollm2", "CUDA_VISIBLE_DEVICES", "torch==2.14.1", "transformers==5.22.1", "bitsandbytes==0.50.2", "accelerate==1.15.0", "QID = 'r1'", '{QID}_results.tgz'):
        assert s in src


def test_kernel_stops_on_gate_failure():
    src = _src()
    assert "GATES = 2" in src and "i < GATES" in src


def test_render_runner_no_archive():
    assert "ARCHIVE = None" in _src()
    assert "ARCHIVE = 'q5_results.tgz.bin'" in _src(archive_name="q5_results.tgz.bin")


def test_metadata(tmp_path):
    meta = mk.kernel_metadata("arushb", "r1", "smollm2")
    assert meta["id"] == "arushb/cot-r1-smollm2" and meta["code_file"] == "run_r1.py"
    assert meta["is_private"] is True and meta["enable_gpu"] is True and meta["enable_internet"] is True and meta["kernel_type"] == "script"
    assert meta["dataset_sources"] == ["arushb/cot-r1-inputs"]
