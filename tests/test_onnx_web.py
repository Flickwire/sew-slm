"""The web model's `num_logits_to_keep` input: last-position logits match the full output."""
import os
import shutil

import pytest

np = pytest.importorskip("numpy")
ort = pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from sewslm.onnx_web import main as add_keep  # noqa: E402

WEB_MODEL = os.path.join(os.path.dirname(__file__), "..", "web", "public", "models", "sew-slm", "onnx",
                         "model_quantized.onnx")


def run(path, ids, keep):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    T = ids.shape[1]
    feed = {"input_ids": ids, "attention_mask": np.ones((1, T), np.int64),
            "position_ids": np.arange(T, dtype=np.int64)[None], "num_logits_to_keep": np.array(keep, np.int64)}
    for i in range(6):
        for kv in ("key", "value"):
            feed[f"past_key_values.{i}.{kv}"] = np.zeros((1, 6, 0, 64), np.float32)
    return s.run(["logits"], feed)[0]


def test_web_model_keeps_last_logits(tmp_path):
    path = str(tmp_path / "m.onnx")
    shutil.copy(WEB_MODEL, path)
    add_keep(path)  # already applied: must be a no-op
    ids = np.random.default_rng(0).integers(16, 8000, (1, 40)).astype(np.int64)
    full = run(path, ids, 0)
    assert full.shape == (1, 40, 8192)
    last = run(path, ids, 1)
    assert last.shape == (1, 1, 8192)
    assert np.abs(full[:, -1:] - last).max() < 1e-4
    assert (full[:, -1].argmax(-1) == last[:, 0].argmax(-1)).all()
