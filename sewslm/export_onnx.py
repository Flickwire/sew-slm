"""Export the Hugging Face model to ONNX for transformers.js (browser, WASM/WebGPU).

  python -m sewslm.export_onnx --hf hf_export --out hf_export --web web/public/models/sew-slm

`--out` gets both ONNX files (e.g. the Hugging Face export, for transformers.js users);
`--web` gets only what the website needs: configs, tokenizer and the 8-bit model.

Writes the transformers.js layout:
  config.json, generation_config.json, tokenizer.json, tokenizer_config.json, ...
  onnx/model.onnx             full precision, with KV cache inputs/outputs
  onnx/model_quantized.onnx   8-bit weights (dynamic quantisation)
and checks both against PyTorch. Both get a `num_logits_to_keep` input (see sewslm/onnx_web.py),
so generation computes the output layer for the last position only.
"""
import argparse
import os
import shutil
import tempfile

import numpy as np
import torch


def export(hf_dir, out_dir):
    from optimum.exporters.onnx import main_export

    with tempfile.TemporaryDirectory() as tmp:
        main_export(hf_dir, output=tmp, task="text-generation-with-past", opset=17, device="cpu",
                    do_validation=False)
        os.makedirs(os.path.join(out_dir, "onnx"), exist_ok=True)
        for f in os.listdir(tmp):
            src = os.path.join(tmp, f)
            if f.endswith(".onnx") or f.endswith(".onnx_data"):
                shutil.move(src, os.path.join(out_dir, "onnx", f))
            elif os.path.isfile(src) and not os.path.exists(os.path.join(out_dir, f)):
                shutil.move(src, os.path.join(out_dir, f))  # keep files already in the HF export


def quantize(out_dir):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src = os.path.join(out_dir, "onnx", "model.onnx")
    dst = os.path.join(out_dir, "onnx", "model_quantized.onnx")
    quantize_dynamic(src, dst, weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gather"])
    return dst


def onnx_logits(path, ids, n_layer, n_kv, head_dim):
    import onnxruntime as ort

    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = {i.name for i in sess.get_inputs()}
    B, T = ids.shape
    feed = {"input_ids": ids.astype(np.int64), "attention_mask": np.ones((B, T), dtype=np.int64)}
    if "num_logits_to_keep" in names:
        feed["num_logits_to_keep"] = np.array(0, dtype=np.int64)  # all positions
    if "position_ids" in names:
        feed["position_ids"] = np.tile(np.arange(T, dtype=np.int64), (B, 1))
    for i in range(n_layer):
        for kv in ("key", "value"):
            name = f"past_key_values.{i}.{kv}"
            if name in names:
                feed[name] = np.zeros((B, n_kv, 0, head_dim), dtype=np.float32)
    return sess.run(["logits"], feed)[0]


def verify(hf_dir, out_dir, T=128):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(hf_dir).eval()
    c = model.config
    hd = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    torch.manual_seed(0)
    ids = torch.randint(0, c.vocab_size, (2, T))
    with torch.no_grad():
        ref = model(ids).logits.numpy()
    report = {}
    for name in ("model.onnx", "model_quantized.onnx"):
        got = onnx_logits(os.path.join(out_dir, "onnx", name), ids.numpy(), c.num_hidden_layers,
                          c.num_key_value_heads, hd)
        report[name] = {"max_abs_diff": float(np.abs(got - ref).max()),
                        "top1_agreement": float((got.argmax(-1) == ref.argmax(-1)).mean()),
                        "size_mb": os.path.getsize(os.path.join(out_dir, "onnx", name)) / 1e6}
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default="hf_export")
    ap.add_argument("--out", default="hf_export")
    ap.add_argument("--web", default=None, help="also copy the files the website needs here")
    a = ap.parse_args()
    export(a.hf, a.out)
    quantize(a.out)
    from .onnx_web import main as add_keep
    for name in ("model.onnx", "model_quantized.onnx"):
        add_keep(os.path.join(a.out, "onnx", name))
    rep = verify(a.hf, a.out)
    for k, v in rep.items():
        print(f"{k}: {v['size_mb']:.1f} MB  max|diff| {v['max_abs_diff']:.2e}  top-1 agreement {v['top1_agreement']:.1%}")
    assert rep["model.onnx"]["max_abs_diff"] < 1e-3, "ONNX export mismatch"
    if a.web:
        copy_for_web(a.out, a.web)


WEB_FILES = ["config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "onnx/model_quantized.onnx"]


def copy_for_web(src, dst):
    shutil.rmtree(dst, ignore_errors=True)
    for f in WEB_FILES:
        if os.path.exists(os.path.join(src, f)):
            os.makedirs(os.path.dirname(os.path.join(dst, f)), exist_ok=True)
            shutil.copy(os.path.join(src, f), os.path.join(dst, f))
    print(f"website model files -> {dst}")


if __name__ == "__main__":
    main()
