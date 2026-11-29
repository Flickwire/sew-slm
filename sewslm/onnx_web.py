"""Speed-ups for the exported ONNX decoder, applied after quantisation.

  python -m sewslm.onnx_web web/public/models/sew-slm/onnx/model_quantized.onnx

Adds a `num_logits_to_keep` input (int64 scalar), which transformers.js sets to 1 while
generating: the final norm and the 8,192-way output layer then run only on the last
position(s) instead of every prompt token. 0 keeps all positions, so plain forward calls
behave as before. The file is changed in place; running it twice is a no-op.
"""
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

KEEP = "num_logits_to_keep"


def add_num_logits_to_keep(model):
    g = model.graph
    if any(i.name == KEEP for i in g.input):
        return False
    consumers = {}
    for n in g.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    prod = {o: n for n in g.node for o in n.output}
    # walk back from the logits to the input of the final norm (first node not in the norm/lm_head tail)
    lm_head = prod["logits"]
    norm_nodes = [n for n in g.node if n.name.startswith("/model/norm/")]
    if not norm_nodes or not lm_head.name.startswith("/lm_head/"):
        raise SystemExit("unexpected graph: no /model/norm or /lm_head nodes")
    norm_names = {n.name for n in norm_nodes}
    hidden = {i for n in norm_nodes for i in n.input if i in prod and prod[i].name not in norm_names}
    if len(hidden) != 1:
        raise SystemExit(f"expected one input to the final norm, found {hidden}")
    hidden = hidden.pop()
    kept = hidden + "_last"
    g.input.append(helper.make_tensor_value_info(KEEP, TensorProto.INT64, []))
    g.initializer.extend([
        numpy_helper.from_array(np.array([2**62], dtype=np.int64), "keep_end"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "keep_axis"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "keep_shape"),
    ])
    new = [
        helper.make_node("Neg", [KEEP], ["keep_neg"], name="/keep/Neg"),
        helper.make_node("Reshape", ["keep_neg", "keep_shape"], ["keep_start"], name="/keep/Reshape"),
        # start = -k: the last k positions; k = 0 gives start 0, so every position is kept
        helper.make_node("Slice", [hidden, "keep_start", "keep_end", "keep_axis"], [kept], name="/keep/Slice"),
    ]
    for n in norm_nodes:
        for j, i in enumerate(n.input):
            if i == hidden:
                n.input[j] = kept
    # insert the new nodes right after the node producing `hidden` (keeps topological order)
    idx = list(g.node).index(prod[hidden]) + 1
    for k, n in enumerate(new):
        g.node.insert(idx + k, n)
    # shapes recorded for the norm and output layer still say "every position"; drop them
    tail = {o for n in norm_nodes + [lm_head] for o in n.output}
    keep_vi = [v for v in g.value_info if v.name not in tail]
    del g.value_info[:]
    g.value_info.extend(keep_vi)
    # the logits' sequence dimension is now the number of kept positions
    for o in g.output:
        if o.name == "logits":
            o.type.tensor_type.shape.dim[1].dim_param = "num_logits"
    return True


def main(path):
    model = onnx.load(path)
    if add_num_logits_to_keep(model):
        onnx.checker.check_model(model)
        onnx.save(model, path)
        print(f"added {KEEP} -> {path}")
    else:
        print(f"{path} already has {KEEP}")


if __name__ == "__main__":
    main(sys.argv[1])
