#!/usr/bin/env python3
"""Generate tiny ONNX fixtures for c-api-examples/paraformer-timestamps-test.cc.

Requires numpy and onnx. Generated models exercise the real Paraformer forward,
decoder and C API; they are deterministic contract fixtures, not speech models.
"""
import argparse
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def generate(destination):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "tokens.txt").write_text(
        "<blank> 0\n<s> 1\n</s> 2\n今天 3\n天气 4\n", encoding="utf-8")
    for inputs_count in (2, 3):
        for outputs_count in (2, 4):
            for mismatch in ((False, True) if outputs_count == 4 else (False,)):
                inputs = [helper.make_tensor_value_info("speech", TensorProto.FLOAT, [1, "T", 80]),
                          helper.make_tensor_value_info("speech_lengths", TensorProto.INT32, [1])]
                if inputs_count == 3:
                    inputs.append(helper.make_tensor_value_info("bias_embed", TensorProto.FLOAT, [1, 1, 4]))
                logits = np.full((1, 3, 5), -10, dtype=np.float32)
                logits[0, np.arange(3), [3, 4, 2]] = 10
                values = [("logits", logits), ("token_num", np.array([3], dtype=np.float32))]
                if outputs_count == 4:
                    peak = np.zeros((1, 50), dtype=np.float32)
                    peak[0, [5, 15] if mismatch else [5, 15, 25]] = 1
                    values.extend([("us_alphas", np.zeros((1, 50), dtype=np.float32)), ("us_cif_peak", peak)])
                nodes, outputs = [], []
                for name, value in values:
                    nodes.append(helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value)))
                    outputs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, list(value.shape)))
                model = helper.make_model(helper.make_graph(nodes, "paraformer-timestamp-contract", inputs, outputs),
                                          opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
                helper.set_model_props(model, {"model_type": "paraformer", "vocab_size": "5",
                    "lfr_window_size": "1", "lfr_window_shift": "1",
                    "neg_mean": ",".join(["0"] * 80), "inv_stddev": ",".join(["1"] * 80)})
                onnx.checker.check_model(model)
                suffix = "-mismatch" if mismatch else ""
                onnx.save(model, destination / f"input{inputs_count}-output{outputs_count}{suffix}.onnx")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate(parser.parse_args().destination)
