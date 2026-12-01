# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compare a disk-backed BF16 Llama SGD step with ordinary Transformers autograd."""

import argparse
import json
import math
import tempfile
from pathlib import Path

import torch
from job import SAMPLES, DenseStep, _TempDirRef, prepare_checkpoint, safetensors_refs
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def training_loss(model, tokens):
    return model(input_ids=tokens, labels=tokens, use_cache=False).loss


@torch.no_grad()
def compare_updates(model, step, original, updated):
    """Compare the SGD deltas and install the streamed weights for a second loss measurement."""
    squared_error = 0.0
    squared_reference = 0.0
    compared = 0
    for name, parameter in model.named_parameters():
        for key in step.tiles.get(name, (name,)):
            reference = parameter
            base = original[key].materialize().to(parameter.device, dtype=torch.float32)
            if key != name:
                start = int(key.rsplit(".", 1)[1])
                reference = parameter[start : start + base.shape[0]]
            candidate = updated[key].materialize().to(parameter.device, dtype=torch.float32)
            assert candidate.shape == reference.shape == base.shape, key
            reference_delta = reference.float() - base
            error = candidate - reference.float()
            squared_reference += torch.dot(reference_delta.flatten(), reference_delta.flatten()).item()
            squared_error += torch.dot(error.flatten(), error.flatten()).item()
            compared += reference.numel()
            reference.copy_(candidate)
    assert compared == sum(parameter.numel() for parameter in model.parameters())
    assert squared_reference > 0, "The reference SGD step changed no weights"
    return compared, math.sqrt(squared_error / squared_reference)


def validate(model_dir, workspace, device, learning_rate):
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    if config.model_type != "llama" or config.tie_word_embeddings:
        raise ValueError("Provide an untied Llama checkpoint")
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokens = tokenizer(SAMPLES["site-1"], return_tensors="pt", truncation=True, max_length=64).input_ids.to(device)

    index = prepare_checkpoint(model_dir, workspace / "prepared", config.vocab_size)
    weight_map = json.loads(index.read_text())["weight_map"]
    shards = {shard: safetensors_refs(str(index.parent / shard)) for shard in set(weight_map.values())}
    original = {name: shards[shard][name] for name, shard in weight_map.items()}
    if any(ref.get_metadata().dtype != "BF16" for ref in original.values()):
        raise ValueError("Provide checkpoint tensors stored in BF16")
    output = workspace / "step"
    output.mkdir()
    step = DenseStep(config, original, _TempDirRef(str(output)), device, learning_rate)
    dense_before, updated = step.run(tokens)

    model = (
        AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, attn_implementation="eager", dtype=torch.bfloat16
        )
        .to(device)
        .eval()
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, foreach=False)
    reference_before = training_loss(model, tokens)
    reference_before.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        reference_after = training_loss(model, tokens).item()
        compared, update_error = compare_updates(model, step, original, updated)
        dense_after = training_loss(model, tokens).item()

    return {
        "learning_rate": learning_rate,
        "parameters_compared": compared,
        "prompt_tokens": tokens.numel(),
        "loss_before": {"streamed": dense_before, "transformers": reference_before.item()},
        "loss_after": {"streamed": dense_after, "transformers": reference_after},
        "relative_l2_error_of_sgd_update": update_error,
    }


def comparison_checks(result):
    checks = {}
    for stage, limit in (("loss_before", 0.01), ("loss_after", 0.10)):
        losses = result[stage]
        checks[f"{stage}_absolute_error"] = (abs(losses["streamed"] - losses["transformers"]), limit)
    checks["relative_l2_error_of_sgd_update"] = (result["relative_l2_error_of_sgd_update"], 0.10)
    return {
        name: {"value": value, "limit": limit, "passed": math.isfinite(value) and 0 <= value <= limit}
        for name, (value, limit) in checks.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--workspace", required=True, type=Path, help="Existing directory on the checkpoint filesystem")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    with tempfile.TemporaryDirectory(prefix="llama-bf16-reference-", dir=args.workspace) as tmp:
        result = validate(args.model_dir, Path(tmp), args.device, args.learning_rate)
    result["checks"] = comparison_checks(result)
    result["passed"] = all(check["passed"] for check in result["checks"].values())
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
