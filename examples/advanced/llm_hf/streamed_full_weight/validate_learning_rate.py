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

"""Run and score consecutive single-client SGD steps on a tiled Llama checkpoint."""

import argparse
import json
import math
import resource
import sys
import tempfile
import time
from pathlib import Path

import torch
from job import HEAD, ROW_CHUNK, SAMPLES, DenseStep, _TempDirRef, safetensors_refs, tile_key
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoTokenizer

TRAIN_PROMPT = "site_1_training"
HELD_OUT_PROMPTS = {
    "held_out_fruit": "Instruction: Name a fruit. Response: A banana is a fruit.",
    "held_out_vegetable": "Instruction: Name a vegetable. Response: Broccoli is a vegetable.",
}


def load_weights(index):
    weight_map = json.loads(index.read_text())["weight_map"]
    shards = {shard: safetensors_refs(str(index.parent / shard)) for shard in set(weight_map.values())}
    return {key: shards[shard][key] for key, shard in weight_map.items()}


@torch.no_grad()
def score(config, params, tokens, lengths, device):
    step = DenseStep(config, params, None, device)
    starts = set(((tokens // ROW_CHUNK) * ROW_CHUNK).unique().tolist())
    hidden = step.embedding(tokens, starts)
    length = tokens.shape[1]
    positions = torch.arange(length, device=device)[None, :]
    rope = step.rotary(hidden, positions)
    mask = hidden.new_full((length, length), torch.finfo(hidden.dtype).min).triu_(1)[None, None]
    for layer in range(config.num_hidden_layers):
        hidden = step.block(layer, mask, rope, hidden)
    hidden = step.norm(hidden[:, :-1])
    logits = torch.cat([step.head(start, hidden) for start in range(0, config.vocab_size, ROW_CHUNK)], dim=-1)
    labels = tokens[:, 1:].clone()
    labels[positions[:, :-1] >= (lengths - 1)[:, None]] = -100
    per_token_loss = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    return (per_token_loss.sum(dim=1) / (lengths - 1)).tolist()


def trial(args):
    if args.device == "cuda":
        torch.cuda.set_device(args.gpu)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    if config.model_type != "llama" or config.tie_word_embeddings:
        raise ValueError("Use an untied Llama checkpoint")
    config._attn_implementation = "eager"
    params = load_weights(args.index)
    if any(ref.get_metadata().dtype != "BF16" for ref in params.values()):
        raise ValueError("Use a BF16 prepared checkpoint")
    count = sum(math.prod(ref.get_metadata().shape) for ref in params.values())
    if args.expected_parameters is not None and count != args.expected_parameters:
        raise ValueError(f"Expected {args.expected_parameters} parameters, found {count}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    prompts = {TRAIN_PROMPT: SAMPLES["site-1"], **HELD_OUT_PROMPTS}
    sequences = [
        tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).input_ids[0]
        for prompt in prompts.values()
    ]
    lengths = torch.tensor([seq.numel() for seq in sequences], device=args.device)
    if torch.any(lengths < 2):
        raise ValueError("Each scored prompt must have at least two tokens")
    tokens = pad_sequence(sequences, batch_first=True).to(args.device)
    training_tokens = tokens[:1, : sequences[0].numel()]

    print(json.dumps({"phase": "score_base", "learning_rate": args.learning_rate}), flush=True)
    starting = time.monotonic()
    before = score(config, params, tokens, lengths, args.device)
    before_seconds = time.monotonic() - starting
    trajectory = []
    current = params
    with tempfile.TemporaryDirectory(prefix="weights-", dir=args.workspace) as temp:
        previous = before
        for number in range(1, args.steps + 1):
            output = Path(temp) / f"step-{number}"
            output.mkdir()
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            print(json.dumps({"phase": "train", "step": number, "learning_rate": args.learning_rate}), flush=True)
            starting = time.monotonic()
            trainer = DenseStep(
                config,
                current,
                _TempDirRef(str(output)),
                args.device,
                learning_rate=args.learning_rate,
                max_grad_norm=args.max_grad_norm,
            )
            step_loss, updated = trainer.run(training_tokens)
            step_seconds = time.monotonic() - starting
            train_memory = torch.cuda.max_memory_reserved() if args.device == "cuda" else None
            if abs(step_loss - previous[0]) > 0.02:
                raise ValueError(f"Training and scoring loss disagree before the update: {step_loss} vs {previous[0]}")
            head_key = tile_key(HEAD, 0)
            changed_head_sample = (
                (current[head_key].materialize() != updated[head_key].materialize()).count_nonzero().item()
            )
            print(json.dumps({"phase": "score_updated", "step": number}), flush=True)
            starting = time.monotonic()
            after = score(config, updated, tokens, lengths, args.device)
            after_seconds = time.monotonic() - starting
            if not all(map(math.isfinite, [step_loss, *previous, *after])):
                raise ValueError("Non-finite loss in trial")
            record = {
                "step": number,
                "loss_before": dict(zip(prompts, previous)),
                "training_step_loss_before": step_loss,
                "gradient_norm": trainer.gradient_norm,
                "gradient_clip_scale": trainer.gradient_clip_scale,
                "loss_after": dict(zip(prompts, after)),
                "changed_values_first_output_tile": changed_head_sample,
                "train_cuda_peak_reserved_bytes": train_memory,
                "elapsed_seconds": {"train": step_seconds, "score_updated": after_seconds},
            }
            trajectory.append(record)
            print(json.dumps({"event": "dense_trial_step", **record}), flush=True)
            current = updated
            previous = after
        del updated, trainer, current
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "model_parameters": count,
        "weight_pieces": len(params),
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu",
        "learning_rate": args.learning_rate,
        "max_grad_norm": args.max_grad_norm,
        "steps": args.steps,
        "trajectory": trajectory,
        "prompt_token_counts": dict(zip(prompts, lengths.tolist())),
        "loss_before": dict(zip(prompts, before)),
        "training_step_loss_before": trajectory[0]["training_step_loss_before"],
        "loss_after": dict(zip(prompts, after)),
        "changed_values_first_output_tile": trajectory[-1]["changed_values_first_output_tile"],
        "train_cuda_peak_reserved_bytes": (
            max(row["train_cuda_peak_reserved_bytes"] for row in trajectory) if args.device == "cuda" else None
        ),
        "process_peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
        "elapsed_seconds": {
            "score_base": before_seconds,
            **{key: sum(row["elapsed_seconds"][key] for row in trajectory) for key in ("train", "score_updated")},
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float)
    parser.add_argument("--expected-parameters", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.steps < 1:
        parser.error("--steps must be positive")
    if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("--max-grad-norm must be finite and positive")
    result = trial(args)
    pending = args.result.with_suffix(".tmp")
    pending.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    pending.replace(args.result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
