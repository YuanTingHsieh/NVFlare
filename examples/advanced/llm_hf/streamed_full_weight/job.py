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

"""Run one out-of-core dense SGD step per site and round on an untied Llama."""

import argparse
import json
import math
import os
import resource
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding

from nvflare.app_opt.pt.lazy_tensor_dict import (
    _LazyRef,
    _TempDirRef,
    read_safetensors_metadata,
    safetensors_refs,
    write_safetensors,
)

EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
NORM = "model.norm.weight"
ROW_CHUNK = 1024
MAX_TILE_BYTES = 32 * 1024**2
LEARNING_RATE = 0.00003
MAX_GRAD_NORM = 10.0
JOB_NAME = "llama-streamed-full-weight-smoke"
SAMPLES = {
    "site-1": "Instruction: Name a fruit. Response: An apple is a fruit.",
    "site-2": "Instruction: Name a vegetable. Response: A carrot is a vegetable.",
}


def tile_key(key, start):
    return f"{key}.{start:06d}"


def checkpoint_layout(model_dir):
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        sources = json.loads(index.read_text())["weight_map"]
    else:
        sources = dict.fromkeys(read_safetensors_metadata(str(model_dir / "model.safetensors")), "model.safetensors")
    if any(Path(name).name != name for name in sources.values()):
        raise ValueError("Expected safetensors shard filenames beside the index")
    shards = {shard: read_safetensors_metadata(str(model_dir / shard)) for shard in dict.fromkeys(sources.values())}
    return sources, {key: shards[shard][key] for key, shard in sources.items()}


def prepare_checkpoint(model_dir, destination, vocab_size):
    """Split large tensors for transfer and hard-link shards with remaining tensors."""
    sources, metadata = checkpoint_layout(model_dir)
    destination.mkdir(mode=0o700)
    weight_map = {}
    kept_shards = set()
    for key, shard in sources.items():
        item = metadata[key]
        if key in (EMBED, HEAD):
            if item.shape[0] != vocab_size:
                raise ValueError(f"Unexpected vocabulary size for {key}")
            row_count = ROW_CHUNK
        elif item.nbytes > MAX_TILE_BYTES:
            row_count = max(1, MAX_TILE_BYTES // (item.nbytes // item.shape[0]))
        else:
            weight_map[key] = shard
            kept_shards.add(shard)
            continue
        with safe_open(model_dir / shard, framework="pt") as weights:
            rows = weights.get_slice(key)
            for start in range(0, item.shape[0], row_count):
                name = tile_key(key, start)
                filename = f"{name}.safetensors"
                save_file({name: rows[start : start + row_count]}, destination / filename)
                weight_map[name] = filename
    for shard in kept_shards:
        os.link(model_dir / shard, destination / shard)
    index = destination / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weight_map}))
    return index


def restored_weights(base_metadata, checkpoint):
    """Yield one restored parameter at a time in the base checkpoint's order."""
    metadata = read_safetensors_metadata(str(checkpoint))
    tiles = {}
    for key in metadata.keys() - base_metadata.keys():
        name, _, offset = key.rpartition(".")
        if name not in base_metadata or not offset.isdecimal() or key != tile_key(name, int(offset)):
            raise ValueError(f"Unexpected checkpoint key {key}")
        tiles.setdefault(name, []).append((int(offset), key))

    with safe_open(checkpoint, framework="pt", backend="pread") as weights:
        for name, original in base_metadata.items():
            if name in metadata:
                if original != metadata[name] or name in tiles:
                    raise ValueError(f"Invalid full tensor {name}")
                yield name, weights.get_tensor(name)
                continue

            end = 0
            for start, key in sorted(tiles.get(name, ())):
                tile = metadata[key]
                if (
                    start != end
                    or not tile.shape
                    or not tile.shape[0]
                    or tile.shape[1:] != original.shape[1:]
                    or tile.dtype != original.dtype
                    or start + tile.shape[0] > original.shape[0]
                ):
                    raise ValueError(f"Invalid row tile {key}")
                piece = weights.get_tensor(key)
                if start == 0:
                    tensor = piece.new_empty(original.shape)
                end = start + tile.shape[0]
                tensor[start:end].copy_(piece)
                del piece
            if end == 0 or end != original.shape[0]:
                raise ValueError(f"Incomplete checkpoint tensor {name}")
            yield name, tensor
            del tensor


def restore_checkpoint(model_dir, checkpoint, destination, config):
    """Write a Transformers checkpoint with the original tensor names and layout."""
    if destination.exists():
        raise FileExistsError(destination)
    _, metadata = checkpoint_layout(model_dir)
    with tempfile.TemporaryDirectory(prefix=".llama-checkpoint-", dir=destination.parent) as staging:
        output = Path(staging) / "model"
        output.mkdir()
        write_safetensors(str(output / "model.safetensors"), metadata, restored_weights(metadata, checkpoint))
        config.save_pretrained(output)
        AutoTokenizer.from_pretrained(model_dir, local_files_only=True).save_pretrained(output)
        generation_config = model_dir / "generation_config.json"
        if generation_config.is_file():
            (output / generation_config.name).write_bytes(generation_config.read_bytes())
        output.rename(destination)


class DenseStep:
    def __init__(self, config, params, output, device, learning_rate=LEARNING_RATE, max_grad_norm=None):
        if config.tie_word_embeddings:
            raise ValueError("The dense step requires separate input embeddings and output weights")
        self.config = config
        self.params = params
        self.output = output
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm
        self.gradients = {}
        self.gradient_squared_norm = 0.0
        self.gradient_norm = None
        self.gradient_clip_scale = 1.0
        self.changed_weight_values = 0
        self.gradient_bytes_written = 0
        self.gradient_bytes_read = 0
        self.staged_weight_bytes_read = 0
        self.weight_bytes_written = 0
        self.live_gradient_file_bytes = 0
        self.output_file_bytes = 0
        self.peak_output_file_bytes = 0
        self.timings = {}
        self.updated = {}
        self.tiles = {}
        for key in sorted(params):
            name, _, offset = key.rpartition(".")
            if offset.isdecimal():
                self.tiles.setdefault(name, []).append(key)
        self.rotary = LlamaRotaryEmbedding(config).to(device)

    def weight(self, key):
        value = self.params[key]
        if isinstance(value, _LazyRef):
            value = value.materialize()
        return value.to(self.device)

    def write(self, key, weight, original=None):
        if key in self.updated:
            raise ValueError(f"Unexpected second update for {key}")
        if original is not None:
            self.changed_weight_values += torch.count_nonzero(weight != original).item()
        path = Path(self.output.path) / f"{key}.safetensors"
        save_file({key: weight.detach().cpu().contiguous()}, path)
        self.weight_bytes_written += weight.numel() * weight.element_size()
        self.output_file_bytes += path.stat().st_size
        self.peak_output_file_bytes = max(
            self.peak_output_file_bytes, self.output_file_bytes + self.live_gradient_file_bytes
        )
        self.updated.update(safetensors_refs(str(path), self.output))

    def apply_gradient(self, keys, parameter):
        # The checkpoint still uses the original weights for input gradients.
        with torch.no_grad():
            if self.max_grad_norm is not None:
                self.stage_gradient(keys, parameter.grad)
            elif len(keys) == 1:
                self.write(keys[0], parameter.add(parameter.grad, alpha=-self.learning_rate))
            else:
                starts = [int(key.rsplit(".", 1)[1]) for key in keys]
                for key, start, end in zip(keys, starts, starts[1:] + [parameter.shape[0]]):
                    self.write(key, parameter[start:end].add(parameter.grad[start:end], alpha=-self.learning_rate))
            parameter.grad = None

    @torch.no_grad()
    def stage_gradient(self, keys, gradient):
        # Keep raw gradients on disk until the whole-model norm is known.
        # A per-block norm would implement a different clipping algorithm.
        self.gradient_squared_norm += gradient.float().norm().item() ** 2
        starts = [int(key.rsplit(".", 1)[1]) for key in keys] if len(keys) > 1 else [0]
        for key, start, end in zip(keys, starts, starts[1:] + [gradient.shape[0]]):
            if key in self.gradients:
                raise ValueError(f"Unexpected second gradient for {key}")
            value = gradient if len(keys) == 1 else gradient[start:end]
            path = Path(self.output.path) / f"gradient-{key}.safetensors"
            save_file({key: value.detach().cpu().contiguous()}, path)
            self.gradient_bytes_written += value.numel() * value.element_size()
            self.live_gradient_file_bytes += path.stat().st_size
            self.peak_output_file_bytes = max(
                self.peak_output_file_bytes, self.output_file_bytes + self.live_gradient_file_bytes
            )
            self.gradients.update(safetensors_refs(str(path), self.output))

    @torch.no_grad()
    def apply_staged_gradients(self):
        self.gradient_norm = math.sqrt(self.gradient_squared_norm)
        if not math.isfinite(self.gradient_norm):
            raise RuntimeError("The global gradient norm was non-finite")
        self.gradient_clip_scale = min(1.0, self.max_grad_norm / (self.gradient_norm + 1e-6))
        for key, reference in self.gradients.items():
            gradient = reference.materialize().to(self.device)
            self.gradient_bytes_read += reference.nbytes
            if self.gradient_clip_scale < 1:
                gradient.mul_(self.gradient_clip_scale)
            original = self.weight(key)
            self.staged_weight_bytes_read += original.numel() * original.element_size()
            self.write(key, original.add(gradient, alpha=-self.learning_rate), original=original)
            self.live_gradient_file_bytes -= Path(reference.file_path).stat().st_size
            os.unlink(reference.file_path)
        self.gradients.clear()

    def module_weights(self, module, prefix):
        weights = {}
        for key in module.state_dict():
            name = prefix + key
            tiles = self.tiles.get(name)
            weights[key] = torch.cat([self.weight(tile) for tile in tiles]) if tiles else self.weight(name)
        module.load_state_dict(weights, assign=True)
        if torch.is_grad_enabled():
            for key, parameter in module.named_parameters():
                name = prefix + key
                parameter.register_post_accumulate_grad_hook(
                    partial(self.apply_gradient, self.tiles.get(name, (name,)))
                )
        return module

    def block(self, number, mask, rope, hidden):
        if self.device.type == "cuda":
            if number % 10 == 0:
                usage = resource.getrusage(resource.RUSAGE_SELF)
                print(
                    json.dumps(
                        {
                            "event": "dense_block",
                            "phase": "backward" if torch.is_grad_enabled() else "forward",
                            "block": number,
                            "peak_rss_bytes": usage.ru_maxrss * 1024,
                            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                        }
                    ),
                    flush=True,
                )
            torch.cuda.empty_cache()
        with torch.device("meta"):
            layer = LlamaDecoderLayer(self.config, layer_idx=number).eval()
        layer = self.module_weights(layer, f"model.layers.{number}.")
        return layer(hidden, attention_mask=mask, position_embeddings=rope)

    def norm(self, hidden):
        with torch.device("meta"):
            norm = LlamaRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        norm = self.module_weights(norm, "model.norm.")
        return norm(hidden)

    def head(self, start, hidden):
        key = tile_key(HEAD, start)
        weight = self.weight(key).detach()
        if torch.is_grad_enabled():
            weight.requires_grad_()
            weight.register_post_accumulate_grad_hook(partial(self.apply_gradient, (key,)))
        return F.linear(hidden, weight).float()

    def embedding(self, tokens, starts):
        hidden = None
        for start in starts:
            mask = (tokens >= start) & (tokens < start + ROW_CHUNK)
            weight = self.weight(tile_key(EMBED, start))
            if hidden is None:
                hidden = weight.new_empty((*tokens.shape, self.config.hidden_size))
            hidden[mask] = F.embedding(tokens[mask] - start, weight)
        return hidden.requires_grad_()

    def update_embeddings(self, tokens, starts, hidden_grad):
        for start in range(0, self.config.vocab_size, ROW_CHUNK):
            key = tile_key(EMBED, start)
            source = self.params[key]
            if start not in starts and isinstance(source, _LazyRef):
                self.updated[key] = source
                continue
            weight = self.weight(key)
            mask = (tokens >= start) & (tokens < start + ROW_CHUNK)
            grad = torch.zeros_like(weight)
            grad.index_add_(0, tokens[mask] - start, hidden_grad[mask])
            if self.max_grad_norm is None:
                self.write(key, weight.add(grad, alpha=-self.learning_rate))
            else:
                self.stage_gradient((key,), grad)

    def run(self, tokens):
        started = time.perf_counter()
        starts = set(((tokens // ROW_CHUNK) * ROW_CHUNK).unique().tolist())
        embedding = self.embedding(tokens, starts)
        length = tokens.shape[1]
        positions = torch.arange(length, device=self.device)[None, :]
        rope = self.rotary(embedding.detach(), positions)
        mask = embedding.new_full((length, length), torch.finfo(embedding.dtype).min).triu_(1)[None, None]
        hidden = embedding
        for number in range(self.config.num_hidden_layers):
            hidden = checkpoint(partial(self.block, number, mask, rope), hidden, use_reentrant=True)
        hidden = checkpoint(self.norm, hidden[:, :-1], use_reentrant=True)
        logits = [
            checkpoint(partial(self.head, start), hidden, use_reentrant=True)
            for start in range(0, self.config.vocab_size, ROW_CHUNK)
        ]
        logits = torch.cat(logits, dim=-1)
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].flatten())
        if not math.isfinite(loss.item()):
            raise RuntimeError("The dense training loss was non-finite")
        self.timings["forward_seconds"] = time.perf_counter() - started
        backward_started = time.perf_counter()
        loss.backward()
        self.update_embeddings(tokens, starts, embedding.grad)
        self.timings["backward_and_gradient_staging_seconds"] = time.perf_counter() - backward_started
        if self.max_grad_norm is not None:
            apply_started = time.perf_counter()
            self.apply_staged_gradients()
            self.timings["clipped_update_seconds"] = time.perf_counter() - apply_started
        self.timings["total_step_seconds"] = time.perf_counter() - started
        if self.updated.keys() != self.params.keys():
            raise ValueError(f"Unexpected set of updated keys: {self.updated.keys() ^ self.params.keys()}")
        return loss.item(), self.updated


def train_client(model_dir, device, scratch, learning_rate, max_grad_norm=None, *, require_lazy_input=False):
    import nvflare.client as flare
    from nvflare.apis.fl_constant import FLMetaKey

    flare.init()
    incoming = flare.receive()
    if incoming is None:
        return
    site = flare.system_info()["site_name"]
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokens = tokenizer(SAMPLES[site], return_tensors="pt", truncation=True, max_length=64).input_ids.to(device)
    current_round = incoming.current_round
    lazy_input_count = sum(isinstance(value, _LazyRef) for value in incoming.params.values())
    if require_lazy_input and lazy_input_count != len(incoming.params):
        raise RuntimeError("The dense pilot expected all task tensors to remain on disk")
    # Streaming can continue after send returns. The references own the output directory.
    output = _TempDirRef(tempfile.mkdtemp(prefix="dense-step-", dir=scratch))
    trainer = DenseStep(
        config, incoming.params, output, device, learning_rate=learning_rate, max_grad_norm=max_grad_norm
    )
    loss, weights = trainer.run(tokens)
    count = sum(math.prod(ref.get_metadata().shape) for ref in weights.values())
    flare.send(
        flare.FLModel(
            params_type=flare.ParamsType.FULL,
            params=weights,
            metrics={"train_loss": loss},
            meta={FLMetaKey.NUM_STEPS_CURRENT_ROUND: 1},
        )
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    measurement = {
        "event": "dense_sgd_step",
        "site": site,
        "round": current_round,
        "loss": loss,
        "learning_rate": learning_rate,
        "max_grad_norm": max_grad_norm,
        "gradient_norm": trainer.gradient_norm,
        "gradient_clip_scale": trainer.gradient_clip_scale,
        "changed_weight_values": trainer.changed_weight_values if max_grad_norm is not None else None,
        "timings": trainer.timings,
        "logical_io_bytes": {
            "gradient_write": trainer.gradient_bytes_written,
            "gradient_read": trainer.gradient_bytes_read,
            "weights_read_during_clipped_update": trainer.staged_weight_bytes_read,
            "weight_write": trainer.weight_bytes_written,
        },
        "peak_step_output_file_bytes": trainer.peak_output_file_bytes,
        "weight_parameters": count,
        "lazy_input_tensors": lazy_input_count,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "peak_rss_bytes": rss if sys.platform == "darwin" else rss * 1024,
    }
    if device == "cuda":
        measurement["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
    print(json.dumps(measurement), flush=True)


def configure_job(args):
    from nvflare.apis.job_def import JobMetaKey
    from nvflare.app_opt.pt.recipes.fedavg import FedAvgRecipe
    from nvflare.recipe import SimEnv, set_recipe_meta

    recipe = FedAvgRecipe(
        name=JOB_NAME,
        min_clients=len(SAMPLES),
        num_rounds=args.rounds,
        train_script=str(Path(__file__).resolve()),
        train_args=[
            "train",
            str(args.model_dir),
            "--device",
            args.device,
            "--learning-rate",
            str(args.learning_rate),
            "--workspace",
            str(args.workspace.parent),
            *(["--require-lazy-input"] if args.action == "export" else []),
            *(
                ["--max-grad-norm", str(args.max_grad_norm)]
                if args.max_grad_norm is not None
                else ["--no-gradient-clipping"]
            ),
        ],
        initial_ckpt=str(args.index),
        enable_disk_aggregation=True,
        execution_lifetime="task" if args.action == "export" else "job",
        key_metric="",
    )
    recipe.add_client_config({"submit_task_result_timeout": 7200 if args.max_grad_norm is not None else 2700})
    if args.action == "export":
        recipe.add_client_config({"enable_task_input_disk_offload": True, "enable_task_result_disk_offload": True})
        set_recipe_meta(
            recipe,
            JobMetaKey.JOB_LAUNCHER_SPEC,
            {
                site: {
                    "slurm": {
                        "nodes": 1,
                        "gpus_per_node": args.gpus_per_node,
                        "mem_per_node": 8192,
                        "time": args.time,
                    }
                }
                for site in SAMPLES
            },
        )
        recipe.export(str(args.workspace))
    else:
        run = recipe.execute(SimEnv(clients=list(SAMPLES), num_threads=1, workspace_root=str(args.workspace)))
        if not run.get_result(clean_up=False):
            raise RuntimeError(f"Dense FedAvg simulation failed: {run.get_status()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "train", "simulate", "export", "restore"])
    parser.add_argument("model_dir", type=lambda value: Path(value).resolve())
    parser.add_argument("--workspace", required=True, type=lambda value: Path(value).resolve())
    parser.add_argument("--index", type=lambda value: Path(value).resolve())
    parser.add_argument(
        "--checkpoint", type=lambda value: Path(value).resolve(), help="Aggregated safetensors to restore"
    )
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE, help="SGD learning rate for client steps")
    parser.add_argument(
        "--max-grad-norm", type=float, default=MAX_GRAD_NORM, help="Global L2 gradient clipping, staged through disk"
    )
    parser.add_argument("--no-gradient-clipping", dest="max_grad_norm", action="store_const", const=None)
    parser.add_argument("--require-lazy-input", action="store_true", help="Require disk-backed task parameters")
    parser.add_argument("--gpus-per-node", type=int, default=1)
    parser.add_argument("--time", default="01:30:00", help="Slurm time limit for each worker allocation")
    args = parser.parse_args()
    if args.rounds < 1 or args.gpus_per_node < 1:
        parser.error("--rounds and --gpus-per-node must be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if args.max_grad_norm is not None and (not math.isfinite(args.max_grad_norm) or args.max_grad_norm <= 0):
        parser.error("--max-grad-norm must be finite and positive")
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if config.model_type != "llama" or config.tie_word_embeddings:
        parser.error("Provide an untied Llama checkpoint")
    if args.action == "prepare":
        print(prepare_checkpoint(args.model_dir, args.workspace, config.vocab_size))
    elif args.action == "restore":
        if not args.checkpoint or not args.checkpoint.is_file():
            parser.error("--checkpoint must reference FL_global_model.safetensors")
        restore_checkpoint(args.model_dir, args.checkpoint, args.workspace, config)
        print(args.workspace)
    elif args.action == "train":
        train_client(
            args.model_dir,
            args.device,
            args.workspace,
            args.learning_rate,
            args.max_grad_norm,
            require_lazy_input=args.require_lazy_input,
        )
    else:
        if not args.index or not args.index.is_file():
            parser.error("--index must reference the prepared safetensors index")
        configure_job(args)


if __name__ == "__main__":
    main()
