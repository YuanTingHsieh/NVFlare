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

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from tests.process_test_utils import run_owned_process

REPO = Path(__file__).resolve().parents[3]
JOB = REPO / "examples/advanced/llm_hf/streamed_full_weight/job.py"


def _load_job():
    spec = importlib.util.spec_from_file_location("llama_streamed_full_weight_job", JOB)
    job = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(job)
    return job


def _fixture_model(directory, torch, transformers, dtype):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    vocab = "[UNK] <s> </s> Instruction Name a fruit Response An apple is vegetable A carrot : .".split()
    tokenizer = Tokenizer(WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    config = transformers.LlamaConfig(
        vocab_size=1050,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        transformers.LlamaForCausalLM(config).to(dtype=dtype).save_pretrained(directory)
    transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, unk_token="[UNK]", bos_token="<s>", eos_token="</s>"
    ).save_pretrained(directory)


def _run_example(script, *args):
    env = {**os.environ, "OMP_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    env.pop("NVFLARE_DENSE_DISK_TASK_TENSORS", None)
    return run_owned_process([sys.executable, str(script), *map(str, args)], cwd=REPO, env=env)


def _run_job(*args):
    result = _run_example(JOB, *args)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.usefixtures("single_threaded_torch")
def test_bf16_reference_cli(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.0")
    base = tmp_path / "base"
    _fixture_model(base, torch, transformers, torch.bfloat16)
    script = JOB.with_name("validate_bf16_reference.py")

    process = _run_example(script, base, "--workspace", tmp_path, "--device", "cpu")
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(process.stdout)
    assert result["passed"]
    assert result["parameters_compared"] == 87_840
    assert set(result["checks"]) == {
        "loss_before_absolute_error",
        "loss_after_absolute_error",
        "relative_l2_error_of_sgd_update",
    }
    assert all(check["passed"] for check in result["checks"].values())
    assert result["loss_after"]["streamed"] < result["loss_before"]["streamed"]
    assert result["loss_after"]["transformers"] < result["loss_before"]["transformers"]


@pytest.mark.usefixtures("single_threaded_torch")
def test_three_step_reference_keeps_transformers_trajectory(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.0")
    base = tmp_path / "base"
    _fixture_model(base, torch, transformers, torch.bfloat16)
    result_path = tmp_path / "result.json"
    script = JOB.with_name("validate_bf16_reference.py")
    process = _run_example(
        script, base, "--workspace", tmp_path, "--device", "cpu", "--steps", 3, "--result", result_path
    )
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(result_path.read_text())
    assert result["passed"] and result["steps"] == 3
    assert [row["step"] for row in result["trajectory"]] == [1, 2, 3]
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokens = tokenizer(_load_job().SAMPLES["site-1"], return_tensors="pt").input_ids
    optimizer = torch.optim.SGD(model.parameters(), lr=0.001, foreach=False)
    for row in result["trajectory"]:
        loss = model(input_ids=tokens, labels=tokens, use_cache=False).loss
        assert row["loss_before"]["transformers"] == pytest.approx(loss.item(), abs=1e-7)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            after = model(input_ids=tokens, labels=tokens, use_cache=False).loss.item()
        assert row["loss_after"]["transformers"] == pytest.approx(after, abs=1e-7)
        assert row["parameters_compared"] == 87_840
    assert not list(tmp_path.glob("llama-bf16-reference-*"))

    # A distinct candidate must never replace reference parameters during comparison.
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(JOB.parent))
    spec = importlib.util.spec_from_file_location("llama_reference", script)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    probe = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
    probe.weight.data.fill_(1)
    original = {"weight": SimpleNamespace(materialize=lambda: torch.zeros(2, 2, dtype=torch.bfloat16))}
    updated = {"weight": SimpleNamespace(materialize=lambda: torch.full((2, 2), 2, dtype=torch.bfloat16))}
    reference.compare_updates(probe, SimpleNamespace(tiles={}), original, updated)
    assert torch.equal(probe.weight, torch.ones_like(probe.weight))


@pytest.mark.usefixtures("single_threaded_torch")
@pytest.mark.parametrize("steps", [1, 3])
def test_learning_rate_cli_scores_padded_prompts_like_transformers(tmp_path, steps):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.0")
    base = tmp_path / "base"
    prepared = tmp_path / "prepared"
    _fixture_model(base, torch, transformers, torch.bfloat16)
    _run_job("prepare", base, "--workspace", prepared)
    result_file = tmp_path / "scores.json"
    process = _run_example(
        JOB.with_name("validate_learning_rate.py"),
        "--model",
        base,
        "--index",
        prepared / "model.safetensors.index.json",
        "--workspace",
        tmp_path,
        "--device",
        "cpu",
        "--learning-rate",
        "0.001",
        "--steps",
        steps,
        "--expected-parameters",
        "87840",
        "--result",
        result_file,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    result = json.loads(result_file.read_text())
    assert result["model_parameters"] == 87_840
    assert result["steps"] == steps
    assert [row["step"] for row in result["trajectory"]] == list(range(1, steps + 1))
    for row in result["trajectory"]:
        assert row["loss_after"]["site_1_training"] < row["loss_before"]["site_1_training"]
    prompts = {
        "site_1_training": _load_job().SAMPLES["site-1"],
        "held_out_fruit": "Instruction: Name a fruit. Response: A banana is a fruit.",
        "held_out_vegetable": "Instruction: Name a vegetable. Response: Broccoli is a vegetable.",
    }
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    assert len(set(result["prompt_token_counts"].values())) > 1
    with torch.no_grad():
        for name, prompt in prompts.items():
            tokens = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).input_ids
            expected = model(input_ids=tokens, labels=tokens, use_cache=False).loss.item()
            assert result["prompt_token_counts"][name] == tokens.numel()
            assert result["loss_before"][name] == pytest.approx(expected, abs=0.001)
    assert result["loss_after"]["site_1_training"] < result["loss_before"]["site_1_training"]
    assert result["changed_values_first_output_tile"] > 0
    assert not list(tmp_path.glob("weights-*"))


@pytest.mark.usefixtures("single_threaded_torch")
@pytest.mark.parametrize("split_block_weights", [False, True])
@pytest.mark.parametrize("max_grad_norm", [None, 0.1])
def test_out_of_core_sgd_matches_transformers_autograd(tmp_path, monkeypatch, split_block_weights, max_grad_norm):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.0")
    from safetensors.torch import save_file

    job = _load_job()
    base = tmp_path / "base"
    prepared = tmp_path / "prepared"
    # Use FP32 to compare the SGD update without rounding it to BF16 first.
    _fixture_model(base, torch, transformers, torch.float32)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        base, local_files_only=True, attn_implementation="eager"
    ).eval()
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    tokens = tokenizer(job.SAMPLES["site-1"], return_tensors="pt").input_ids
    reference_loss = model(input_ids=tokens, labels=tokens).loss
    reference_loss.backward()
    gradient_norm = sum(parameter.grad.float().norm().item() ** 2 for parameter in model.parameters()) ** 0.5
    if max_grad_norm is not None:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.grad.mul_(min(1.0, max_grad_norm / (gradient_norm + 1e-6)))

    if split_block_weights:
        monkeypatch.setattr(job, "MAX_TILE_BYTES", 512)
    index = job.prepare_checkpoint(base, prepared, model.config.vocab_size)
    weight_map = json.loads(index.read_text())["weight_map"]
    for layer in range(model.config.num_hidden_layers):
        key = f"model.layers.{layer}.mlp.down_proj.weight"
        assert (job.tile_key(key, 4) in weight_map) == split_block_weights
        assert (key in weight_map) != split_block_weights
    weights = {key: job.safetensors_refs(str(prepared / name))[key] for key, name in weight_map.items()}

    output = tmp_path / "step"
    output.mkdir()
    owner = job._TempDirRef(str(output))
    learning_rate = 0.01
    step = job.DenseStep(model.config, weights, owner, "cpu", learning_rate=learning_rate, max_grad_norm=max_grad_norm)
    loss, updated = step.run(tokens)
    assert loss == pytest.approx(reference_loss.item(), abs=1e-6)
    if max_grad_norm is not None:
        assert step.gradient_norm == pytest.approx(gradient_norm, rel=1e-5)
        assert step.gradient_clip_scale < 1
        assert not list(output.glob("gradient-*.safetensors"))

    checkpoint = tmp_path / "updated.safetensors"
    save_file({key: ref.materialize() for key, ref in updated.items()}, checkpoint)
    _, metadata = job.checkpoint_layout(base)
    restored = dict(job.restored_weights(metadata, checkpoint))
    parameters = dict(model.named_parameters())
    assert restored.keys() == parameters.keys()
    changed_values = 0
    for name, parameter in parameters.items():
        assert parameter.grad is not None, name
        expected = parameter.detach().add(parameter.grad, alpha=-learning_rate)
        torch.testing.assert_close(restored[name], expected, atol=2e-7, rtol=1e-5, msg=name)
        changed_values += torch.count_nonzero(restored[name] != parameter.detach()).item()
    if max_grad_norm is not None:
        assert step.changed_weight_values == changed_values > 0
        assert step.gradient_bytes_written == step.gradient_bytes_read == step.staged_weight_bytes_read
        assert step.live_gradient_file_bytes == 0
        assert step.output_file_bytes == sum(path.stat().st_size for path in output.glob("*.safetensors"))
        assert step.peak_output_file_bytes >= step.output_file_bytes
        assert step.timings["total_step_seconds"] >= step.timings["clipped_update_seconds"] > 0

    with torch.no_grad():
        model.load_state_dict(restored)
        assert model(input_ids=tokens, labels=tokens).loss.item() < reference_loss.item()


@pytest.mark.usefixtures("single_threaded_torch")
@pytest.mark.parametrize("max_grad_norm", [None, 1.0])
def test_three_round_streamed_checkpoint_matches_client_mean(tmp_path, max_grad_norm):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers", minversion="5.0")
    from safetensors.torch import load_file

    job = _load_job()
    base = tmp_path / "base"
    prepared = tmp_path / "prepared"
    sim = tmp_path / "sim"
    restored = tmp_path / "restored"
    _fixture_model(base, torch, transformers, torch.bfloat16)
    _run_job("prepare", base, "--workspace", prepared)
    index = prepared / "model.safetensors.index.json"
    learning_rate = 0.005
    output = _run_job(
        "simulate",
        base,
        "--index",
        index,
        "--workspace",
        sim,
        "--rounds",
        3,
        "--learning-rate",
        learning_rate,
        *(["--max-grad-norm", max_grad_norm] if max_grad_norm is not None else ["--no-gradient-clipping"]),
    )
    assert output.count("Aggregated 2/2 results") == 3, output
    (checkpoint,) = sim.rglob("FL_global_model.safetensors")

    weight_map = json.loads(index.read_text())["weight_map"]
    assert job.tile_key(job.HEAD, 1024) in weight_map
    expected = {key: load_file(prepared / filename)[key] for key, filename in weight_map.items()}
    config = transformers.AutoConfig.from_pretrained(base, local_files_only=True)
    config._attn_implementation = "eager"
    tokenizer = transformers.AutoTokenizer.from_pretrained(base, local_files_only=True)
    for round_number in range(3):
        updates = []
        for site, prompt in job.SAMPLES.items():
            step_output = tmp_path / f"{site}-{round_number}"
            step_output.mkdir()
            owner = job._TempDirRef(str(step_output))
            tokens = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).input_ids
            _, refs = job.DenseStep(
                config, expected, owner, "cpu", learning_rate=learning_rate, max_grad_norm=max_grad_norm
            ).run(tokens)
            updates.append({key: ref.materialize() for key, ref in refs.items()})
        expected = {key: (updates[0][key] + updates[1][key]) / 2 for key in expected}

    tiled = load_file(checkpoint)
    assert tiled.keys() == expected.keys()
    for key, mean in expected.items():
        torch.testing.assert_close(tiled[key], mean, atol=0, rtol=0, msg=key)

    _run_job("restore", base, "--checkpoint", checkpoint, "--workspace", restored)
    original = load_file(base / "model.safetensors")
    weights = load_file(restored / "model.safetensors")
    assert weights.keys() == original.keys()
    for key, tensor in weights.items():
        parts = [tiled[tile] for tile in sorted(tiled) if tile.startswith(key + ".")]
        torch.testing.assert_close(tensor, torch.cat(parts) if parts else tiled[key], atol=0, rtol=0, msg=key)
    for block in range(config.num_hidden_layers):
        assert any(
            name.startswith(f"model.layers.{block}.") and not torch.equal(tensor, original[name])
            for name, tensor in weights.items()
        )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        restored, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).eval()
    restored_tokenizer = transformers.AutoTokenizer.from_pretrained(restored, local_files_only=True)
    prompts = [
        restored_tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).input_ids
        for prompt in job.SAMPLES.values()
    ]
    with torch.no_grad():
        logits = model(**restored_tokenizer("Name a fruit.", return_tensors="pt")).logits
        final_loss = sum(model(input_ids=tokens, labels=tokens).loss.item() for tokens in prompts) / len(prompts)
        model.load_state_dict(original)
        initial_loss = sum(model(input_ids=tokens, labels=tokens).loss.item() for tokens in prompts) / len(prompts)
    assert logits.shape[-1] == config.vocab_size
    assert torch.isfinite(logits).all()
    assert final_loss < initial_loss, f"Mean prompt loss rose or stayed flat: {initial_loss:.6f} -> {final_loss:.6f}"


@pytest.mark.skipif(sys.platform != "linux", reason="RSS outcome check reads Linux procfs")
def test_lazy_tensor_stream_rss_stays_below_model_size(tmp_path):
    pytest.importorskip("torch")
    result = _run_example(REPO / "tests/tensor_stream_memory_probe.py", tmp_path / "stream")
    assert result.returncode == 0, result.stdout + result.stderr
    measurement = json.loads(result.stdout)
    logical_bytes = measurement["logical_bytes"]
    assert logical_bytes == 2 * 1024**3
    for sample in measurement["samples"]:
        growth = sample["VmHWM"] - measurement["baseline"]["VmRSS"]
        assert growth < logical_bytes // 2, sample
    completed = [row for row in measurement["samples"] if row["phase"] == "both_receivers_complete"]
    assert completed[-1]["RssAnon"] - completed[0]["RssAnon"] < 256 * 1024**2, completed
