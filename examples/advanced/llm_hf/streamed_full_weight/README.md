# Streamed full-weight Llama FedAvg

This proof of concept runs one full-weight SGD step per client per round and streams the complete BF16 model through disk-backed FedAvg. Numerical results for the reference comparison, checkpoint evaluations, learning-rate sweep, and earlier federated campaigns are recorded in [validation-results.json](validation-results.json).

The rebased two-client, four-round campaign completed on upstream main `c52b0bb5b` with merged [PR #5952](https://github.com/NVIDIA/NVFlare/pull/5952). Tested source `5d73f4d68` adds the explicit worker-input opt-in and enables both offload modes. Independent training-prompt loss **fell from 3.7888 to 3.7637**. All four sampled FedAvg checks passed, and the final checkpoint loaded in Transformers.

**BF16 update limit.** The final global model differs from the base at 501,497 of 70,553,706,496 values (0.000711%). This experiment measures optimization on short synthetic prompts and is not a practical fine-tuning result. See [validation details](VALIDATION.md), [numerical evidence](validation-results.json), and [the report](pilot-report.pdf).

## Prepare and export the job

Install this branch and the PyTorch and Transformers dependencies. Stage an untied Llama safetensors checkpoint and tokenizer on shared storage. The 70B configuration targets the [Meta Llama 3 70B base checkpoint](https://huggingface.co/meta-llama/Meta-Llama-3-70B) at revision `c82494877ce7f6d7d317c56ec081328e382c72fe`.

```bash
# From the NVFlare repository root
python -m pip install -e . torch 'transformers>=5,<6'

example=examples/advanced/llm_hf/streamed_full_weight
model=/shared/models/Meta-Llama-3-70B
work=/shared/experiments/llama3-70b

mkdir -p "$work"
python "$example/job.py" prepare "$model" --workspace "$work/prepared"
python "$example/job.py" export "$model" \
  --index "$work/prepared/model.safetensors.index.json" \
  --workspace "$work/jobs" --device cuda --rounds 4 --learning-rate 0.00003 --max-grad-norm 10
```

The tested defaults are SGD learning rate `0.00003` and global L2 gradient clipping at norm `10`. Raw gradients are staged on disk until the full-model norm is known; a second pass applies one shared clip scale before SGD and removes each gradient file after writing its updated weight. This keeps the norm global across all layers. Use `--no-gradient-clipping` to reproduce the earlier unclipped runs. Pass `--learning-rate` and `--max-grad-norm` to select explicit settings.

The preparation step splits large tensors into pieces of up to 32 MiB. It hard-links shards that still contain unsplit tensors, so the original checkpoint and prepared directory must be on the same filesystem. The model, prepared index and experiment paths must be visible at the same absolute paths from the relevant processes.

The exported job is `$work/jobs/llama-streamed-full-weight-smoke`. Submit that folder with the admin client from a provisioned NVFlare deployment:

```text
submit_job /shared/experiments/llama3-70b/jobs/llama-streamed-full-weight-smoke
```

## Deploy on Slurm

Provision one server and clients named `site-1` and `site-2`. Run the server parent (SP) and server job (SJ) together in a 64 GiB CPU Slurm allocation with the process server job launcher. Run each client parent (CP) in its own 16 GiB CPU Slurm allocation with scheduler access. `ClientProcessJobLauncher` starts the client job (CJ) as a process in that same allocation. The CJ requests GPU task workers through its CP, which submits them to Slurm. Each worker runs in a separate allocation.

Each worker requests one GPU, 8 GiB of host RAM and 90 minutes in Slurm by default. The qualification run used `--gpus-per-node 4` and launcher `gpu_count: 4` to satisfy the site's minimum allocation; the generic configuration below uses one for both. The training script uses one visible GPU. The clipped four-round experiment uses 12-hour CPU service allocations to allow for scheduler waits, file I/O and result uploads.

On the server, create a private, disk-backed temporary directory and set these environment variables before starting the parent. The server job inherits them.

```bash
export TMPDIR=/shared/experiments/llama3-70b/server-tensor-spool
export MALLOC_ARENA_MAX=2
mkdir -p -m 700 "$TMPDIR"
```

Choose a disk-backed filesystem for `TMPDIR`. Two 70B BF16 updates occupy about 282 GB before aggregation. The global checkpoint and its archive each occupy about 141 GB. Allow additional space for the initial checkpoint, client artifacts and in-progress files.

The exported job enables `enable_task_input_disk_offload` for its task worker and
`enable_task_result_disk_offload` for client-job uploads. See the [worker input offload guide](../../../../docs/user_guide/data_scientist_guide/available_recipes.rst#disk-backed-task-worker-inputs). Export `MALLOC_ARENA_MAX=2`
before starting each client parent. Merge these settings into each client's
`local/resources.json`. Use the client workspace, the compute-reachable host
of its CPU allocation, and the Slurm account and GPU partition for that site.
See the [Slurm task deployment guide](../../../../docs/user_guide/admin_guide/deployment/slurm_task_launcher.rst#process-cj-on-a-login-node-or-submit-host).

```json
{
  "components": [
    {
      "id": "job_launcher",
      "path": "nvflare.app_common.job_launcher.client_process_launcher.ClientProcessJobLauncher"
    }
  ],
  "task_execution": {
    "artifact_cleanup": "receipt",
    "worker_timeout": 5400,
    "settlement_timeout": 180,
    "finalization_timeout": 180,
    "launcher": {
      "path": "nvflare.app_opt.job_launcher.slurm.task_launcher.SlurmTaskLauncher",
      "args": {
        "workspace_path": "/shared/flare/site-1",
        "worker_listener_host": "client-cpu-node.example.org",
        "python_path": "/shared/venv/bin/python",
        "shared_filesystem": true,
        "cgroup_enforced": true,
        "cpu_cores": 4,
        "memory_mb": 8192,
        "gpu_count": 1,
        "pending_timeout": 1800,
        "sbatch_directives": {
          "partition": "batch",
          "account": "my-slurm-account"
        },
        "environment": {
          "MALLOC_ARENA_MAX": "2"
        }
      }
    }
  }
}
```

The client site settings above allow 90 minutes for the GPU worker. The clipped job configures a two-hour result submission timeout.

## Verify and restore the output

Check that the workflow reports `Aggregated 2/2 results` and the job reaches `FINISHED:COMPLETED`. Extract `FL_global_model.safetensors` from the job's output archive. It stores the federated weights under NVFlare's tiled keys. Restore the original Llama tensor names and shapes before loading it with Transformers:

```bash
python "$example/job.py" restore "$model" \
  --checkpoint "$work/output/FL_global_model.safetensors" \
  --workspace "$work/restored-model"
```

The restored directory contains `model.safetensors`, the model config and the tokenizer. Restoration validates tile coverage, shapes and dtypes against the base checkpoint. It needs room on disk for a second copy of the weights and uses host memory for one full parameter plus one tile at a time.

Local validation uses a tiny BF16 Llama checkpoint for three rounds with two simulated clients. The integration test checks the final checkpoint against the mean of the two client updates, checks for changes in both transformer blocks, and loads the restored model in Transformers. It tests that mean loss on the two training prompts is lower after restoring the final checkpoint.

Run the CPU integration checks from the repository root. They generate their own checkpoints and tokenizer. The reference cases compare the local loss and every SGD-updated parameter with ordinary Transformers autograd in FP32, including a case that forces transformer block matrices to split into row tiles.

```bash
python -m pip install -e . pytest torch 'transformers>=5,<6'
python -m pytest -q -rs tests/integration_test/slow/llama_streamed_full_weight_test.py
```

The slow suite also includes a Linux RSS regression that sends a logical 2 GiB model to two receivers progressing at different speeds for four rounds. It checks that the sender's kernel-recorded peak RSS growth stays below 1 GiB and retained anonymous memory grows by less than 256 MiB between the first and last round. This checks the tensor serialization and disk-consumer path. Network transport and the full server process have separate memory behavior.

The slow Llama suite requires CPU PyTorch and Transformers 5. Run it separately from main's unit-only pre-merge checks. The fast task-process test is collected by the fast integration runner.

## Compare independent pretrained BF16 trajectories

Run the reference comparison on a local untied BF16 Llama checkpoint, such as the [Meta Llama 3 8B base model](https://huggingface.co/meta-llama/Meta-Llama-3-8B). Use a GPU that fits the full reference model and its gradients, about 32 GB before activations for Llama 3 8B. The workspace must already exist on the same filesystem as the checkpoint.

```bash
python "$example/validate_bf16_reference.py" /shared/models/Meta-Llama-3-8B \
  --workspace /shared/experiments/llama3-8b --device cuda --learning-rate 0.001 --steps 3 \
  --result /shared/experiments/llama3-8b/three-step-reference.json
```

Both implementations start from the same BF16 checkpoint and take independent, consecutive SGD steps on the same prompt. Each retains its own updated weights for the next step. Streamed scoring never overwrites the Transformers model. The JSON includes loss before and after every step and relative L2 error of the cumulative update from the base checkpoint across all parameters. The CLI defaults to one step for compatibility; pass `--steps 3` for the multi-step diagnostic.

Comparison gates are fixed before the run: starting-loss error at most 0.01, subsequent loss differences at most 0.10, and cumulative update error at most 10% at every step. The command writes `--result` even when a numerical gate fails and then exits with status 1. These gates measure agreement, separately from whether either trajectory improves. The tiny-model CI regression checks three steps against a separate Transformers replay and verifies that comparison leaves reference weights unchanged. Stable 8B trajectories alone cannot exclude optimizer sensitivity or a fault specific to 70B.


## Runtime changes

The job uses NVFlare's task workers, disk-backed tensor streaming and FedAvg.
[PR #5771](https://github.com/NVIDIA/NVFlare/pull/5771) provides Process
coordinator support for Slurm task workers. [PR #5952](https://github.com/NVIDIA/NVFlare/pull/5952)
provides disk-backed result uploads with separate file ownership. This branch
adds a task worker input opt-in for the block-wise trainer. Its references
borrow the verified input files while the worker is running.

The experiment uses the current main versions of the tensor header reader,
downloader and StreamFuture. Earlier runs and their pilot patches are recorded
in [VALIDATION.md](VALIDATION.md).

## Automated validation and remaining scope

The current runtime passed the slow Llama suite and offload option tests on Linux, including the 2 GiB RSS regression. See the [Linux CPU test follow-up](VALIDATION.md#linux-cpu-test-follow-up).

The earlier experimental branch ran a dedicated `streamed-llama-tests` job. [The pinned-source focused job](https://github.com/YuanTingHsieh/NVFlare/actions/runs/47230071294/job/144698933117) passed all **121 cases in 157.49 seconds**. The local affected suite passed 120 with one Linux-only RSS skip on macOS. [The full pre-merge workflow](https://github.com/YuanTingHsieh/NVFlare/actions/runs/47230071294) passed after retrying an apt-download timeout; earlier CI results are retained in the JSON evidence.

The pretrained 8B reference was rerun with the checked CLI: it reproduced a 4.7642428% relative update error and passed all gates. Tiny-model tests cover the padded scorer against Transformers, FP32 autograd with split block tiles, BF16 loss reduction, and three-round aggregation and restore. The earlier runtime also included malformed-header/offset tests. The Linux RSS regression checks the kernel high-water mark and retained anonymous memory.

Operational logs and manifests are retained separately in a private evidence archive. Public JSON excludes internal hostnames, paths and model weights. The legacy wheel and pilot-only script copy are absent from the rebased branch. The prior commit records the earlier artifacts. The current branch replays the final experiment on a clean base from upstream main.

Still open: useful dense optimisation despite BF16 quantisation; representative data and broader evaluation; longer-run training stability and memory bounds, plus exact allocator-site attribution; more clients and local steps; multi-GPU training; other launch paths; timeout/preemption, dropout, restart/resume, full-disk and corrupt-tile recovery. The example still uses internal tensor types. The result-upload path is available upstream through #5952.
