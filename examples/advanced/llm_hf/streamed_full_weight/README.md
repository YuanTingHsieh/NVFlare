# Streamed full-weight Llama FedAvg

This proof of concept runs one full-weight SGD step per client per round and streams the complete BF16 model through disk-backed FedAvg. Numerical results for the reference comparison, checkpoint evaluations, learning-rate sweep, and earlier federated campaigns are recorded in [validation-results.json](validation-results.json).

## Three-round Slurm validation

`job.py` completed three rounds of full-weight BF16 FedAvg with two clients on Meta Llama 3 70B in 3h 21m 35s. Each client took one SGD step per round. The server accepted all six updates, and the final checkpoint restored to 723 original tensors covering all 70,553,706,496 parameters. In each round, all 32,768 sampled output-projection values matched the calculated mean of the two client updates. The [run report](pilot-report.pdf) records the configuration, timings, and memory usage for commit `bdf729a42`.

At the baseline learning rate of 0.01, mean loss before each round's local update rose from 3.789 to 7.709 to 15.002 on the same two prompts. The first two global updates increased loss on those prompts. The last loss measurement preceded the third global update.

Server anonymous-memory peaks were 7.92, 10.02, and 10.95 GiB by round. The first cgroup sample in each round was 1.25, 7.89, and 10.03 GiB. The two client allocations peaked between 5.26 and 5.55 GiB across the rounds. These samples cover whole allocations, including both the parent and job processes.

## Learning-rate follow-up

A second Slurm run used the same runtime, prompts, and unclipped SGD. The only trainer change was setting `LEARNING_RATE = 0.001` in the exported `job.py`. All three rounds completed in 3h 19m 27s, and the final 70B checkpoint restored to 723 tensors.

| Learning rate | Before round 1 | Before round 2 | Before round 3 |
| --- | ---: | ---: | ---: |
| 0.01 | 3.789 | 7.709 | 15.002 |
| 0.001 | 3.789 | 4.909 | 13.771 |

The lower rate reduced the initial rise. Both runs increased mean loss on the two prompts at each measured round transition. The single-client sweep below reproduced a harmful local update at 0.001 before averaging. The runs validated the full-weight federated pipeline. The restored final checkpoints were scored separately, as recorded below.

| Peak anonymous memory across the server allocation (GiB) | Round 1 | Round 2 | Round 3 |
| --- | ---: | ---: | ---: |
| 0.01 | 7.92 | 10.02 | 10.95 |
| 0.001 | 8.61 | 10.75 | 11.96 |

On the same allocation-wide measure, the follow-up peaked about 0.7–1.0 GiB higher per round. In that run the server job's anonymous RSS peaked at 8.21, 10.34, and 11.56 GiB. Its first samples in rounds 2 and 3 were 8.19 and 10.65 GiB, close to the preceding peaks. The server parent stayed below 0.44 GiB. Most growth occurred during checkpoint distribution and client uploads. The cause of the retained memory and whether it levels off beyond three rounds remain unknown. See the [run report](pilot-report.pdf#page=4).

## Pretrained reference and final checkpoint evaluation

The pretrained Llama 3 8B BF16 reference run compared all 8,030,261,248 parameters at a learning rate of 0.001 on one 15-token prompt. Both implementations started at loss 4.028. After one step the streamed loss was 3.539 and the Transformers loss was 3.604. The relative L2 difference between their weight updates was 4.76%.

Standard Transformers separately evaluated the base Llama 3 70B checkpoint and both restored three-round outputs. Each column below is the mean loss over two prompts.

| Checkpoint | Training prompts | Held-out synthetic prompts |
| --- | ---: | ---: |
| Base model | 3.789 | 3.859 |
| Final at 0.01 | 21.675 | 23.824 |
| Final at 0.001 | 8.556 | 8.695 |

At 0.001, measured training loss fell from 13.771 before round 3 to 8.556 after it. Both final checkpoints scored worse than the base model on both prompt sets.

## Single-client 70B learning-rate sweep

Four independent trials started from the same 70,553,706,496-parameter BF16 base checkpoint. Each trial used the committed `DenseStep` implementation for one plain SGD step on the site-1 prompt, followed by immediate loss evaluation. The held-out scores use two separate synthetic prompts about a banana and broccoli. Training loss before the step was 3.710 and mean held-out loss was 3.858 for every trial.

| Learning rate | Training loss after step | Mean held-out loss after step |
| --- | ---: | ---: |
| 0.001 | 7.007 | 6.733 |
| 0.0003 | 2.862 | 3.073 |
| 0.0001 | 3.284 | 3.481 |
| 0.00003 | 3.610 | 3.786 |

The three smaller rates lowered loss on every scored prompt. At 0.001 the local update increased loss before averaging. The 0.0003 federation finished at training loss 13.262, above the base model's 3.789. The 0.0001 follow-up improved its first global model to 3.385, but an early score of its second global model rose to 3.978; its final output is still pending. A 0.00003 follow-up is being prepared.

The four trials ran concurrently on four NVIDIA GB300 GPUs, with one GPU per trial, and completed in 17m 48s. Each SGD step took about 9m 03s and peaked at 2.78 GB of GPU memory reserved. Process peak RSS ranged from 1.89 to 1.98 GiB, including scoring. These measurements cover this single-client experiment.

Run one trial with the same prepared index used by the federated job. Repeat with a new result filename for each learning rate. The script deletes its temporary updated weights after scoring and writes measurements to the result JSON.

```bash
python "$example/validate_learning_rate.py" \
  --model "$model" --index "$work/prepared/model.safetensors.index.json" \
  --workspace "$work" --learning-rate 0.0003 --device cuda \
  --expected-parameters 70553706496 --result "$work/trial-0.0003.json"
```

The scorer loads one transformer block at a time. The scoring batch contains the training prompt and two right-padded held-out prompts, with padding excluded from the loss. It was checked against Transformers on the generated BF16 fixture. See pages 5 and 6 of the [run report](pilot-report.pdf#page=5) for the reference comparison, final checkpoint losses, and sweep.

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
  --workspace "$work/jobs" --device cuda --rounds 3
```

The default client SGD learning rate is 0.00003. It lowered loss in the single-client sweep and is the conservative follow-up to the unstable 0.0003 and 0.0001 multi-round trajectories. Pass `--learning-rate` to `export` or `simulate` to select another rate. The job passes that value to each client step.

The preparation step splits large tensors into pieces of up to 32 MiB. It hard-links shards that still contain unsplit tensors, so the original checkpoint and prepared directory must be on the same filesystem. The model, prepared index and experiment paths must be visible at the same absolute paths from the relevant processes.

The exported job is `$work/jobs/llama-streamed-full-weight-smoke`. Submit that folder with the admin client from a provisioned NVFlare deployment:

```text
submit_job /shared/experiments/llama3-70b/jobs/llama-streamed-full-weight-smoke
```

## Deploy on Slurm

Provision one server and clients named `site-1` and `site-2`. Run the server parent (SP) and server job (SJ) together in a 64 GiB CPU Slurm allocation with the process server job launcher. Run each client parent (CP) in its own 16 GiB CPU Slurm allocation with scheduler access. `ClientProcessJobLauncher` starts the client job (CJ) as a process in that same allocation. The CJ requests GPU task workers through its CP, which submits them to Slurm. Each worker runs in a separate allocation.

Each worker requests one GPU, 8 GiB of host RAM and 45 minutes in Slurm by default. The validated run used `--gpus-per-node 4` to satisfy the site's minimum allocation. The training script uses one visible GPU. The server and client CPU allocations had a six-hour time limit to allow for three rounds, scheduler waits, and result uploads.

On the server, create a private, disk-backed temporary directory and set these environment variables before starting the parent. The server job inherits them.

```bash
export TMPDIR=/shared/experiments/llama3-70b/server-tensor-spool
export NVFLARE_DENSE_SERVER_DROP_FILE_CACHE=1
mkdir -p -m 700 "$TMPDIR"
```

Choose a disk-backed filesystem for `TMPDIR`. Two 70B BF16 updates occupy about 282 GB before aggregation. The global checkpoint and its archive each occupy about 141 GB. Allow additional space for the initial checkpoint, client artifacts and in-progress files.

Export `NVFLARE_DENSE_DISK_TASK_TENSORS=1` before starting each CP so its CJ keeps verified task tensors on disk. Merge these settings into each client's `local/resources.json`. Set the client workspace, the compute-reachable host of the CP/CJ allocation, and the Slurm account and GPU partition for that site. See the [Slurm task deployment guide](../../../../docs/user_guide/admin_guide/deployment/slurm_task_launcher.rst#process-cj-on-a-login-node-or-submit-host).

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
    "worker_timeout": 2400,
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
          "NVFLARE_DENSE_DISK_TASK_TENSORS": "1"
        }
      }
    }
  }
}
```

The client site settings above allow 40 minutes for the GPU worker. The job configures a 45-minute result submission timeout.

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

The slow suite also includes a Linux RSS regression that sends a logical 2 GiB model to two receivers progressing at different speeds for four rounds. It checks that the sender's RSS growth stays below 1 GiB and retained anonymous memory grows by less than 256 MiB between the first and last round. This checks the tensor serialization and disk-consumer path. Network transport and the full server process have separate memory behavior.

The pre-merge workflow selects this slow test file in its `streamed-llama-tests` job with CPU PyTorch and Transformers 5. The job also runs the tensor downloader, lazy-reference, task-artifact, and stream-future unit suites.

## Compare a pretrained BF16 step

Run the reference comparison on a local untied BF16 Llama checkpoint, such as the [Meta Llama 3 8B base model](https://huggingface.co/meta-llama/Meta-Llama-3-8B). Use a GPU that fits the full reference model and its gradients, about 32 GB before activations for Llama 3 8B. The workspace must already exist on the same filesystem as the checkpoint.

```bash
python "$example/validate_bf16_reference.py" /shared/models/Meta-Llama-3-8B \
  --workspace /shared/experiments/llama3-8b --device cuda --learning-rate 0.001
```

Both implementations take one plain SGD step on the same synthetic prompt in BF16. The script measures loss before and after each step with the same token sequence. It also reports the L2 distance between the candidate and reference weight updates divided by the L2 norm of the reference update, across all parameters. The command exits with status 1 if the absolute loss difference exceeds 0.01 before the step or 0.10 after the step, or if the relative update error exceeds 10%. These thresholds allow for BF16 rounding and differences in reduction order. The CPU integration suite exercises this CLI on its generated BF16 checkpoint.

## Runtime changes

NVFlare already provides task execution, disk-backed FedAvg, and disk-backed tensor streaming. The pilot changes carried in this branch avoid read-ahead during checkpoint header scans, keep verified task artifacts as lazy references, advise the kernel to drop cached streaming pages, and release settled stream task handles. The two environment variables are process-level pilot switches. The page-cache switch is read when the streaming module loads, so set it only on the server for this example. The example uses internal lazy-tensor types and is tied to this branch.

`job.py` uses the Process coordinator support from [PR #5771](https://github.com/NVIDIA/NVFlare/pull/5771). The earlier one-round job and runtime wheel are available in the [archived pilot commit](https://github.com/YuanTingHsieh/NVFlare/tree/6c3d72ee1405b5afcda9a32252cfb90ce84ea78d/examples/advanced/llm_hf/streamed_full_weight/pilot).
