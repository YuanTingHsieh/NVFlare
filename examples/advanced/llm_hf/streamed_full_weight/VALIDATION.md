# Streamed full-weight validation record

[Usage and deployment](README.md).

## Three-round pipeline validation: training remains unstable

Two clients completed three full-weight BF16 FedAvg rounds on Meta Llama 3 70B at `--learning-rate 0.00003`, using the job and runtime from commit [`1432eed85`](https://github.com/YuanTingHsieh/NVFlare/commit/1432eed85fcf6e1ad787ab8ae7de7d15032bcd6f). The trainer uses unclipped SGD with updates written directly to BF16 weights; it keeps no momentum or FP32 master copy. The source includes upstream main through `dae3f31b0`. Relative to the preceding 0.0003 case, the only trainer change is its default rate; each export passed the selected rate explicitly. The follow-up also used server-only `MALLOC_ARENA_MAX=2`, as evaluated independently in the memory control below. Client and GPU-worker allocator settings were unchanged.

| Learning rate | Before round 1 | Before round 2 | Before round 3 | Final / Transformers |
| --- | ---: | ---: | ---: | ---: |
| 0.0003 | 3.789 | 2.941 | 6.708 | 13.262 |
| 0.0001 | 3.789 | 3.385 | 3.966 | 12.763 |
| 3e-05 | 3.789 | 3.701 | 3.500 | 4.622 |

At 0.0003, the first global model improved but the second worsened. Selecting a rate from one step did not establish stability across rounds. At 0.0001, the final training loss was 12.763, above the base model. At 0.00003, the independent final training-prompt loss was **4.622**, above the base model's **3.789**. The 0.00003 NVFlare job completed in `3:16:51.879741`; restoration followed. All six local steps processed all 70,553,706,496 parameters. The final output restored to 723 original tensor names, shapes and dtypes.

| 0.00003 evaluation group | Base loss | Final loss |
| --- | ---: | ---: |
| Two training prompts | 3.789 | 4.622 |
| Two related template holdouts | 3.859 | 4.742 |
| Four varied synthetic texts | 2.706 | 2.775 |

Standard Transformers scored each prompt separately on the restored full model on one NVIDIA GB300, using a separate 256 GiB host allocation. That reference evaluator loads all weights on the GPU; the streamed trainer's low-memory result does not apply to it. The out-of-core scorer independently batched the same eight right-padded prompts in one model pass per checkpoint. Their maximum per-prompt loss difference was 0.0227, passing the preselected 0.05 limit.

The four varied synthetic texts concern science, arithmetic, geography and English grammar. Eight short texts demonstrate the measured optimisation and scoring behaviour; they do not establish generalisation or downstream usefulness.

In every round, all 32,768 sampled output-projection values exactly matched the mean of the two distinct client results. A separate comparison sampled 10,485,760 values across all 720 decoder tensors; changed samples appeared in 80/80 blocks. These are sampled checks, not assertions about every BF16 element. Numerical evidence is in [validation-results.json](validation-results.json) and [the report](pilot-report.pdf#page=1).

The topology remains SP+SJ in one 64 GiB CPU allocation, each CP+CJ in a separate 16 GiB CPU allocation, and separate Slurm GPU task allocations with 8 GiB host caps. No NVFlare parent or job runs on the login node. Each task reserved four GPUs because of the site's minimum and used one. Experiments overlapped on shared storage, so runtimes are descriptive rather than a controlled performance comparison.

## Completed 0.0003 federation

The earlier selected-rate case used source [`248bb8c9c`](https://github.com/YuanTingHsieh/NVFlare/commit/248bb8c9c92831c4cdf8b31b857548cc1bdcf167). The NVFlare job completed in `3:12:47.751127`; its final checkpoint was then restored and independently evaluated. Its unstable pre-update trajectory is included in the table above, and its independent final evaluation is retained here:

| 0.0003 evaluation group | Base loss | Final loss |
| --- | ---: | ---: |
| Two training prompts | 3.789 | 13.262 |
| Two related template holdouts | 3.859 | 13.363 |
| Four varied synthetic texts | 2.706 | 13.316 |

## Three-step pretrained 8B discriminator

Four independent trials used the committed reference CLI from source [`96889871c`](https://github.com/YuanTingHsieh/NVFlare/commit/96889871c3c9f7302935f37df579b1c22c51ba07). Each implementation retained its own weights across three SGD steps on the same 15-token prompt. All 8,030,261,248 parameters were compared after every update. Initial loss was 4.028 in both implementations. The four trials used four GB300 GPUs concurrently and completed in 5.80 minutes.

| Rate | Streamed loss after steps 1 / 2 / 3 | Transformers loss after steps 1 / 2 / 3 | Largest cumulative update error | Agreement gates |
| --- | --- | --- | ---: | --- |
| 0.01 | 6.696 / 6.422 / 36.492 | 6.705 / 6.494 / 36.510 | 5.69% | Pass |
| 0.001 | 3.539 / 3.696 / 17.943 | 3.604 / 3.512 / 5.685 | 58.69% | Fail |
| 0.0003 | 2.108 / 1.158 / 0.943 | 2.113 / 1.076 / 1.215 | 21.62% | Fail |
| 3e-05 | 3.668 / 3.353 / 3.051 | 3.665 / 3.340 / 3.048 | 6.08% | Pass |

At 0.01 and 0.001, ordinary Transformers also ended above the base loss, confirming that this unclipped BF16 SGD setup can be unstable without offloading or FedAvg. Agreement failed at 0.001 and 0.0003; accumulated BF16 differences may amplify, but an implementation fault is not excluded. At 0.00003, both 8B trajectories improved at every step and passed comparison gates. The 70B federation still worsened, so its cause remains unresolved.

The two failed comparison gates are preserved, alongside their nonzero CLI exit codes. Completing the diagnostic is not the same as passing every comparison. See [page 5](pilot-report.pdf#page=5) and the full per-step JSON. This experiment does not test federation, held-out quality or the 70B checkpoint.

## Server memory investigation

The 0.0003 run used the default native allocator. Server-allocation anonymous peaks were **8.17 / 9.90 / 11.03 GiB**. A separate two-client, **one-round 70B** control changed only the server environment to `MALLOC_ARENA_MAX=2` before Python startup; it completed and restored all parameters. Its allocation anonymous peak was **1.12 GiB**, versus **8.17 GiB** in the default run's first round. This is an allocator control at the same learning rate, not a training-quality experiment.

The subsequent 0.00003 federation used the same server-only setting for three rounds, with memory probes active from startup. Fully sampled server-job round peaks were **round 1: 0.88 / round 2: 0.92 / round 3: 0.99 GiB**. Streamed workers peaked at **2.78 GB GPU reserved**. Observed CP+CJ anonymous host peaks were **5.67 / 5.51 GiB**.

Host reservations were retained. Observed peak total charged server memory, including file cache, was **64.00 GiB** in the 0.00003 run and **64.00 GiB** in the one-round control. File cache can approach the reservation during output archiving. These results do not validate a smaller RAM reservation or behaviour beyond three 70B rounds. The earlier 0.0001 trace missed early round 1; its coverage flags remain in the numerical evidence. Client parent/job host memory exceeded 5 GiB even though GPU-worker reservation was below 5 GB.

A controlled **CPU-only 12-round federation** used a logical 2 GiB tensor collection, two clients, real networking and disk-backed FedAvg. Clients returned the full weights without neural training. Both variants completed 48 payload transfers of 2,147,493,888 bytes each. With the default allocator, per-round server-job anonymous RSS peaks rose from **2.95 to 7.43 GiB**. With server-only `MALLOC_ARENA_MAX=2`, peaks stayed within **0.53–0.63 GiB**. This isolates native allocator behaviour as a major contributor in that workload; exact native allocation sites and longer 70B behaviour remain open.

Additional component evidence:

- A four-round logical 2 GiB stream with skewed receivers passed the Linux peak-RSS regression: **47.8 MiB** growth against a **<1 GiB** limit. Restoring the payload cache as a negative control produced **2.03 GiB** growth and correctly failed the criterion.
- Metadata-only reads of 4,653 synthetic sparse 32 MiB files produced file-cache peaks of **581.64 MiB** with native mmap scanning and **15.88 MiB** with bounded reads. This is a header-reader ablation, not a four-patch 70B ablation. The RSS regression does not enable the page-cache switch; it does not show that all four patches are required.
- Eight-round concurrent serializer/consumer probes stayed approximately flat at completed-round samples with cache advice both off and on. That component workload did not reproduce full-server multi-GiB retention.

Anonymous RSS, whole-allocation anonymous memory, file cache and GPU reservations are different measures. See [the memory evidence](pilot-report.pdf#page=6). The optional Linux/glibc allocator setting applies before server Python startup; it was not enabled in the 0.0003 three-round case.

## Earlier baseline at 0.01

`job.py` completed three rounds of full-weight BF16 FedAvg with two clients on Meta Llama 3 70B in 3h 21m 35s. Each client took one SGD step per round. The server accepted all six updates, and the final checkpoint restored to 723 original tensors covering all 70,553,706,496 parameters. In each round, all 32,768 sampled output-projection values matched the calculated mean of the two client updates. Baseline source `bdf729a42` is retained in [validation-results.json](validation-results.json). The [report](pilot-report.pdf) describes the current job and compares the learning rates.

At the baseline learning rate of 0.01, mean loss before each round's local update rose from 3.789 to 7.709 to 15.002 on the same two prompts. The first two global updates increased loss on those prompts. These pre-update measurements preceded the local steps; the final restored checkpoint was evaluated separately below.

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

On the same allocation-wide measure, the follow-up peaked about 0.7–1.0 GiB higher per round. In that run the server job's anonymous RSS peaked at 8.21, 10.34, and 11.56 GiB. Its first samples in rounds 2 and 3 were 8.19 and 10.65 GiB, close to the preceding peaks. The server parent stayed below 0.44 GiB. Most growth occurred during checkpoint distribution and client uploads. The allocator investigation above identifies a major contributor in the controlled protocol workload. A trace beyond three 70B rounds with allocator limits remains open. See the [run report](pilot-report.pdf#page=6).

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

The three smaller rates lowered loss on every scored prompt. At 0.001 the local update increased loss before averaging. The 0.0003 and 0.0001 federations did not sustain the first-step improvement; their final losses are preserved above. The 0.00003 federation also finished worse than the base model. No tested rate has yet established stable three-round 70B training.

The four trials ran concurrently on four NVIDIA GB300 GPUs, with one GPU per trial, and completed in 17m 48s. Each SGD step took about 9m 03s and peaked at 2.78 GB of GPU memory reserved. Process peak RSS ranged from 1.89 to 1.98 GiB, including scoring. These measurements cover this single-client experiment.

Run one trial with the same prepared index used by the federated job. Repeat with a new result filename for each learning rate. The script deletes its temporary updated weights after scoring and writes measurements to the result JSON.

```bash
python "$example/validate_learning_rate.py" \
  --model "$model" --index "$work/prepared/model.safetensors.index.json" \
  --workspace "$work" --learning-rate 0.00003 --device cuda \
  --expected-parameters 70553706496 --result "$work/trial-0.00003.json"
```

The scorer loads one transformer block at a time. The scoring batch contains the training prompt and two right-padded held-out prompts, with padding excluded from the loss. It was checked against Transformers on the generated BF16 fixture. See page 4 of the [run report](pilot-report.pdf#page=4) for the reference comparison and learning-rate outcomes. Full numerical results are retained in the JSON evidence.

