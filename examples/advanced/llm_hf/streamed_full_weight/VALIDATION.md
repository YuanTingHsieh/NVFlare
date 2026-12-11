# Streamed full-weight validation record

[Usage and deployment](README.md).

The experiment branch now takes both offload options from upstream main
`f864cd1af` ([#6015](https://github.com/NVIDIA/NVFlare/pull/6015), which includes
the earlier result-upload change [#5952](https://github.com/NVIDIA/NVFlare/pull/5952)
in its base). The 70B Slurm measurements below and in the PDF refer to the
specific source commits listed for each run.

## Verification after merging #6015

At source `13c309513`, a tiny BF16 Llama checkpoint was prepared and exported with the Slurm
configuration. The export configured two clients and four rounds with
task-lifetime execution, native PyTorch full-weight exchange, and both
offload options. The task-worker configuration, artifact and protocol tests
and the real Process-worker round trip passed all 309 selected cases.
On macOS, all 10 applicable slow Llama tests passed, including three-round
BF16 aggregation and checkpoint restore. The Linux-only RSS regression was
skipped. The [numerical record](validation-results.json) lists the test
selections, outcomes and source file hashes in `post_merge_6015_checks`.

A CPU-only Slurm job on the exact merged source `fd59a6f55` also passed all
**31 selected Linux cases**, including the 2 GiB tensor-streaming RSS
regression. The test session took 989.73 seconds. The
`linux_6015_followup` JSON entry records the source archive, test hashes and
suite selection.

## Four rounds with merged input and result offload

The matched 70B experiment completed at `fd59a6f55` using upstream main
`f864cd1af`, with merged #6015 for worker inputs and #5952 for CJ result
uploads. Two clients ran four full-weight FedAvg rounds using the same
checkpoint, synthetic training texts, task-mode topology, BF16 SGD,
learning rate `0.00003` and global gradient clipping at 10 as the earlier run.
Both sites ran on the same Slurm cluster. The login node was used to submit
and monitor jobs. Slurm placed the server and both client coordinators in
three separate CPU allocations on one compute node. The eight task-mode
workers ran in separate GB300 GPU allocations. Each task requested four GPUs
and 8 GiB of host RAM and used one GPU. The [deployment diagram](pilot-report.pdf#page=2)
shows the measured setup and a proposed two-cluster deployment.

| Measurement | Merged runtime `fd59a6f55` | Prototype-input run `5d73f4d68` |
| --- | ---: | ---: |
| Transformers training-text loss, base → final | 3.788794 → 3.763741 | 3.788794 → 3.763741 |
| NVFlare duration (h:mm:ss) | 4:16:25 | 4:05:41 |
| Mean server round (minutes) | 62.65 | 60.07 |
| Mean local step per worker (minutes) | 15.72 | 15.70 |
| Server allocation peak anonymous memory (GiB) | 5.48 | 5.30 |
| Worker peak CPU process RSS (GB) | 2.18 | 2.22 |
| Peak PyTorch GPU reservation (GB) | 3.72 | 3.72 |

The incoming-checkpoint training-text means were
3.78897 / 3.78409 / 3.76924 / 3.76905 for rounds 1 through 4. Each round matched all
32,768 sampled FedAvg values. All 723 restored tensors loaded in Transformers.
The final checkpoint changed 501,497 of
70,553,706,496 stored BF16 values across
80/80 decoder blocks.

The concurrent Linux RSS job used a separate Slurm allocation on the
same CPU node during the beginning of round 1. The timings reflect each
run's observed scheduler and storage conditions. The [timing tables](pilot-report.pdf#page=3)
show server round wall time and the separately timed local training steps.
GPU idle time was not measured. See
`merged_main_6015_campaign` in the [numerical record](validation-results.json)
for per-round timing, sampled memory coverage, source hashes and evaluation scores.

## Earlier 70B run with the prototype input option

The rebased two-client, four-round campaign completed on upstream main `c52b0bb5b` with merged [PR #5952](https://github.com/NVIDIA/NVFlare/pull/5952). Tested source `5d73f4d68` adds the explicit worker-input opt-in and enables both offload modes. Independent training-prompt loss **fell from 3.7888 to 3.7637**. All four sampled FedAvg checks passed, and the final checkpoint loaded in Transformers.

**BF16 update limit.** The final global model differs from the base at 501,497 of 70,553,706,496 values (0.000711%). This experiment measures optimization on short synthetic prompts. See [numerical evidence](validation-results.json) and [the report](pilot-report.pdf).

The tested source is [`5d73f4d68`](https://github.com/YuanTingHsieh/NVFlare/commit/5d73f4d680fe4aec6e4783cff470579191a4338f). The model revision, prompts, optimizer, topology and resource limits match the earlier clipped setup. The trainer uses one GB300 per Slurm task. The qualification used direct Slurm submission with `sbatch` and NVFlare CLI provisioning. AIHub submission and broker integration were outside this run. All NVFlare roles run in compute allocations. The server and two client CPU allocations shared one physical compute node, with separate Slurm memory limits. The task-lifetime app explicitly requests lazy worker inputs and the #5952 result upload path. Each of the eight steps received 4,653 lazy tensor references, and the verifier observed eight complete CJ pin sets of 4,653 files per set. The prior header, downloader and stream-future pilot patches are absent. Their runtime files match main byte for byte.

The Hugging Face base checkpoint is
[meta-llama/Meta-Llama-3-70B](https://huggingface.co/meta-llama/Meta-Llama-3-70B).
Each client repeats one synthetic training text per round. Site 1 uses an
apple instruction and response, and site 2 uses a carrot instruction and
response. Labels are the next tokens in the full text, including the
instruction and response. Each text has 15 tokens. Reported loss is
cross-entropy in nats per token. The independent evaluator averages the
per-text losses within each set.

| Texts evaluated | Base | Restored final |
| --- | ---: | ---: |
| 2 training texts about apple and carrot | 3.788794 | 3.763741 |
| 2 texts using the same template about banana and broccoli | 3.858811 | 3.833897 |
| 4 other synthetic texts on science, arithmetic, geography and grammar | 2.706160 | 2.698782 |

Incoming-global training means before rounds 1–4 were **3.78897 / 3.78409 / 3.76924 / 3.76905**. Independent evaluation ran after the fourth update. The tiled scorer agreed within 0.01577 per prompt.

NVFlare duration was **4:05:41 (h:mm:ss)**. Local SGD steps took **15.38–16.10 minutes**. The server allocation’s sampled anonymous peak was **5.30 GiB**. The worker peak was **2.22 GB process RSS** and **3.72 GB PyTorch GPU reserved**. The earlier full-branch job took 4:51:44 and peaked at 1.20 GiB of server anonymous RAM. File cache brought charged memory to approximately 64 GiB on the server and 16 GiB on each client allocation. The probes recorded zero OOM kills. These runs differ in runtime and storage conditions, so elapsed time alone cannot isolate #5952’s effect. The numerical record keeps allocation charges, file cache and per-round timing and sampling coverage separately.

Exact comparison of every parameter found changes in 80/80 decoder blocks. Each round matched all 32,768 sampled FedAvg values. All 723 restored tensors loaded in ordinary Transformers.

Recorded local losses, gradient norms, clip scales and change counts match the prior full-branch run exactly. The final prompt scores and exact count of changed values also match.

See `rebased_main_5952_campaign` in the numerical record for per-client clipping and I/O, scorer checks, source hashes and timings. The earlier campaigns remain below for comparison.

## Linux CPU test follow-up

On December 8, 2026, a CPU-only Slurm job ran the complete slow Llama suite
and the input/result offload configuration tests. All **31 selected cases
passed**, including the 2 GiB Linux RSS regression. The test used runtime
`760e1cbc4` with the two test files recorded at `fc79f5283`. The
`linux_cpu_followup` JSON entry pins the hashes to that test-file revision.
The RSS test exercises the tensor
serializer and disk consumer in isolation. The 70B allocation measurements
above come from the separate federation.

## Earlier four-round clipped federated validation

Both campaigns use Meta Llama 3 70B base revision `c82494877ce7f6d7d317c56ec081328e382c72fe`, all **70,553,706,496 BF16 parameters**, two clients, four rounds and one local SGD step per client per round. The learning rate is `0.00003`, with global L2 gradient clipping at 10, no momentum and no FP32 master weights.

| Runtime | Trainer | NVFlare duration (h:m:s) | Base training loss | Final / Transformers |
| --- | --- | --- | ---: | ---: |
| Full branch, four pilot changes | `bd9625776` | 4:51:44 | 3.788794 | 3.763741 |
| Main 11061 + lazy artifacts only | `bd9625776` | 4:27:30 | 3.788794 | 3.763741 |

| Measurement | Full branch | Lazy only |
| --- | ---: | ---: |
| Incoming-global mean loss before round 1 local updates | 3.78897 | 3.78897 |
| Incoming-global mean loss before round 2 local updates | 3.78409 | 3.78409 |
| Incoming-global mean loss before round 3 local updates | 3.76924 | 3.76924 |
| Incoming-global mean loss before round 4 local updates | 3.76905 | 3.76905 |
| After round 4 / independent Transformers | 3.763741 | 3.763741 |

The full-branch trainer and framework are byte-pinned to `bd9625776`. The ablation uses the identical trainer file with framework base `11061cc6c` plus only the four-line lazy artifact return; the other three pilot patches are absent. Module and trainer SHA256 values are retained in the JSON. Both use `MALLOC_ARENA_MAX=2` in the server, client coordinators and workers. These are separate exact sources, not a claim that the ablation ran on unmodified main.

| Independent scoring group | Base | Full-branch final | Lazy-only final |
| --- | ---: | ---: | ---: |
| Two training prompts | 3.788794 | 3.763741 | 3.763741 |
| Two related template holdouts | 3.858811 | 3.833897 | 3.833897 |
| Four varied synthetic texts | 2.706160 | 2.698782 | 2.698782 |

Ordinary Transformers independently loads and scores the complete restored model in a separate GPU allocation with 256 GiB host RAM. The tiled scorer independently checks the eight same texts; the maximum per-prompt difference passed the preselected 0.05 limit. These synthetic texts do not establish generalisation or downstream usefulness.

### BF16 changes and clipping cost

| Round / client | Raw gradient norm | Clip scale | Changed local BF16 values | Fraction of all weights | Local step / clipping pass (min) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 / site-1 | 78.790525 | 0.126919 | 474,207 | 0.000672% | 15.99 / 7.92 |
| 1 / site-2 | 80.479304 | 0.124256 | 494,120 | 0.000700% | 15.81 / 7.77 |
| 2 / site-1 | 79.691550 | 0.125484 | 472,977 | 0.000670% | 16.81 / 8.31 |
| 2 / site-2 | 82.452201 | 0.121282 | 486,935 | 0.000690% | 16.81 / 8.33 |
| 3 / site-1 | 80.602334 | 0.124066 | 466,497 | 0.000661% | 15.53 / 7.65 |
| 3 / site-2 | 83.891191 | 0.119202 | 482,341 | 0.000684% | 16.35 / 8.12 |
| 4 / site-1 | 80.772932 | 0.123804 | 465,191 | 0.000659% | 15.78 / 7.74 |
| 4 / site-2 | 85.762440 | 0.116601 | 473,739 | 0.000671% | 15.86 / 7.78 |

**Most stored BF16 values do not change.** These exact local counts cover all updated tiles; unchanged embedding tiles are carried forward with zero changes. Whole-model gradients and full-weight transport do not imply every stored value moves. This quantisation limits the practical interpretation even if loss falls.

| Exact final global comparison against base | Values compared | Changed values | Fraction changed | Decoder blocks with any change |
| --- | ---: | ---: | ---: | ---: |
| Full branch | 70,553,706,496 | 501,497 | 0.000711% | 80/80 |
| Lazy only | 70,553,706,496 | 501,497 | 0.000711% | 80/80 |

The final comparison reads every original/restored BF16 parameter in bounded 32 MiB chunks, not just the earlier sampled rows. It counts the final cumulative difference against the base after four rounds, not the sum of local changes across steps. Per-tensor counts and the checker source are retained privately; public JSON retains aggregates, all 80 block counts and the helper hash.

Across the eight full-branch tasks, the forward phase took **2.79-2.96 min**, backward/gradient staging **5.07-5.58 min**, and clipping/update **7.65-8.33 min**. Total local steps took **15.53-16.81 min**. Startup, input verification, artifact finalisation and transfer are outside that local-step timer.

Per task, raw-gradient writes, raw-gradient reads, original-weight reads during the clipping pass and updated-weight writes each covered **139.11-139.13 GB** of tensor payloads. Raw-gradient writing and the two clipping-pass reads are additional logical I/O relative to the unclipped hook path. This is not a physical disk-traffic measurement; OS caching remains. Peak files owned by the local step were **139.15-139.16 GB**, including gradients and output weights as they coexist. Deleting gradients tile by tile avoids retaining two complete extra copies. Input artifacts, other model copies and filesystem overhead are excluded. There is no controlled clipped/unclipped wall-time benchmark.

### Four-round server memory and topology

| Runtime / round | First / peak / last SP+SJ anonymous RAM (GiB) |
| --- | --- |
| Full branch / 1 | 0.568 / 1.095 / 0.994 |
| Full branch / 2 | 1.026 / 1.157 / 0.986 |
| Full branch / 3 | 1.001 / 1.173 / 1.033 |
| Full branch / 4 | 1.064 / 1.200 / 1.017 |
| Lazy only / 1 | 0.995 / 4.617 / 2.618 |
| Lazy only / 2 | 2.618 / 5.074 / 2.696 |
| Lazy only / 3 | 2.696 / 5.906 / 2.635 |
| Lazy only / 4 | 2.635 / 4.385 / 2.714 |

These are like-for-like, whole-allocation anonymous-memory samples every five seconds, with complete coverage flags for all four rounds. Total charged memory, file cache and per-process measures remain separate in the JSON. The 64 GiB server, 16 GiB CP+CJ and 8 GiB task-worker host caps were retained; anonymous usage alone does not validate smaller caps or physical-RAM requirements.

All roles run as native Python processes. SP and SJ share one CPU allocation via `ServerProcessJobLauncher`. Each CP and CJ share their own CPU allocation via `ClientProcessJobLauncher`; `SlurmTaskLauncher` creates a separate GPU task allocation. The separate CPU allocations were packed onto one physical compute node, with independent Slurm limits. Allocation IDs are not node IDs. No NVFlare parent, job, driver or trainer runs on the login node. Each task reserved four GB300 GPUs to meet site policy and used one. Shared-storage concurrency makes runtimes descriptive, not a controlled speed comparison.

The lazy-only federation completing at the same caps establishes that the other three pilot patches were not required for this tested workload. It does not measure each patch's individual memory benefit or prove a long-run bound. Unmodified main with only the allocator setting still failed the first worker block under the 8 GiB cap, as recorded below.

Every round passed a 32,768-value sampled FedAvg check against distinct client results. Both final outputs restored to all 723 original tensor names/shapes/dtypes and loaded in Transformers. The complete numerical records are in `clipped_federated_campaigns` in the JSON; [the report](pilot-report.pdf) presents the setup, storage method, timings, quantisation and memory comparison.

Still open: practical dense optimisation despite BF16 quantisation, representative data/evaluation, more clients and local steps, multi-GPU training, other launch paths, longer-run training stability and memory attribution/bounds, and worker timeout/preemption, dropout, restart/resume, full-disk and corrupted-tile recovery. Those earlier runs used pilot switches and private APIs. See the rebased campaign above for the current setup.

## Recorded 70B optimizer controls

These controls use the original Meta Llama 3 70B base checkpoint (70,553,706,496 BF16 parameters), plain SGD without momentum, and learning rate `0.00003`. They are recorded in `optimizer_controls_70b` in [validation-results.json](validation-results.json).

| Three consecutive single-client steps | Before | After step 1 | After step 2 | After step 3 |
| --- | ---: | ---: | ---: | ---: |
| Streamed `DenseStep` | 3.709729 | 3.610143 | 3.460987 | 3.318090 |
| Ordinary Transformers | 3.705616 | 3.618292 | 3.471949 | 3.323894 |

Both related template holdouts also improved. The streamed helper used source `25788abda` with runtime `1432eed85`; it completed in 32m09s. Ordinary Transformers loaded the complete model across two GB300 GPUs with 256 GiB host RAM and completed in 2m01s. This is qualitative trajectory agreement, not a per-parameter 70B equivalence check or a controlled speed comparison.

Ordinary Transformers manual two-client FedAvg used the same two training prompts, independent full-weight local updates from each global model, and a BF16 full-weight mean. No NVFlare, network transport or offloading was used. The initial mean training loss was **3.788794**.

| Four-round reference | After round 1 | After round 2 | After round 3 | After round 4 |
| --- | ---: | ---: | ---: | ---: |
| BF16, unclipped | 3.690845 | 3.515054 | 5.511676 | 9.259950 |
| BF16, clip 80 | 3.692089 | 3.550537 | 3.591136 | 3.446537 |
| FP32 masters, unclipped | 3.695682 | 3.476865 | 3.664437 | 3.845020 |
| FP32 masters, clip 80 | 3.694354 | 3.531241 | 3.538876 | 3.404954 |

The unclipped reference reproduces the third-update loss increase without NVFlare, so NVFlare is not necessary for the instability. FP32 master weights alone did not fix this setting. This does not establish that every numerical difference in the streamed trajectory has been explained.

An eight-round threshold sweep on this same 70B model then tested BF16 clipping at 40, 20, 10 and 1, plus FP32 masters with clipping at 10. BF16 clipping at **10** produced mean losses **3.775628, 3.771058, 3.767087, 3.763460, 3.754112, 3.742464, 3.729716, 3.708233**: all eight rounds decreased. Masters plus clip 10 also decreased each round, ending at **3.672601**. Clip 40, 20 and 1 were not monotonic; their full results are retained in the JSON. Norm 10 was selected after this sweep. These are ordinary-Transformers manual FedAvg results, not eight NVFlare rounds.

## Related upstream task-result work

[PR #5952](https://github.com/NVIDIA/NVFlare/pull/5952) merged as `c98c66d72` and is an ancestor of the main revision used for the rebased campaign. It keeps verified task-result files independently owned during client-job upload. The earlier full-branch and lazy-only campaigns used the pilot's result handling. The rebased run enabled the merged #5952 result path and the separate worker-input option. Its verifier observed complete upload pin sets for both clients in all four rounds.

## Task-artifact memory isolation at 70B

Unmodified main `11061cc6c` with `MALLOC_ARENA_MAX=2` on server, client coordinators and GPU workers failed the **8 GiB worker host-RAM limit** during the first forward block. Both workers reported Slurm host OOM before any clipped update completed. This is a failed run, separate from the rising-loss question.

A controlled four-case probe read the complete 4,653-piece 70B artifact, then ran embedding and three forward blocks. Only the artifact tensor-return choice and allocator setting varied. The lazy case preserved descriptor and checksum validation and returned disk references instead of ordinary tensors; the other three pilot patches were absent.

| Artifact mode | Allocator arenas | Anonymous CPU RAM after blocks 1 / 2 / 3 (GiB) |
| --- | --- | --- |
| Ordinary tensors | Default | 3.12 / 4.72 / 6.31 |
| Ordinary tensors | 2 | 3.11 / 4.70 / 6.30 |
| Lazy disk references | Default | 1.40 / 1.40 / 1.40 |
| Lazy disk references | 2 | 1.39 / 1.39 / 1.39 |

All four probes completed. This isolates accumulation in the ordinary-tensor artifact path during staging; the allocator setting did not resolve it. It includes no backward pass, completed training step, network transfer or aggregation. It does not by itself prove which patches are needed for a complete federation. See `task_artifact_gpu_staging_70b` in the numerical evidence.

## Earlier unclipped three-round pipeline runs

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

In every round, all 32,768 sampled output-projection values exactly matched the mean of the two distinct client results. A separate comparison sampled 10,485,760 values across all 720 decoder tensors; changed samples appeared in 80/80 blocks. These are sampled checks, not assertions about every BF16 element. Numerical evidence is in [validation-results.json](validation-results.json) and the earlier-run evidence below.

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

At 0.01 and 0.001, ordinary Transformers also ended above the base loss, confirming that this unclipped BF16 SGD setup can be unstable without offloading or FedAvg. Agreement failed at 0.001 and 0.0003; accumulated BF16 differences may amplify, but an implementation fault is not excluded. At 0.00003, both 8B trajectories improved at every step and passed comparison gates. The earlier 70B federation still worsened. The subsequent ordinary-Transformers manual 70B FedAvg control above reproduces the third-update rise without NVFlare; the clipped NVFlare campaign is a separate validation.

The two failed comparison gates are preserved, alongside their nonzero CLI exit codes. Completing the diagnostic is not the same as passing every comparison. See the reference comparison above and the full per-step JSON. This experiment does not test federation, held-out quality or the 70B checkpoint.

## Server memory investigation

The 0.0003 run used the default native allocator. Server-allocation anonymous peaks were **8.17 / 9.90 / 11.03 GiB**. A separate two-client, **one-round 70B** control changed only the server environment to `MALLOC_ARENA_MAX=2` before Python startup; it completed and restored all parameters. Its allocation anonymous peak was **1.12 GiB**, versus **8.17 GiB** in the default run's first round. This is an allocator control at the same learning rate, not a training-quality experiment.

The subsequent 0.00003 federation used the same server-only setting for three rounds, with memory probes active from startup. Fully sampled server-job round peaks were **round 1: 0.88 / round 2: 0.92 / round 3: 0.99 GiB**. Streamed workers peaked at **2.78 GB GPU reserved**. Observed CP+CJ anonymous host peaks were **5.67 / 5.51 GiB**.

Host reservations were retained. Observed peak total charged server memory, including file cache, was **64.00 GiB** in the 0.00003 run and **64.00 GiB** in the one-round control. File cache can approach the reservation during output archiving. Those earlier results alone do not validate a smaller RAM reservation or behaviour beyond three rounds; the four-round comparison above is separate. The earlier 0.0001 trace missed early round 1; its coverage flags remain in the numerical evidence. Client parent/job host memory exceeded 5 GiB even though GPU-worker reservation was below 5 GB.

A controlled **CPU-only 12-round federation** used a logical 2 GiB tensor collection, two clients, real networking and disk-backed FedAvg. Clients returned the full weights without neural training. Both variants completed 48 payload transfers of 2,147,493,888 bytes each. With the default allocator, per-round server-job anonymous RSS peaks rose from **2.95 to 7.43 GiB**. With server-only `MALLOC_ARENA_MAX=2`, peaks stayed within **0.53–0.63 GiB**. This isolates native allocator behaviour as a major contributor in that workload; exact native allocation sites and longer 70B behaviour remain open.

Additional component evidence:

- A four-round logical 2 GiB stream with skewed receivers passed the Linux peak-RSS regression: **47.8 MiB** growth against a **<1 GiB** limit. Restoring the payload cache as a negative control produced **2.03 GiB** growth and correctly failed the criterion.
- Metadata-only reads of 4,653 synthetic sparse 32 MiB files produced file-cache peaks of **581.64 MiB** with native mmap scanning and **15.88 MiB** with bounded reads. This is a header-reader ablation, not a four-patch 70B ablation. The RSS regression does not enable the page-cache switch; it does not show that all four patches are required.
- Eight-round concurrent serializer/consumer probes stayed approximately flat at completed-round samples with cache advice both off and on. That component workload did not reproduce full-server multi-GiB retention.

Anonymous RSS, whole-allocation anonymous memory, file cache and GPU reservations are different measures. See [the memory breakdown](pilot-report.pdf#page=5). The optional Linux/glibc allocator setting applies before server Python startup; it was not enabled in the 0.0003 three-round case.

## Earlier baseline at 0.01

`job.py` completed three rounds of full-weight BF16 FedAvg with two clients on Meta Llama 3 70B in 3h 21m 35s. Each client took one SGD step per round. The server accepted all six updates, and the final checkpoint restored to 723 original tensors covering all 70,553,706,496 parameters. In each round, all 32,768 sampled output-projection values matched the calculated mean of the two client updates. Baseline source `bdf729a42` is retained in [validation-results.json](validation-results.json). The numerical record preserves the earlier learning-rate results.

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

On the same allocation-wide measure, the follow-up peaked about 0.7–1.0 GiB higher per round. In that run the server job's anonymous RSS peaked at 8.21, 10.34, and 11.56 GiB. Its first samples in rounds 2 and 3 were 8.19 and 10.65 GiB, close to the preceding peaks. The server parent stayed below 0.44 GiB. Most growth occurred during checkpoint distribution and client uploads. The allocator investigation above identifies a major contributor in the controlled protocol workload. Those traces covered three rounds; the new four-round traces above are separate and still cannot establish a lifetime memory bound. See the per-round memory evidence in the numerical record.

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

The three smaller rates lowered loss on every scored prompt. At 0.001 the local update increased loss before averaging. The 0.0003 and 0.0001 federations did not sustain the first-step improvement; their final losses are preserved above. The 0.00003 federation also finished worse than the base model. None of these unclipped rates established stable three-round 70B training.

The four trials ran concurrently on four NVIDIA GB300 GPUs, with one GPU per trial, and completed in 17m 48s. Each SGD step took about 9m 03s and peaked at 2.78 GB of GPU memory reserved. Process peak RSS ranged from 1.89 to 1.98 GiB, including scoring. These measurements cover this single-client experiment.

Run one trial with the same prepared index used by the federated job. Repeat with a new result filename for each learning rate. The script deletes its temporary updated weights after scoring and writes measurements to the result JSON.

```bash
python "$example/validate_learning_rate.py" \
  --model "$model" --index "$work/prepared/model.safetensors.index.json" \
  --workspace "$work" --learning-rate 0.00003 --device cuda \
  --expected-parameters 70553706496 --result "$work/trial-0.00003.json"
```

The scorer loads one transformer block at a time. The scoring batch contains the training prompt and two right-padded held-out prompts, with padding excluded from the loss. It was checked against Transformers on the generated BF16 fixture. The optimizer controls and single-step outcomes are retained above and in the JSON. Full numerical results are retained in the JSON evidence.
