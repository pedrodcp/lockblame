# lockblame: project guide

A release gate for LLM serving that names the change that broke it.

You give it a release that passed and a release that failed. It tells you which change caused the failure, including the case where two changes are each fine alone and only fail together. When the difference is inside the noise, it says so and blames nothing.

This guide is the starting point for the project: what it is, how it should work, what to build in which order, and what is still unknown. The words in capitals (Lock, Probe, Culprit...) are defined in [GLOSSARY.md](GLOSSARY.md).

The name was free on PyPI and had no GitHub repository on 2026-12-20.

## Why build it

`iac-lp` has a gate. It tests a new adapter against production and answers pass or fail. It has two weak points.

1. **It does not say why.** A release changes several things at once: the adapter, the system prompt, the chat template, the vLLM version, its flags. When the gate goes red, finding the bad change is manual work.
2. **It does not know its own noise.** vLLM at temperature 0 is not fully deterministic. `iac-lp` works around that with a fixed allowance (`MAX_DROP = 0.02`, 4 messages in 200). Nobody measured whether 0.02 is the right number.

The second point is worse than it looks. A [NeurIPS 2026 workshop poster](https://neurips.cc/virtual/2026/171257) ran the same request 24 times through vLLM's runtime LoRA path and got 24 different output hashes. The base model path gave 1. The runtime LoRA path is the one `iac-lp` serves through.

Finding which of many things released together broke a release is release engineering. This project does that work for a model serving stack.

## What it does

Four parts, each usable without the next.

### 1. The Lock

One file that records every Dimension of the serving stack by content hash. A sketch, with the values `iac-lp` runs today:

```yaml
# intent.lock
base_model:
  repo: Qwen/Qwen2.5-1.5B-Instruct
  revision: 989aa7980e4cf806f80c7fef2b1adb7bc71aa306
adapter:
  digest: sha256:...          # hash of the adapter files, not an MLflow version number
  source: s3://.../banking-intent/v3
system_prompt: sha256:...
chat_template: sha256:...
sampling:
  temperature: 0
  max_tokens: 16
engine:
  image: vllm/vllm-openai@sha256:...   # v0.34.0, pinned by digest
  dtype: half
  max_model_len: 4096
  gpu_memory_utilization: 0.45
  max_lora_rank: 16
eval_set: sha256:...
hardware:
  gpu: Tesla T4
```

`hardware` is recorded but is not a Dimension: lockblame cannot change it between Probes.

### 2. The Noise band

`lockblame noise intent.lock` runs the same Lock several times and records how much the results move when nothing changed: how many of the eval messages flip between right and wrong, and how far p95 latency moves. Everything after this is judged against that band.

### 3. The Verdict

`lockblame compare good.lock bad.lock` runs both and answers **pass**, **fail** or **within noise**. Quality is compared per message, paired: the same message, right under one Lock and wrong under the other. It never compares output strings, because the LoRA path makes those differ run to run.

### 4. The Culprit search

`lockblame find good.lock bad.lock` lists the Changes between the two Locks, then Probes mixes of them (delta debugging, the `ddmin` algorithm) until it has the smallest set that reproduces the Regression.

What the output should look like. The numbers here are made up to show the shape:

```
5 Changes between good.lock and bad.lock
  adapter          sha256:1f3a... -> sha256:9c0e...
  system_prompt    sha256:77b2... -> sha256:d41c...
  sampling.temperature        0 -> 0.7
  engine.image     ...@sha256:aa01... -> ...@sha256:5be9...
  engine.gpu_memory_utilization   0.45 -> 0.40

Noise band: 2 of 400 messages flip between identical runs

probe 1/9  all 5 Changes          0.871  fail
probe 2/9  adapter, system_prompt 0.962  pass
...
probe 9/9  adapter + temperature  0.874  fail

Culprit: adapter + sampling.temperature (Interaction)
  adapter alone       0.960  within noise
  temperature alone   0.957  within noise
  both                0.874  fail, 36 messages flipped
Cleared: system_prompt, engine.image, engine.gpu_memory_utilization
9 Probes, 2 restarts, 14 min
```

## Design rules

These came out of the review of this idea. Each one avoids a known trap.

- **Compare correctness per message, not text.** Outputs here are one label of at most 16 tokens, so "right or wrong" is stable where the raw text is not. This is why the task from `iac-lp` suits the project. It would not hold for free-form generation, and the README must say so.
- **Cheap Dimensions first.** Adapter, system prompt and sampling change through the API in seconds. The chat template can be cheap too: render it on the client and call `/v1/completions`. Engine image, dtype and flags need a pod restart. Order the search so restarts come last and happen as few times as possible.
- **Cache every Probe by Lock hash.** Five Changes give at most 30 mixed Locks between the Good Lock and the Bad Lock. A search should never measure the same one twice.
- **"Within noise" is a real answer.** A tool that always names a Culprit is wrong some of the time. False blames are counted and published.
- **Latency is measured one server at a time.** On a time-sliced T4 two vLLM pods share compute, so each one's latency reflects the other's load. Run the Good Lock, the Bad Lock, then the Good Lock again, never both at once.
- **lockblame owns its own vLLM release.** Terraform owns the `vllm` Helm release in `iac-lp` (`envs/k8s/gpu.tf`). A tool that changes that release fights Terraform. Probes run against a separate release that lockblame installs and removes.
- **Python.** About 70% of the eval code already exists in Python in `iac-lp`, and Python is what MLOps postings screen on.

## What comes from iac-lp

lockblame is a new repository. It uses the `iac-lp` cluster as its platform and takes this code as its start:

| From `iac-lp` | Used for |
|---|---|
| `mlops/lifecycle.py`: `predict`, `score`, `p95` | The core of a Probe |
| `mlops/common.py`: `messages`, `to_label`, `LABELS` | Building the prompt and reading the answer |
| `mlops/eval.jsonl`, `mlops/tools/make_data.py` | The eval set, and how to draw a bigger one |
| `train` with `fault=noisy-labels` | The first Seeded fault |
| `envs/k8s/charts/vllm` | The base for the probe release |

Three things in `iac-lp` have to change first, because a Lock is only as good as what its hashes point at:

1. **Adapters need durable storage.** MLflow keeps them on an `emptyDir`, so they are gone when the pod restarts, and retraining with the same seed is not guaranteed to give the same bytes. Put adapter files in S3 or an OCI registry. The apply role has no permission for that today.
2. **Model weights need a cache that survives a restart.** `hf-cache` is an `emptyDir`, so every vLLM restart downloads about 3 GB again. A restart Probe pays that each time.
3. **The eval set needs to grow.** With 200 messages, a paired test detects a 6-point drop about 85% of the time and a 2-point drop about 16% of the time (a simulation from the review, assuming 1% of answers flip from noise). Draw more held-out messages for the same 10 intents.

One limit to accept: a Probe needs a running cluster with a GPU, and the cluster is destroyed after each session. So lockblame runs by workflow dispatch against a live cluster. It cannot comment on every pull request by itself.

## Build plan

Six weeks at 8-10 hours a week. Each week ends with something that works by itself.

| Week | Build | Done when |
|---|---|---|
| 1 | Durable adapter storage and weight cache in `iac-lp`. `lockblame snapshot` writes a Lock from the live cluster. | Two snapshots of an unchanged cluster give the same Lock hash. A snapshot after a promotion differs in `adapter` only. |
| 2 | The Probe runner and the probe release. `lockblame noise`. | The Noise band for the current production Lock is measured and written down, for quality and for latency. |
| 3 | `lockblame compare` with the three Verdicts. `lockblame find` over cheap Dimensions. | The noisy-labels adapter is found as the Culprit among 3 cheap Changes. An unchanged pair gives "within noise". |
| 4 | Restart Dimensions, Probe ordering and the cache. | A Culprit in an engine flag is found with the fewest restarts the search allows. |
| 5 | The Seeded faults and the Scoreboard. The Interaction case. | The Scoreboard is filled from real runs: faults found, Probes used, False blames over 20 no-change runs. |
| 6 | README, a 2-3 minute recording, a write-up. | Someone who has never seen the project understands the demo without explanation. |

**If time runs short, cut in this order:** the engine image Dimension (keep flags), then the GitHub workflow wrapper (keep the CLI), then the stretch goal below. Do not cut the Noise band, the "within noise" Verdict or the Scoreboard. They are what makes this more than a script around `git bisect`.

### Stretch: a signed Verdict

Sign each Verdict with Sigstore, with the Lock hash as the subject, so a promotion can prove which gate run approved it. Two findings make this about a week of work:

- `mlops.yml` already has `id-token: write`, so the workflow can sign keyless with GitHub's OIDC token.
- There is an open proposal for an eval-result predicate in in-toto ([attestation PR #575](https://github.com/in-toto/attestation/pull/575)). Use or cite it instead of inventing a format.

This is the first thing to drop.

## Seeded faults

A Seeded fault must cause a drop the eval set can detect. Until the eval set grows, that means 5-6 points or more.

| Seeded fault | Dimension | Expected to show as |
|---|---|---|
| Adapter trained on 50% wrong labels (exists) | adapter | Quality |
| System prompt with one label removed from the list | system_prompt | Quality |
| `max_tokens` cut so long labels are truncated | sampling | Quality (invalid answers) |
| Temperature raised from 0 | sampling | Quality, small |
| Chat template that drops the system message | chat_template | Quality |
| Lower `gpu_memory_utilization` or a changed `max_model_len` | engine | Latency, or nothing |

Some of these may turn out to cause no Regression. That is a result too: the Scoreboard should show Changes that were correctly cleared.

### The Interaction case

This is the headline of the demo and the least certain part of the project. The review put the chance of it working without staging at about 65%.

The honest way to get one: take two Seeded faults at reduced strength, so each alone stays within the Noise band and both together cross it. Two candidates to try first:

- An adapter trained on lightly noisy labels (10-20%) with a raised temperature. A less confident adapter should be hurt more by sampling than a confident one.
- That same adapter with a shortened system prompt.

Neither is proven. Run the grid of pairs in week 5 and report what is found. **If no pair behaves this way, do not build one that only looks like it.** The fallback demo is a single Culprit among five Changes plus a "within noise" Verdict on a no-change pair, which is still a complete result.

## The demo

Ninety seconds, recorded from a real run.

1. Show a release with five Changes. Run the gate. It goes red.
2. Run `lockblame find good.lock bad.lock`. Speed up the Probes.
3. Show the Culprit and the cleared Changes.
4. Revert the Culprit in the Lock, run the gate again. Green.
5. End on the Scoreboard.

## The README to aim for

Same shape as `iac-lp`, so the two read as one body of work:

- What it is, in two sentences, and the demo recording.
- How it works: the Lock, the Noise band, the Verdict, the Culprit search.
- **What I measured:** the Noise band on the runtime LoRA path, compared with the base model path. This is the opening, because it is a finding about `iac-lp`'s own gate.
- **The Scoreboard.**
- What issues I ran into.
- Trade-offs I made on purpose, including: one task, short outputs, one T4, a small model, seeded faults instead of regressions from production.
- What it does not do.

## What exists already

Checked on 2026-12-20. Say this in the README before a reader finds it.

| Tool | What it does | What it does not |
|---|---|---|
| [sornaris](https://github.com/Sergiipis/sornaris) | Searches prompt and model changes for agent regressions on hosted APIs | One change at a time by design, no Interactions, no noise handling, no serving stack |
| [perfhound](https://github.com/LaithAlz/perfhound) | Noise-aware latency bisect over vLLM commits, with planted faults | Only vLLM commits, only latency |
| [inference-doctor](https://pypi.org/project/inference-doctor/) | A pass, fail or inconclusive verdict from repeated benchmark results | Does not start servers, run the benchmark or find a cause |
| [model-lockfile](https://github.com/itzzdev09/model-lockfile) | Pins Hugging Face revisions | Not the whole serving stack |

What was not found anywhere: a search across the Dimensions of a self-hosted serving stack that finds Interactions and can answer "within noise". perfhound was created on 2026-12-19, so other people are working near this. Avoid the phrase "multi-axis bisect", which is sornaris's own description.

## Not verified yet

Check these in the first two weeks. Each one can change the plan.

- **How long a vLLM restart takes on the T4** with a warm weight cache. The review guessed 2-4 minutes. It decides how many restart Dimensions are affordable.
- **How wide the Noise band really is** for a one-label answer. If labels almost never flip, the "24 outputs in 24 runs" finding matters less for this task than for free text. Report whichever is true.
- **Whether vLLM's batch-invariant mode is available.** The current docs say it needs GPU compute capability 8.0 or higher and the T4 is 7.5. That was read from the latest docs, not the v0.34.0 docs.
- **How noisy latency is** on a T4 that already runs at its 70 W power limit under load.
- **The poster's setup.** It is a single-author workshop poster. Its vLLM version, GPU and model were not checked against this stack. Reproduce it here before quoting it.

## What this project does not show

It is one project. Cover these elsewhere on the CV or say plainly that they are out of scope:

- GitOps and progressive delivery (Argo CD, canary rollout). Left out on purpose: on one time-sliced GPU a canary's latency cannot be told apart from the stable version's load.
- Pipeline orchestrators (Kubeflow, Airflow, Metaflow) and managed platforms (Databricks, SageMaker, Azure ML).
- Scale: more than one GPU, autoscaling, real traffic.
- Inference internals (batching, KV cache, CUDA). Roles at model labs screen on these whatever the project is.

## Cost

About $0.80 an hour while the cluster is up (one `g4dn.xlarge` in eu-north-1, EKS, the CPU nodes). The review estimated 45 GPU-hours for the whole build, so roughly $36, plus about 25 minutes lost to cluster bring-up in each session. These are estimates from third-party price lists, not from an AWS bill.

## First session

1. Create the repository and copy in this guide and the glossary.
2. In `iac-lp`: move adapter files to durable storage and give the vLLM pod a weight cache that survives a restart.
3. Write `lockblame snapshot` and take the first Lock of the running stack.
4. Time one vLLM restart with a warm cache. Write the number at the top of the "Not verified yet" list.
