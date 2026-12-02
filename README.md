# HW9 / Session 3 - Exact-score tie reranking on FAR-Trans

**Khamzat Yusupov**, Team **Borz95&Lek05** (team name carried forward from the supplied Session 1 report). Individual experimental continuation of the shared Session 1 question. This is a development study, not an official final-project benchmark or investment advice.

## Question and design

Does an actual open-weight LLM improve future-purchase nDCG@10 by changing only the order of assets with exactly equal CBF scores? Retain the four provided classical baselines, a deterministic tie control, the proposed LLM tie ranker and one history-removal ablation. Also execute the relevant provided whole-shortlist LLM Ranker and its unchanged initial candidate order on the same local checkpoint/runtime.

The original Session 1 pilot proposed this question but did not run an LLM. This work runs real inference. The planned Qwen2.5-7B was replaced with the smaller current-course-family Qwen3-1.7B, using a pinned public 4-bit MLX conversion for Apple silicon; this is a teaching adaptation, not a claim to reproduce the original paper or the course's CUDA results.

## Fixed protocol

- Official deterministic sample of 100 warm customers; select without consulting future purchases.
- Cutoff `2021-06-01` exclusive; labels through `2021-07-01` exclusive; repeats allowed.
- 767 assets with as-of metadata and a positive pre-cutoff close price; exclude reconstructed initial positions and exact duplicate transaction rows using the unchanged provided loader.
- Keep all 100 users. Primary nDCG@10 includes 89 empty-truth users as zero. Separately report the mean for the 11 nonempty-truth users.
- 50 fixed CBF candidates in unchanged initial order. Exact tied blocks of 2-10 assets intersecting the Top-10 are eligible only if the entire block is inside the Top-50. No block or user is chosen based on truth.
- Rule control: descending personal historical buy count, then descending global distinct-buyer count, then ascending ISIN.
- Proposed ranker: an exact permutation of local block indices. Assets outside eligible tied blocks stay fixed. All score sequences and candidate sets are asserted unchanged.
- Ablation: remove only the `user_history` payload, including counts and recent events. Keep block/asset data, global popularity, model, order and decoding fixed. Do not equate any performance difference with a pure personalization effect: invalid-output rates differ.
- Invalid outputs fall back to the same rule within the block. The provided whole-list Ranker follows its own provided policy: invalid lists fall back to the original CBF Top-10. No user is dropped, no generation is retried.

Full protocol hashes, users and inputs are retained locally under ignored `outputs/`; aggregate public evidence is under `evidence/`. Baseline, main-method and ablation official-starter rechecks use exactly the same `protocol_hash`.

## Actual inference

Model: `mlx-community/Qwen3-1.7B-4bit`, revision `3b1b1768f8f8cf8351c712464f906e86c2b8269e` (base family `Qwen/Qwen3-1.7B`, Apache 2.0). Quantization: 4 bits, group size 64. Greedy generation, temperature 0, seed 42, thinking disabled, fixed context budget 8192. Own tie prompts allow 128 new tokens; the provided Ranker keeps its original 512-token budget. No model training, external news or hosted model API is used.

Measured machine: Apple M3 Pro, 36 GiB unified memory, MLX Metal. Python 3.12.15, MLX 0.32.5, mlx-lm 0.32.2, transformers 5.25.0. All measured dependency pins are in `requirements-lock.txt`.

The local generator logs every complete prompt, raw output, token count, elapsed generation time and cache decision. Cache keys bind the prompt, exact model/settings and token budget. Equal requests within a run can reuse one actual generation. All output and customer-level files stay under ignored `outputs/`; they are not public repository contents.

## Reproduction on Apple silicon

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python src/bootstrap.py --download-model
PYTHONHASHSEED=0 .venv/bin/python course/project/far-trans/starter.py run \
  --data-dir data/FAR-Trans --output-dir outputs/baseline
PYTHONHASHSEED=0 .venv/bin/python src/experiment.py --prepare-only
PYTHONHASHSEED=0 .venv/bin/python src/experiment.py --stage all
PYTHONHASHSEED=0 .venv/bin/python src/verify.py
PYTHONHASHSEED=0 .venv/bin/python src/summarize.py
```

`bootstrap.py` restores byte-identical vendored MIT course files into the expected paths, then downloads the official CC BY 4.0 dataset and optionally the pinned model. It verifies all checksums. Raw data and model weights are not redistributed. The two official-starter response rechecks and the timed classical run are documented in the session export and evidence; `src/time_baseline.py` repeats the latter from scratch.

Use a fresh output directory for a fresh timing benchmark. A resumed run may reuse cached responses; it is not a new inference benchmark. The append-only response history must not be silently treated as a single pass after resumption.

## Verification and interpretation

- 58 supplied classical tests and 26 supplied LLM contract tests passed; the latter use fake generators and are explicitly not model experiments.
- Independent nDCG implementation, permutation/bool/duplicate rejection, temporal input checks, exact-score-sequence invariance and history-only ablation check are in `src/verify.py`.
- Completed model responses are also evaluated through the unchanged official starter. Full-precision metrics and aggregate coverage are in `evidence/results.json`.
- A label-aware best/worst ordering is used **only after prediction** to diagnose the metric's possible range; it is never a model input or an implemented deployable baseline.

There are 198 eligible blocks for 92 users, but only two users' nDCG can change under this restriction. The all-user oracle upper bound is 0.0202196634 versus original CBF 0.0201000117. The actual proposed method equals CBF's nDCG for every evaluated user. It beats the buy-count tie rule but provides no measured gain over the original CBF; popularity remains stronger. This does not establish that LLM ranking never helps elsewhere.

Ablation outputs have a much higher invalid-output/fallback rate. The measured result therefore combines ranking and schema-compliance effects, not a clean estimate of preference understanding. Exact input order is fixed here, so pretrained-knowledge leakage and position sensitivity remain limitations rather than measured effects. A public model trained after 2021 can recognize asset names even when all supplied rows are pre-cutoff; no strict historical-model simulation is claimed.

## Sources and assistance

Unchanged source: `dryjins/RecSys-LLMs`, commit `86df0e8e84b1f37eb092a47295014d717fe41f50`; MIT copyright notice retained under `vendor/LICENSE`. Public dataset: University of Glasgow FAR-Trans, DOI 10.5525/gla.researchdata.1658; archive hash matches the supplied Session 1 pilot. See `evidence/provenance.json` and `evidence/model_files.json`.

Primary references: Sanz-Cruzado, Droukas & McCreadie (2024), arXiv:2407.08692; Hou et al. (2024), arXiv:2305.08845v2; McSherry & Najork (2008), ECIR pp. 414-421. Qwen and MLX official model/runtime documentation are cited in the report. No claim is made to reproduce their published results.

Codex generated the code, ran model inference and checks, and drafted the report. Student-directed continuation, shared prior team material, personal verification and any unverified claims must be distinguished in the individual PDF; no team discussion or personal check is invented.
