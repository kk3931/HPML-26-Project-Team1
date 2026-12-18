# LRU KV-cache eviction on LongBench v2 (GCP T4)

Owner: Veronica Koval (vtk2106)

LRU evicts the cached token whose last *meaningful use* is oldest. A token counts
as used at step *t* when its attention weight that step is at least `1/t_keys`,
an even share over the keys the query could see. It is the naive recency policy
that Scissorhands, H2O and VASE are measured against.

## Best version: quick start

LRU plus **question-aware scoring**, with optional **span pooling** (both adapted
from SnapKV, Li et al. 2024). 120-prompt needle test, Qwen2.5-3B, fp16, T4, one
sweep (`results_vm/needle_t4_fixed-baseline/`), before cheaper tracking:

| setting | correct | J per correct answer |
|---|---|---|
| full cache | 120/120 | 1,781 |
| LRU 1/20, question scoring | 120/120 | 785 |
| LRU 1/20, question scoring + pooling | 119/120 | 791 |
| LRU 1/20, pooling only | 49/120 | 1,752 |

With cheaper tracking (`_newest_use` in `lru/model.py`: same evictions, about 3x less
tracking time at 1/2), question scoring + pooling (`results_vm/needle_t4_cheaper-tracking/`):

| setting | correct | J per correct answer |
|---|---|---|
| full cache | 120/120 | 1,792 |
| LRU 1/2 | 120/120 | 1,992 |
| LRU 1/5 | 119/120 | 1,271 |
| LRU 1/20 | 119/120 | 759 |

MATH-500, 100 problems, CUDA graphs, no pooling (`results_vm/math500_t4_cudagraph/`):

| setting | accuracy | J per correct answer | tokens/s |
|---|---|---|---|
| full cache | 79% | 1,608 | 27.3 |
| LRU 512 | 81% | 1,890 | 24.6 |
| LRU 256 | 70% | 2,340 | 25.1 |

Same with pooling (`results_vm/math500_t4_pool7-cudagraph/`). Accuracy is lower for LRU, so
leave `POOL` off for MATH-500:

| setting | accuracy | J per correct answer | tokens/s |
|---|---|---|---|
| full cache | 79% | 1,573 | 28.6 |
| LRU 512 | 74% | 1,931 | 25.7 |
| LRU 256 | 63% | 2,245 | 25.3 |

**Older result folders:** runs before Dec 16 did LRU tracking for every policy, so
their full-cache and `recent` energy is too high (needle full cache: 2,592 J, now
1,781 J). Accuracy is not affected. Do not compare that energy with the tables above.

- **Span pooling** (`--pool 7`): a token counts as recently used if any of its 3
  neighbours on each side was, so the tokens of one fact are kept or dropped together.
- **Question-aware scoring** (`--question_share 0.5`): the question (the prompt's
  tail after `</text>`) runs first in a short pass; at every prefill eviction,
  half the budget is kept for the tokens the question attends to most.

**1. Get the code and check it**

```bash
git fetch origin && git checkout vtk2106
uv sync
uv run pytest lru-kv/tests -q        # 55 passed, 1 skipped; CPU only, no downloads
```

**2. Run it on a GPU** (Linux, NVIDIA, must report power draw for Zeus; a T4 to
match our numbers)

```bash
cd lru-kv
LIMIT=10 DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 POLICIES="lru" RATIOS="20" \
  POOL=7 QSHARE=0.5 ./deploy/run_sweep.sh                  # smoke run, 10 prompts
DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 POLICIES="lru recent" RATIOS="2 5 20" \
  POOL=7 QSHARE=0.5 ./deploy/run_sweep.sh                  # full needle sweep
```

The sweep runs the full cache first as the reference. Or one setting directly:

```bash
uv run python eval_longbench_v2.py --data_file data/planted_v1.jsonl --mode generate \
  --policy lru --ratio 20 --keep_first 4 --pool 7 --question_share 0.5 \
  --out results/lru_r20_best.jsonl
```

Results go to `results/*_pool7_q0.5.jsonl` (leave out `POOL=7` for question scoring
alone); `./deploy/final_runs.sh` repeats both tables above (about 7 h). `uv run python summarize.py <file>`
prints accuracy and J per correct answer.

**3. Good to know**

- The question must come **after** the document: question scoring turns itself
  off with `QFIRST=1` / `--question_first`.
- Works on needle and LongBench v2 prompts (they have a `<text>` document). On
  MATH-500 only pooling applies.
- Use fp16 on a T4 (the default); it has no bfloat16.
- `CUDA_GRAPH=1` / `--cuda_graph` decodes from a captured CUDA graph on a
  fixed-size cache (single prompts; lru, recent or full cache). Same tokens as
  without it; it mainly speeds up long generations like MATH-500.
- Time on a T4: about 45 min for one setting at 1/20, about 7.5 h for the full
  7-setting needle sweep.
- On GCP, `deploy/` creates the VM, sets it up and runs the sweep; see
  "Run on the T4" below.

## What is implemented

| piece | where |
|---|---|
| per-head, per-layer budget `B`; evict down to `B` whenever the cache exceeds it | `lru/cache.py: maybe_evict` |
| last-use tracking, updated online from the attention weights | `lru/model.py: _attend` |
| LRU scoring, with position breaking ties between equal last-use steps | `lru/cache.py: _scores` |
| reference policies `recent` (keep the newest B) and `random` | same |
| `keep_first` to protect attention sinks | `lru/cache.py: _evict` |
| chunked prefill, so peak KV stays near `B + chunk` | `lru/model.py: generate` |
| GQA: query heads in a group vote on their shared KV head | `lru/model.py: _attend` |
| Zeus energy per answer, split into prefill and decode | `lru/energy.py` |

Recency protects itself: a freshly arrived token's last use is its own position,
which is the newest value in the cache, so LRU never needs a separate
"protect the last r tokens" rule the way Scissorhands does.

The forward pass in `lru/model.py` is written by hand against the standard module
layout (`embed_tokens`, `layers[i].self_attn.{q,k,v,o}_proj`, norms, `mlp`,
`rotary_emb`). It does not touch HuggingFace's `Cache` or mask internals, which
change between releases. Tested against HF logits on Qwen2, Qwen3 and Llama.
Sliding-window models are rejected.

## Metrics

Alongside accuracy and energy, each row records two LRU-specific numbers:

- **`mean_staleness`**: steps since last use, averaged over evicted tokens. High
  means the policy is evicting things it is confident about.
- **`never_used_share`**: share of evicted tokens that were never attended to
  above threshold after they arrived. These are the free wins; if this is near 1
  the cache was holding mostly dead weight.

`kept_by_position` shows what share of each tenth of the sequence survived, which
is how you see whether LRU is quietly turning into a sliding window.

`summarize.py` reports **J/correct**, total joules divided by correct answers.
That is the project's headline metric, and it is the one that can move the
opposite way from joules per token.

## Setup

The repo's top-level `pyproject.toml` and `uv.lock` are shared. This folder has
no project of its own; uv finds them by walking up.

```bash
uv sync
uv run pytest lru-kv/tests -q        # CPU, tiny random models, no downloads
```

Two shared-file changes are needed, so coordinate them with the team:

1. `testpaths` in `pyproject.toml` must include `lru-kv/tests`.
2. The dependencies need `transformers`, `datasets` and `accelerate`, and `vllm`
   needs the marker `; sys_platform == 'linux'` or `uv sync` fails on Windows.
   Daniel's branch already has all of this.

## Run on the T4

```bash
PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_create_vm.sh     # SPOT=1 for cheaper
PROJECT=my-proj ZONE=us-central1-a ./deploy/gcp_push_and_setup.sh
gcloud compute ssh lru-t4 --zone us-central1-a
# on the VM:
cd ~/hpml/lru-kv
LIMIT=10 ./deploy/run_sweep.sh                      # smoke run first
tmux new -s sweep './deploy/run_sweep.sh'           # full sweep, Ctrl-b d to detach
```

`vm_setup.sh` stops immediately if `nvidia-smi` reports no `power.draw`, because
Zeus cannot measure energy on such an instance and everything downstream would be
meaningless. It then runs `uv sync --frozen` (fails rather than re-resolving if the
lock is stale, so your VM matches everyone else's), the CPU tests, and
`deploy/check_gpu.py`, which confirms energy readings rise under load and that the
forward pass still matches HuggingFace in fp16 on the GPU.

Limited runs write their own `_limN` files so a smoke run can never be mistaken
for part of a real sweep. Reruns resume: finished questions are skipped, so a
reclaimed Spot VM costs only the question in flight.

## Planted facts: the benchmark that can actually see eviction

LongBench v2 cannot judge eviction at this model size. Our closed-book control
scored 7/20, identical to full context, and Daniel confirmed it on all 503
questions for both Qwen2.5-3B at 32k and Qwen2.5-7B-1M at 64k: both score 30.8%,
and removing the document costs 1.4 and 3.4 points, neither significant. A policy
can only lose a few points if the whole document is worth a few points.

So the real experiment runs on planted facts: a made-up fact hidden at a known
depth in a long document, asked with four options. 120 prompts, 4 haystack sizes
x 6 depths x 5 needles. The full cache answers 120/120 and closed book about 24%,
so any loss from eviction is visible.

```bash
uv run python make_planted.py --out data/planted_v1.jsonl
```

`make_planted.py` is copied unchanged from `scissorhands-kv` so both arms score
identical prompts, which is what makes paired tests across policies valid. The
same seed and tokenizer always give the same file; check the printed sha256
matches Daniel's.

**Run it:**

```bash
DATA_FILE=data/planted_v1.jsonl KEEP_FIRST=4 CLOSED_BOOK=1 \
POLICIES="lru recent random" RATIOS="2 3 5 20" \
tmux new -s sweep './deploy/run_sweep.sh'
```

Three things must match Daniel's setup or the comparison is void:

- **`KEEP_FIRST=4`.** Without it, recent and random evict the attention sinks at
  the start of the prompt and collapse to answering "A" 64 to 91 times out of 120.
  Daniel measured random gaining 16 to 18 points from this flag alone. Our earlier
  LongBench runs used 0, so they are not comparable to anything of his.
- **`MAX_LEN=32000`**, the default. The planted prompts are built for it.
- **The same `planted_v1.jsonl`.**

**Gate before interpreting anything:** full cache near 120/120 and closed book
near 24%. If not, something is wrong with the setup.

**Reading the output.** `summarize.py` prints a second table for planted runs
splitting accuracy into early needles (0-80% depth) and end needles (100%). Only
the early ones test the policy: a needle at 100% depth sits in the last prefill
chunk, which is attended to whole before anything in it is evicted, so it
survives any budget. Daniel sees 19-20 of 20 end needles even at a 1800x setting.

**What to expect.** On planted facts, Scissorhands uses *more* energy per correct
answer than the full cache at every ratio, 39% more at 2x and 82% at 5x: energy
saved per question is real, but the share of answers lost is larger. The open
question for this arm is whether LRU behaves the same way, and whether recency of
use holds needles better than recency of arrival.

**Throttling.** The T4 throttles, and its clock varied 868 to 1,280 MHz across
Daniel's runs at the same 66 W. Energy differences up to about 20% between
separately-run configs can be clock noise alone. Record it or say so.

## Single runs

```bash
uv run python eval_longbench_v2.py --budget none --out results/full.jsonl
uv run python eval_longbench_v2.py --ratio 4 --out results/lru_r4.jsonl
uv run python eval_longbench_v2.py --ratio 4 --policy recent --out results/recent_r4.jsonl
uv run python summarize.py results/*.jsonl
```

`--budget none` is the full cache and the reference for everything else.
`--budget 4096` fixes tokens per KV head per layer. `--ratio 4` sets
`B = ceil(prompt_len / 4)` per question, which is what the compression papers plot.

## Flags worth knowing

| flag | why |
|---|---|
| `--policy recent` | keep the last B. If LRU cannot beat this, recency is all the signal there is |
| `--policy random` | the floor. LRU should sit above it |
| `--keep_first 4` | protect attention sinks. Worth an ablation; it often matters more than the policy |
| `--closed_book` | drop the document. If accuracy barely falls, the benchmark cannot judge eviction on this model |
| `--mode choice` | force `The correct answer is (` and take the argmax over A/B/C/D. No decode loop, no unparseable answers, roughly 2x faster. `generate` is comparable with the leaderboard |
| `--score_chunk` | queries per attention block. Lower it if prefill runs out of memory |
| `--prefill_chunk` | peak KV is about `B + chunk`. Smaller costs more passes |

## T4 notes

- **fp16, not bf16.** Turing has no fast bfloat16. `check_gpu.py` prints the
  compute capability so you can confirm.
- **Qwen2.5-3B-Instruct** is the default: 32k context, about 6 GB in fp16, not gated.
- **`--max_len 32000`** matches that model's window. LongBench v2 contexts run from
  8k to 2M words, so most get middle-truncated, which is what the official harness does.
- Attention is computed manually rather than through SDPA, because the weights are
  what the last-use tracking reads. That costs memory, bounded by `--score_chunk`,
  and it is included in the energy totals, which is what you want for a fair comparison.

## One thing to check on a real model

The "used" test is `attention >= 1/t`. On a trained model attention is peaked, so
this separates tokens cleanly. On a randomly initialised model attention is nearly
uniform and almost everything looks used. If `never_used_share` comes back near
zero on the real model too, the threshold is not discriminating and is worth
making a flag.

## Expectations

LRU should land between `random` and Scissorhands. If it beats Scissorhands,
suspect a bug before celebrating. LongBench v2 is hard: humans score 53.7% and the
best direct-answer models around 50%, so a 3B model will sit near the 25% chance
level. Compare against the `full` run of the *same* model at the *same* `max_len`,
never against the leaderboard.
