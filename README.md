<h1 align="center">DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks</h1>

<p align="center">
  <img src=".github/hero.webp" alt="DeepSeek-V4.1-Flash-1214 EXL3 on 2x DGX Sparks" width="100%" />
</p>

<p align="center">
  <sub>by <a href="https://x.com/MiaAI_lab">Mia's AI Lab</a></sub>
  <br><br>
  <a href="https://github.com/sponsors/MiaAI-Lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Sponsor%20me%20on%20GitHub-181717?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="Sponsor me on GitHub" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
  <a href="https://x.com/MiaAI_lab" target="_blank" rel="noopener noreferrer" style="display:inline-block;margin:0 8px;vertical-align:middle;"><img src="https://img.shields.io/badge/Follow%20me%20on%20X-000000?style=for-the-badge&logo=x&logoColor=white" alt="Follow Mia on X" height="28" style="height:28px;width:auto;vertical-align:middle;border:0;" /></a>
</p>

Serve **DeepSeek-V4.1-Flash** (`EXL3 1.7.1`, `mul1` codebook, `2.92 bpw`) on two NVIDIA DGX Sparks (GB10 `sm_121`, 128 GB unified memory each, linked via dual-rail 200 GbE ConnectX-7 RoCEv2) through an OpenAI-compatible API, using upstream [TensorFold](https://github.com/ashhart/TensorFold) (`dsv41-serve`) with GB10/TP2 optimization patches (`zig/patches-upstream/0001`–`0093` plus local `0900`).

- **API:** OpenAI-compatible & Anthropic Messages at `http://<head>:8888/v1` (thinking on/off, tool calling, OpenAI `prediction` copy-drafting, 1214 `tokenize_prompt` control-token boundaries, **vision up to 50 images + video (`video_url`)**, DSpark speculative decoding).
- **Engine:** Upstream [ashhart/TensorFold](https://github.com/ashhart/TensorFold) (`83b5b7f1`, Zig 0.17.0, `sm_121`) + 96 CUDA/Zig patches (`zig/patches-upstream/0001`–`0093`, upstream v1.4.2's 92 with no `0089`, plus this copy's own `0900`–`0903`, kept outside upstream's numbering: `0900` plain rows, and `0901`–`0903` = open upstream PRs #243, #241 and #230 until upstream merges them), TP=2 (one rank per Spark) + GPU vision/video sidecar (`dsv41-vision` on rank 0).
- **Total KV Cache:** **1,572,864 tokens (1.5M) shared FP8 MLA KV pool** (`fp8_bf16`, `1,790 B/token`, `2.62 GiB/rank`, replicated `KV_SPLIT=0`) with **1,048,576 tokens (1M) native max context per stream** across up to **4 concurrent streams** (`PARALLEL=4`), leaving `~5.2-6.3 GiB` free RAM per Spark after load (the v1.4.1 range; this pair measured 4.3-4.5 GiB with the 2.0M pool, so about +0.9 GiB per Spark here).
- **Versions:** `main` / tag `v1214` serves **DeepSeek-V4.1-Flash-1214** (`mul1` EXL3); for the older **1017** checkpoint (`mcg` EXL3), use `git checkout v1017` (or branch `1017`).
- **One command:** `./start.sh` prepares and starts both ranks; `./stop.sh` stops both cleanly.

---

## Performance

Measured on 2× NVIDIA DGX Spark (`spark5` + `spark6`, dual-rail 200 GbE RoCEv2, `EXPERT_TOPP=0.85`, DSpark drafts on, strictly 100% unbiased sampling):

### Decode — SparkDash Prose (`temp 0.7`, thinking on, `top_k 20`)

| Concurrency | Aggregate (tok/s) | Per-Stream (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **×1** | **64.5** | **64.5** | `270 ms` |
| **×2** | **91.8** | **47.6** | `423 ms` |
| **×3** | **102.7** | **37.5** | `562 ms` |
| **×4** | **117.9** | **31.4** | `684 ms` |

### Prefill — SparkDash (2K → 256K)

| Context | Prompt Tokens | Prefill (tok/s) | TTFT |
| --- | ---: | ---: | ---: |
| **2K** | `2,068` | **3,010.2** | `911 ms` |
| **4K** | `4,114` | **2,734.2** | `1.73 s` |
| **8K** | `8,208` | **2,920.1** | `3.03 s` |
| **16K** | `16,402` | **3,021.9** | `5.65 s` |
| **32K** | `32,788` | **3,016.1** | `11.09 s` |
| **64K** | `65,554` | **2,915.1** | `22.71 s` |
| **128K** | `131,090` | **2,712.9** | `48.55 s` |
| **256K** | `262,160` | **2,375.6** | `110.58 s` |

### Decode — Non-Greedy Prose (`T=1.0`, thinking on) & Additional Workloads

| Benchmark | Result | Notes |
| --- | ---: | --- |
| **Prose `T=1.0` (`top_p=1.0 / 0.95`, C=1..4)** | **60.4 / 82.9 / 98.9 / 112.6 tok/s** | up to **65.5 tok/s** C=1, **115.1 tok/s** C=4 |
| **Code `T=1.0 / T=0.7` (`top_p=0.95`, C=1)** | **86–93 tok/s** | up to **99.0 tok/s** peak |
| **OpenAI `prediction` Copy-Drafting (`T=0`, C=1)** | **196.4 tok/s** | **2.07×** speedup vs `95.0 tok/s` off (0 diffs; `COPY_DRAFTER=1`, `COPY_FIRST=1`, `PREDICTION=1`) |
| **`tools/bench.py` Decode C=1 / Multi C=4 (`T=0`)** | **55.9 / 119.3 tok/s** | **124.7 tok/s** peak C=4 |
| **Structured `T=0` (C=1)** | **131.6 tok/s** | exact greedy SHA parity |
| **Needle-in-a-Haystack (8K / 32K / 128K)** | **3/3 PASS** | `2,621–2,745 tok/s` prefill |

---

## Requirements

- **Two DGX Sparks** (GB10, 128 GB unified memory each): ~99 GiB EXL3 weights + ~4.4 GiB FP8 KV pool per Spark (~6.2 GiB free RAM after load).
- **Matched GPU clocks** on both Sparks (`nvidia-smi -lgc 0,2200`).
- **Direct ConnectX-7 QSFP link** with IPv4 addresses on both PCIe twin interfaces (dual-rail RoCEv2, GID 3).
- **Key-based SSH** from head (`spark5`) to worker (`spark6`), Docker with NVIDIA Container Toolkit on both, and local NVMe storage for weights + packed Engram shards on both Sparks.
- **Disk and downloads:** ~390 GiB downloaded to the head — the EXL3 checkpoint (`198 GiB`, kept in full on **both** Sparks; each rank loads ~99 GiB of it) and Engram shards 47 & 48 (`~189 GiB`, head only). Packing adds ~94 GiB per Spark, and the head briefly stages the worker's ~94 GiB pack as well, so allow ~600 GiB free on the head and ~300 GiB on the worker.
- **Hugging Face CLI** (`hf`) on the head: `pip install -U huggingface_hub` (in a virtualenv where the system Python is externally managed).

---

## Quick Start

```bash
git clone https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks.git
cd DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks
cp scripts/local.sh.example scripts/local.sh
# Edit scripts/local.sh: set WORKER, FABRIC_PEER (and MODEL_DIR / WORKER_MODEL_DIR if the checkpoint lives elsewhere)
./scripts/prepare.sh   # builds Docker image (0001-0093 + 0900-0903), downloads the EXL3 checkpoint into MODEL_DIR if it is not there yet
                       # (MODEL_ID, ~198 GiB, resumes) and syncs it to the worker, downloads (~189 GiB) and packs Engram,
                       # generates sm_121 AOT assets
./start.sh             # launches rank 1 on worker, rank 0 on head, runs smoke test
```

Common operations:

```bash
./start.sh restart                                 # restart both ranks
./stop.sh                                          # stop both ranks and free GPU memory
docker logs -f dsv41-1017-exl3-tf                  # rank 0 logs
ssh <worker> docker logs -f dsv41-1017-exl3-tf     # rank 1 logs
python3 tools/bench.py --suite decode,multi --streams 4
python3 tools/vision_order.py                       # optional, requires vision and eight images per request
```

For an optional check of sampled output on an isolated server, run `python3 -I tools/concurrent_check.py --streams 4 --reps 2`. Each round sends identical requests together. Repeat with `--distinct`, `--stream`, or `--tool --thinking --tokens 512`. The tool call is checked locally and never executed. Compare the same inputs with the default `KV_SPLIT=0` when investigating [#173](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/173) or [#210](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/210). The check counts leaked sentence markers even on a normal stop. A clean run cannot rule out intermittent failures.

The optional order check sends 22 requests one at a time to the running server. It compares six single-color
controls with two sets of eight rotated galleries, including repeated colors. Use `--url`, `--model` and
`--api-key-file` as needed. No external images or downloads are involved. Each line is JSON. The summary
counts exact mappings by group and how often every slot names the first card's color. Exit status 0 means
all checks passed, 1 means at least one answer failed, and 2 signals a request error. An incorrect order
does not identify which part of the vision path caused it.

---

## Main Settings

Settings load in order: environment → `scripts/local.sh` → `.env` → defaults in [`scripts/config.sh`](scripts/config.sh).

| Setting | Default | Description |
| --- | --- | --- |
| `WORKER`, `FABRIC_PEER` | *(set in `local.sh`)* | Worker SSH target and ConnectX-7 IPv4 address |
| `MODEL_DIR`, `WORKER_MODEL_DIR` | `~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` | Local EXL3 `mul1` checkpoint directory on each Spark |
| `MODEL_ID`, `MODEL_REVISION` | `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`, `8aa45ea4` | What `prepare.sh` downloads into `MODEL_DIR` when it is missing or incomplete (`MODEL_ID=` turns the download off) |
| `CONTEXT` | `1048576` | Max context window per stream (**native 1M**) |
| `POOL_TOKENS` | `1572864` | **Total shared FP8 MLA KV pool (1.5M tokens**, `1,790 B/token`, `2.62 GiB/rank`, `KV_SPLIT=0`); upstream's v1.4.1 default, `~0.88 GiB/rank` less than 2.0M and still one full 1M context. `POOL_TOKENS=2097152` in `scripts/local.sh` and a restart go back |
| `PARALLEL` | `4` | Concurrent streams sharing the 1.5M KV pool (`PARALLEL=1` turns `DRAFT_CHAIN` off, which needs several slots) |
| `SESSIONS`, `SESSION_SLOTS` | `1`, `1` | Prefix KV caching across all `PARALLEL` live slots (`TF_DSV41_SESSION_SLOTS=1`, `256 MiB` RAM + `64 GiB` NVMe `/sessions`). Without `SESSION_SLOTS=1` the engine turns the prompt cache off whenever `PARALLEL` > 1 and every turn re-prefills its whole prompt. Requests with pictures are cached too: rows are keyed by the pictures' content, so a later turn with the same pictures at the same place resumes past them and a different picture never matches (`0088`, PR #189; `0076` resumed only the text before the first picture). With `KV_SPLIT=1` and drafts on, `SharedFeedbackLost` round failures were reported more often with sessions on ([#163](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/163)); `SESSION_SLOTS=0` turns them off |
| `SESSION_MARKS` | `1` | Up to two more prompt snapshots per request (`TF_DSV41_SESSION_MARKS`, `0090`-`0092`, PR #214, #177, #168): at the system block and at a rewind point 1,024 rows before the prompt end, both on the 16-row grid. A different question after the same long system prompt then resumes from a mark; with one snapshot (the last 16-row point before the prompt end) it resumed only when that point fell before the divergence, which looked like a ~30K-token limit. `0091` carries the marks into v1.4's prefill-pieces path and `0092` makes them safe on picture prompts (no cut falls inside an image), so picture prompts take marks too. Up to three snapshots per prompt fill the `64 GiB` NVMe tier sooner (least recently used files are deleted over budget). `0` keeps one snapshot |
| `SESSION_RESIDENT_GIB` | unset | Optional limit in GiB on idle session state kept resident in the shared KV pool, passed to both ranks only when set (`TF_DSV41_SESSION_RESIDENT_GIB`; engine default unlimited, `0` keeps none idle). Both ranks must agree (the engine refuses at boot otherwise). A lower limit leaves more pool for new prompts but can mean more session restores (PR #182) |
| `VISION`, `VISION_ON_WORKER`, `VISION_MAX_IMAGES`, `VISION_WAIT` | `1`, `0`, `50`, `300` | GPU vision/video sidecar (`dsv41-vision`, up to 50 images/video frames, 40K visual tokens; set `VISION_ON_WORKER=1` to run on the worker over CX7 and balance head/worker RAM). `start.sh` waits up to `VISION_WAIT` seconds for it to listen |
| `VISION_MALLOC_TUNING` | `0` | `1` passes `MALLOC_ARENA_MAX=2`, `MALLOC_MMAP_THRESHOLD_=131072` and `MALLOC_TRIM_THRESHOLD_=131072` to the vision sidecar only (the ranks keep glibc's defaults), so it keeps less freed host memory, at the cost of more allocator system calls. Opt-in, for a pair whose available memory drops after the first pictures: compare `MemAvailable` on both Sparks and the `anon` line of the sidecar container's `/sys/fs/cgroup/memory.stat` with and without it, and response times. `DRY_RUN=1 ./start.sh restart` shows the settings; `./start.sh restart` applies or removes them (PR #201) |
| `IMAGES_MODE`, `OWN_PREFILL` | `native`, `1` | Native CUDA image prefill masks Engram and uses the visual router bias (0081). Rebuild both ranks together. For text-only serving with `OWN_PREFILL=0`, set `VISION=0 IMAGES_MODE=0`. |
| `PREFILL_PIECES`, `PREFILL_DECODE_ROWS`, `SSE_PACE` | `1`, `512`, `1` | v1.4's prefill/decode fairness and SSE pacing: `0077` keeps full 2,048-row prefill chunks when idle and caps prefill pieces to `PREFILL_DECODE_ROWS` rows while decoders are active, and yields a decode round between back-to-back prompt admissions; `0078` enables `TCP_NODELAY`, cancels engine work on client disconnect and paces SSE (`TF_SSE_PACE`). Both are on by default; `PREFILL_PIECES=0` or `SSE_PACE=0` in `scripts/local.sh` turn them off |
| `SPARK_ATTIC`, `SPARK_ATTIC_MIB` | `auto`, `auto` | Optional [spark-attic](https://github.com/bertholomus/spark-attic) GB10 display carveout (`auto` borrows unused display memory per rank whenever `atticd` is ready; `1` requires it on both ranks; `0` disables it). Without `atticd` each rank's probe returns `missing` and nothing is mounted or changed |
| `KV_SPLIT` | `0` | Replicated compressed MLA KV (`0` eliminates 8 KV exchanges/round) |
| `DRAFTS` | `1` | DSpark speculative decoding (`DSPARK_WIDTH=5`, `DSPARK_NARROW=3`, `DS_COMPACT=1`, `MARKOV_FP8=1`) |
| `COPY_DRAFTER`, `COPY_FIRST`, `PREDICTION` | `1`, `1`, `1` | Priced suffix copy-drafting, DSpark skip on copy hits, and OpenAI `prediction` support (`PREDICTION_MAX=65536`) |
| `EXPERT_TOPP` | `0.85` | MoE top-p expert pruning |
| `PF_DENSE_FP8` | `1` | Native `sm_121` FP8 Tensor Core (`QMMA.16832`) EXL3 `mul1` prefill |
| `THINKING`, `REASONING_EFFORT` | `1`, `high` | Default reasoning mode (`low`, `medium`, `high`, `xhigh` or `max`) |
| `LOOP_GUARD` | `0` | `1` adds the engine's `--loop-guard` to the serve command: it closes an open think block that repeats itself verbatim. Off, the serve command and replies are unchanged. Use it where extra `./start.sh` arguments cannot be given (`scripts/local.sh`, systemd) (PR #184) |
| `FLOOR_GIB`, `FLOOR_HARD_GIB`, `SERVE_DIP_GIB`, `MEMGUARD_GIB` | `3.5` / `2.0` / `2.0` / `2.0` | Memory admission floors, serve-dip reserve (`4.0 GiB` post-boot required), and `memguard` watchdog |
| `GRAPH_FLOOR_GIB`, `GRAPHS_MAX` | unset | Optional CUDA-graph memory limits, passed to both ranks only when set (`TF_DSV41_GRAPH_FLOOR_GIB`, `TF_DSV41_GRAPHS_MAX`; engine default 48 graphs). A pair short on headroom reported `GRAPH_FLOOR_GIB=3.5 GRAPHS_MAX=24` working (#158). |
| `PROGRAMS_MAX` | unset | Host programs kept per cache (row and decode) on each rank, passed to both ranks only when set (`TF_DSV41_PROGRAMS_MAX`). Engine default: the larger of 128 and twice `GRAPHS_MAX` (128 at the default 48); the least recently used programs are freed when a cache is full (`0080`, PR #215). `0` keeps every program, as before; a lower limit means more rebuilds |
| `HOST`, `PORT`, `SERVED_NAME` | `0.0.0.0`, `8888`, `DeepSeek-V4.1-Flash-1214` | API bind address and served model name |

## Anthropic Messages API

`POST /v1/messages` accepts Anthropic Messages requests (streamed or not) alongside the OpenAI chat route. Send the key in `x-api-key` or `Authorization: Bearer`.

`thinking` and `output_config.effort` map to the engine's reasoning controls:

- `thinking.type: "disabled"` turns thinking off. If `thinking` is omitted on the Anthropic route, it is treated as `disabled`.
- `thinking.type: "enabled"` turns thinking on. `budget_tokens` is optional: when given it must be a positive integer strictly less than `max_tokens`, otherwise the request is refused with `thinking.budget_tokens must be positive and less than max_tokens`; when omitted or `null` the server default applies, as on the OpenAI route.
- `thinking.type: "adaptive"` turns thinking on without a fixed budget (`budget_tokens` is ignored). Use it when the client lowers `max_tokens` as the prompt grows, as Claude Code and ZCode do: with `enabled`, a fixed `budget_tokens` becomes invalid once the client shrinks `max_tokens` to that value or below.
- `output_config.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) sets `reasoning_effort`; it applies with thinking enabled.

Example:

```json
{
  "model": "DeepSeek-V4.1-Flash-1214",
  "max_tokens": 16384,
  "thinking": { "type": "adaptive" },
  "output_config": { "effort": "high" },
  "messages": [{ "role": "user", "content": "Hello" }]
}
```

---

## Troubleshooting

- **`prepare.sh`: `MODEL_DIR ... does not hold a complete checkpoint`** — `prepare.sh` downloads `MODEL_ID` into `MODEL_DIR` itself (~198 GiB, resumes), so this means the download is off (`MODEL_ID=`), the `hf` CLI is missing, or the disk is short. Point `MODEL_DIR` at a checkpoint you already have, or fix the cause and re-run `./scripts/prepare.sh`; finished steps are skipped.
- **Engram download: `PermissionError` under `~/.cache/huggingface/hub/.locks`** — an earlier container wrote that cache as root. Set `HF_CACHE` in `scripts/local.sh` to a directory you own (for example `HF_CACHE=$HOME/.cache/dsv41-hf`) and re-run `./scripts/prepare.sh`.
- **Image build: `patch does not apply` on `0001-float-linear-engram-wkv.patch`** — the patch files have Windows (CRLF) line endings, usually from a clone made on Windows with `core.autocrlf=true` and copied over. Clone on the Spark itself, or run `sed -i 's/\r$//' zig/patches-upstream/*.patch` and re-run `./scripts/prepare.sh`.
- **`start.sh`: `PoolDoesNotFit` after the weights load** — each rank checks `MemAvailable - pool - measured boot growth - SERVE_DIP_GIB >= FLOOR_HARD_GIB` and both ranks exit (code 70) when either fails; the failing rank's `error: kv:` line shows the numbers. The defaults are already the lower floors (`FLOOR_GIB=3.5`, `FLOOR_HARD_GIB=2.0`, `SERVE_DIP_GIB=2.0`); a `scripts/local.sh` with higher values (the older `4`/`5` or `2.5`) needs more room. First stop anything else holding memory on either Spark (another model server, also one with a Docker restart policy, or a desktop session on the head). If it still does not fit, set `VISION_ON_WORKER=1` (the vision sidecar costs the head ~1.8 GiB) or lower `POOL_TOKENS` (halving it frees ~1.75 GiB a rank). Boot growth varies by about a GiB between launches, so treat the "largest that does" hint as approximate.
- **Every request logs `cached=0`; rank 0 says `sessions: off with 4 live slots`** — `SESSION_SLOTS` is `0` (or a `scripts/local.sh` sets it so). Leave it at the default `1`.
- **`start.sh`: the vision sidecar does not come up in time** — the first start loads the ViT from disk; raise `VISION_WAIT` (seconds, default `300`).
- **RoCE: the smoke request fails with `PoolExhausted` (`operation 7 failed`) on some pairs** — this happened when one Spark finished loading the weights more than 120 s after the other (for example a cold page cache on one side) ([#158](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/158)): the boot-time RoCE collectives timed out and left the transport broken (`draft full: disabled` in the log). `0083` (PR #200) makes both ranks wait for each other before those collectives, and a broken transport now fails with `PeerFailed` instead of `PoolExhausted`; `0084` (PR #180) bounds full RoCE send-ring waits. If it still happens, `COMM_BACKEND=nccl` or `DRAFTS=0` serve meanwhile (both give up the drafts' decode gain).
- **`MemAvailable` falls over hours and stays low after the CUDA graph cache shrinks** — builds before `0080` (PR #215) kept every host program (about 4-6 MB each, one per row count and context bucket) after its graph was evicted. With `0080` each cache keeps at most `PROGRAMS_MAX` programs; to keep fewer, lower `PROGRAMS_MAX` in `scripts/local.sh` and restart (programs are rebuilt more often). Related: [#193](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/193).

---

## Upgrading from the 1017 recipe

This is a separate repository: the 1017 checkout and its downloads stay as they are, so you can go back.

1. **Stop the 1017 server first**, from the 1017 checkout: `./stop.sh`. Both recipes name their container `dsv41-1017-exl3-tf` and listen on port `8888`.
2. **Start from a fresh `scripts/local.sh.example`**, not a copy of the 1017 `local.sh`. Carry over only your setup's own values: `WORKER`, `FABRIC_PEER`, `NFS_SERVER`, `HF_CACHE`, `HF_TOKEN`, `PORT`, `API_KEY`. Leave out the 1017-only settings: `MODEL_ID` / `MODEL_REVISION` (the 1017 checkpoint), `HEAD_ENGRAM_DIR` / `WORKER_ENGRAM_DIR` / `WORKER_CACHE_DIR` (1017's tables and rank cache), `ABLIT`, `EAQ_V1_1`, and `SPILL_*` / `KV_SHARD*` / `POOL` (this recipe sizes its pool with `POOL_TOKENS`). `prepare.sh` and `start.sh` refuse the ones that would load the wrong files and warn about the rest.
3. **`./scripts/prepare.sh`** builds the 1214 image and downloads the 1214 checkpoint (~198 GiB) and Engram tables (~189 GiB): check the disk budget under [Requirements](#requirements) first.
4. **`./start.sh`**.

`ABLIT=1` is not read here: the 1017 overlay was made for the 1017 weights, and this recipe serves `MODEL_DIR` as it is. A community-built 1214 overlay and the toolkit that applies it to the checkpoint are linked in [#159](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/issues/159) (not verified by this recipe). Once 1214 serves and you do not want to go back, the 1017 downloads under `HF_CACHE/hub` (its checkpoint and `deepseek-ai/DeepSeek-V4.1-Flash-1017`) and its `tensorfold-dsv41:exl3-tp2-*` image can be removed to reclaim disk.

---

## Repository Layout

```text
start.sh, stop.sh            start and stop both TP2 ranks
scripts/config.sh            all settings and defaults
scripts/nodes.sh             SSH worker helpers, CX7 dual-rail RoCE detection
scripts/prepare.sh           Docker build, weight sync, Engram packing, sm_121 AOT assets
scripts/generate_assets.sh   engram-token-map.bin, rope.bin, and Triton AOT cubin builder
scripts/memguard.sh          OOM memory watchdog on both Sparks
zig/Dockerfile               reproducible Zig 0.17.0 + CUDA sm_121 build
zig/patches-upstream/        patches 0001-0093 + 0900-0903 applied onto ashhart/TensorFold @ 83b5b7f1
tools/vision/                DeepSeek-V4.1 ViT+Aligner + PyAV video frame extraction sidecar
tools/                       bench.py, validate.py, smoke.py, exact.py, needle.py
```

---

## License & Credits

- Recipe scripts and patches: Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)).
- Built on **[DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai)** (MIT), **[ExLlamaV3](https://github.com/turboderp-org/exllamav3)** by turboderp (MIT), and **[TensorFold](https://github.com/ashhart/TensorFold)** by Ash Hart and contributors (Apache-2.0). Full contributor list in [`CREDITS.md`](CREDITS.md).
