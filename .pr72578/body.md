<!-- claude-projects-attribution: {"github_login":"HangruiCao2000"} -->
_Requested by **Hangrui Cao** · [project thread](https://claude.ai/code/project/chan_01PcFkbctQ9Hsk4Xx1g3P5bF?thread=cmsg_01PcFkbctQ9Hsk4Xx1g3P5bF4erM6cXuNVPt56SDDbDHxp)_

### Motivation

Part of #64824. `CombineTopkSwaIndicesKernel` (DeepSeek-V4 sparse prefill) JIT-compiles during serving. Chunked sparse prefill passes `query_start_loc`/`seq_lens`/`gather_lens` (and `left/right_visible` for images) sliced at arbitrary offsets; Triton specializes each pointer on 16-byte alignment, and warmup covers only 3 alignment combinations, so other offsets compile at runtime and stall the engine.

The specialization is useless for this kernel: every global access is a scalar `ld/st.global.b32`, and the generated code is identical with and without it: same SASS on H100, same PTX (ignoring debug line info) on sm90 and sm100 (below). The DeepSeek-V4.1 copy already leaves these pointers unspecialized (#64001).

### Modifications

- `cache_utils.py`: put every pointer of `CombineTopkSwaIndicesKernel` in `do_not_specialize` and drop pointer alignment from its warmup key (one variant per key instead of up to three).

### Result

- Runtime JIT of this kernel after `/health` under traffic that splits the prefill: 48 compiles on main, 0 with this PR (H100 TP8). Each compile stalled the engine 70–122 ms.
- gsm8k 5-shot (full 1319): strict-match 0.9522 ± 0.0059 on both main and this PR; flexible-extract 0.9530 (main) vs 0.9522 (PR), within stderr.
- `vllm bench serve` (300 prompts, rate 4): throughput 3.95–3.96 req/s in both arms; cold-run TTFT p50 224.67 ms (main) vs 233.90 ms (PR) from one run per arm, so no noise floor is measured. The second run in each session repeats the same prompts with a warm prefix cache.
- No runtime JIT in either arm during gsm8k or bench (that traffic doesn't reach the split path).
- Generated code is unchanged: SASS identical on H100, PTX identical (ignoring debug line info) on sm90 and sm100.

Test coverage: no test or CI step is added. The kernel-level reproducer below (warm up, launch at offset slices, assert no compile) was run out of tree.

Backends: NVIDIA (FlashMLA) and Intel XPU (`xpu_sparse.py`) call this kernel. Only NVIDIA was run; XPU is untested, and the change only removes a Triton specialization. ROCm uses its own kernel (`amd/rocm.py`) and is unaffected.

Setup for the H100 runs: DeepSeek-V4-Flash-0731, 8x H100 80GB, main `3b3ffc977` wheel vs the same wheel with this PR's `cache_utils.py` (`dd09255903`, md5 `3bb19b75`, the PR's only change), fresh JIT caches, default cudagraph, both arms on the same pod.

Log excerpts in the sections below are copied from the run logs; `...` marks elided lines.

```
vllm serve /model -tp 8 --max-model-len 20480 --max-num-batched-tokens 8192 --served-model-name m --trust-remote-code --jit-monitor-mode warn --jit-monitor-verbose
```

<details>
<summary>gsm8k (lm_eval, 5-shot, full test set): main vs this PR</summary>

```
lm_eval --model local-completions --tasks gsm8k --num_fewshot 5 --model_args model=m,base_url=http://localhost:8000/v1/completions,num_concurrent=64,max_retries=3,tokenized_requests=False,tokenizer_backend=none --batch_size auto --log_samples
```

main (`cache_utils.py` md5 825b1d0d5c9ea5cfe591734cd399b6e0):
```
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.9530|±  |0.0058|
|     |       |strict-match    |     5|exact_match|↑  |0.9522|±  |0.0059|
```

this PR (`cache_utils.py` md5 3bb19b759dca4c00e22abcdd8e21cc9b):
```
|Tasks|Version|     Filter     |n-shot|  Metric   |   |Value |   |Stderr|
|-----|------:|----------------|-----:|-----------|---|-----:|---|-----:|
|gsm8k|      3|flexible-extract|     5|exact_match|↑  |0.9522|±  |0.0059|
|     |       |strict-match    |     5|exact_match|↑  |0.9522|±  |0.0059|
```
</details>

<details>
<summary>vllm bench serve: main vs this PR</summary>

```
vllm bench serve --backend vllm --model m --dataset-name random --random-input-len 2048 --random-range-ratio 0.95 --random-output-len 64 --ignore-eos --num-prompts 300 --request-rate 4 --seed 0 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
```

Excerpts of each summary block (configured rate, token counts, P50, peak, ITL and E2EL lines elided):

Run 1 (cold), main:
```
============ Serving Benchmark Result ============
Successful requests:                     300
Failed requests:                         0
Benchmark duration (s):                  75.87
Request throughput (req/s):              3.95
Output token throughput (tok/s):         259.45
---------------Time to First Token----------------
Mean TTFT (ms):                          260.73
Median TTFT (ms):                        224.67
P90 TTFT (ms):                           382.10
P99 TTFT (ms):                           569.96
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          22.01
Median TPOT (ms):                        17.04
P99 TPOT (ms):                           95.87
...
```

Run 1 (cold), this PR:
```
============ Serving Benchmark Result ============
Successful requests:                     300
Failed requests:                         0
Benchmark duration (s):                  75.85
Request throughput (req/s):              3.96
Output token throughput (tok/s):         259.50
---------------Time to First Token----------------
Mean TTFT (ms):                          271.44
Median TTFT (ms):                        233.90
P90 TTFT (ms):                           409.58
P99 TTFT (ms):                           588.65
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          22.80
Median TPOT (ms):                        17.45
P99 TPOT (ms):                           98.21
...
```

Run 2 repeats the same seed-0 prompts in the same server session (prefix cache warm), main:
```
============ Serving Benchmark Result ============
Successful requests:                     300
Failed requests:                         0
Benchmark duration (s):                  75.69
Request throughput (req/s):              3.96
Output token throughput (tok/s):         260.05
---------------Time to First Token----------------
Mean TTFT (ms):                          44.92
Median TTFT (ms):                        44.58
P90 TTFT (ms):                           54.01
P99 TTFT (ms):                           68.93
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          7.35
Median TPOT (ms):                        7.15
P99 TPOT (ms):                           9.50
...
```

Run 2, this PR:
```
============ Serving Benchmark Result ============
Successful requests:                     300
Failed requests:                         0
Benchmark duration (s):                  75.69
Request throughput (req/s):              3.96
Output token throughput (tok/s):         260.06
---------------Time to First Token----------------
Mean TTFT (ms):                          43.36
Median TTFT (ms):                        43.29
P90 TTFT (ms):                           51.46
P99 TTFT (ms):                           67.67
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          7.35
Median TPOT (ms):                        7.17
P99 TPOT (ms):                           9.24
...
```

Runtime JIT after `/health` over the whole session (gsm8k + both bench runs):
```
main: JIT 'during inference' lines after /health: 0 (lm_eval phase: 0)
PR:   JIT 'during inference' lines after /health: 0 (lm_eval phase: 0)
```
</details>

<details>
<summary>Runtime JIT reproducer (deterministic trigger): main 48 compiles, this PR 0</summary>

Same server command plus a debug overlay that only prints chunk plans and step timing. Traffic: K streaming decodes, one 18000-token prompt, then 100 ms later 22 random 280-token prompts; K in 0..7, 3 reps.
```
python trigger.py $PORT --ks 0,4,1,2,3,5,6,7 --reps 3 --L 18000 --S 22 --s 280 --delay 0.1
```

Chunk plan of the triggering step (identical in both arms):
```
CHUNKPLAN ratio=1 num_decodes=0 num_prefills=23 area=33280 chunks=[(0, 22, 280), (22, 23, 1743)]
CHUNKPLAN ratio=4 num_decodes=0 num_prefills=23 area=53760 chunks=[(0, 22, 350), (22, 23, 6243)]
...
```

main (`cache_utils.py` md5 825b1d0d5c9ea5cfe591734cd399b6e0):
```
AT_HEALTH triton kernels=315 CombineTopkSwaIndicesKernel=12
AT_END triton kernels=321 CombineTopkSwaIndicesKernel=18
=== RESULT trig2_h100_base: 'JIT compilation during inference' lines after /health = 48; any 'during inference' = 48
--- CombineTopkSwa lines: 48
(Worker_TP0 pid=10754) WARNING 12-07 14:49:46 [jit_monitor.py:140] Triton kernel JIT compilation during inference: CombineTopkSwaIndicesKernel.kernel (constexprs={COMPRESS_RATIO=1, IMAGE_WIDTH=0, PADDED_TOP_K=512, TOP_K=0, WINDOW_SIZE=128}; ...
...
new_files.txt (cache-dir diff /health -> end): 48 files
./triton/6OZPVN23GS7DOQ2I4C4YF6O7FL437YLUX6U7CDTAZXMH62BUZNUA/kernel.cubin
...
```

this PR (`cache_utils.py` md5 3bb19b759dca4c00e22abcdd8e21cc9b):
```
AT_HEALTH triton kernels=307 CombineTopkSwaIndicesKernel=4
AT_END triton kernels=307 CombineTopkSwaIndicesKernel=4
=== RESULT trig2_h100_fix: 'JIT compilation during inference' lines after /health = 0; any 'during inference' = 0
--- CombineTopkSwa lines: 0
new_files.txt (cache-dir diff /health -> end): 0 files
```

Per-iteration timing (`analyze_ms.py`; iterations 0 and 3 are the ones that compile on main):
```
arm=trig2_h100_base steps=1198 chunkplan_lines=1032 tp0_jit_lines=6 decode-only step period p50=7.29 ms p99=120.72 ms
iter	rep	K	tp0_combine_compiles	compile_ratios	split_steps	ss_tokens	ss_exec_ms	ss_period_ms	layer_gap_max_ms	stall_ms(sum gaps>20)	long_ttft_ms	short_ttft_p50_ms	short_ttft_max_ms	decode_gap_max_ms	decode_gap_over_split_ms
0	0	0	3	r1 r4 r128	1	7776	499.0	554.5	88.2	228.6	933.5	829.1	832.5		
1	0	4	0		1	7788	274.8	316.5	103.6	103.6	696.9	593.1	597.4	230.2	230.2
2	0	1	0		1	7779	277.2	278.4	103.2	103.2	709.1	604.5	607.6	234.8	234.8
3	0	2	3	r1 r4 r128	1	7782	431.6	432.9	122.0	265.6	903.8	800.5	803.9	382.6	382.6
...
arm=trig2_h100_fix steps=1177 chunkplan_lines=1032 tp0_jit_lines=0 decode-only step period p50=7.33 ms p99=118.62 ms
iter	rep	K	tp0_combine_compiles	compile_ratios	split_steps	ss_tokens	ss_exec_ms	ss_period_ms	layer_gap_max_ms	stall_ms(sum gaps>20)	long_ttft_ms	short_ttft_p50_ms	short_ttft_max_ms	decode_gap_max_ms	decode_gap_over_split_ms
0	0	0	0		1	7776	289.4	336.4	20.2	20.2	714.1	609.6	612.9		
1	0	4	0		1	7788	275.6	315.4	103.4	103.4	694.8	588.7	592.5	230.0	230.0
2	0	1	0		1	7779	244.2	245.3	7.0	0	719.4	614.1	617.4	236.4	236.4
3	0	2	0		1	7782	260.5	261.7	8.4	0	776.0	670.8	675.1	278.1	278.1
...
```
Non-compiling iterations vary widely in both arms (e.g. short-prompt TTFT p50 up to ~980 ms on later PR iterations), so only the compiling iterations show the effect.
</details>

<details>
<summary>Earlier runs: H100/GB200 wide sweep, kernel launch time, warmup time</summary>

These ran on an earlier revision of this change (`a7fed6e0b6`, md5 3e02327f), which left `topk_indices`, `combined_indices` and `combined_lens` specialized; the final PR unspecializes every pointer. Wide sweep: the same 300-request bench, then prefill 1–16384 every 32 tokens at concurrency 1 and 16, decode batch 1–512, mixed long/short at concurrency 32, bursts.

H100 TP8, main:
```
JIT lines during bench phase: 0
JIT lines during wide phase: 40
=== RESULT base_wide: 'JIT compilation during inference' lines after /health = 40
Request throughput (req/s):              3.94
Median TTFT (ms):                        349.91
P99 TTFT (ms):                           1321.67
Median TPOT (ms):                        27.49
```
H100 TP8, earlier revision:
```
JIT lines during bench phase: 0
JIT lines during wide phase: 0
=== RESULT fix_wide: 'JIT compilation during inference' lines after /health = 0
Request throughput (req/s):              3.95
Median TTFT (ms):                        329.81
P99 TTFT (ms):                           1273.91
Median TPOT (ms):                        27.36
```

GB200 TP4 (`base` with NVLS on; `NCCL_NVLS_ENABLE=0` for `base_nonvls` and `fix_nonvls`; NVLS-on restarts of the fix arm failed at NCCL init with a multicast OOM):
```
=== RESULT base: 'JIT compilation during inference' lines after /health = 24
=== RESULT base_nonvls: 'JIT compilation during inference' lines after /health = 24
=== RESULT fix_nonvls: 'JIT compilation during inference' lines after /health = 0
```
The H100 deterministic trigger does not fire on GB200 TP4 (0 compiles even on main), so the per-compile stall numbers are H100 only.

Kernel launch time (`spec_cost.py`, median of 15 rounds x 200 launches, round-robin). `no_ptr_specialization` is the final PR's configuration; `do_not_specialize(fix)` is the earlier revision:
```
NVIDIA H100 80GB HBM3 triton 3.8.0
== decode 256x1 r4
  specialized(old)         us/launch median    41.35
  no_ptr_specialization    us/launch median    41.34
== prefill 4x2048 r4
  specialized(old)         us/launch median    12.99
  no_ptr_specialization    us/launch median    12.14
  delta no_ptr_specialization vs old: -6.50%
...
NVIDIA GB200 triton 3.8.0
== decode 256x1 r4
  specialized(old)         us/launch median    37.04
  no_ptr_specialization    us/launch median    37.03
== prefill 4x2048 r4
  specialized(old)         us/launch median    14.37
  no_ptr_specialization    us/launch median    13.12
  delta no_ptr_specialization vs old: -8.69%
...
```
The prefill difference is host-side launch overhead; device code is the same.

Warmup of this kernel alone, fresh cache (H100; `e8f7` has the same `cache_utils.py` as this PR):
```
WARMUP_COST {"arm": "base", "compile_keys": 12, "triton_compiles": 12, "wall_s": 1.06}
WARMUP_COST {"arm": "e8f7", "compile_keys": 4, "triton_compiles": 4, "wall_s": 0.916}
```
</details>

<details>
<summary>Kernel-level reproducer (out of tree)</summary>

Warm the kernel through the warmup framework, then launch it with `query_start_loc`/`seq_lens`/`gather_lens` (and `left/right_visible` with 256 image tokens) sliced at offsets 1 and 3, and assert Triton compiled nothing. H100, fresh Triton cache per run.

this PR (`cache_utils.py` md5 3bb19b759dca4c00e22abcdd8e21cc9b):
```
collecting ... collected 4 items
test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[0-1-0] PASSED [ 25%]
test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[0-1-256] PASSED [ 50%]
test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[3-1-0] PASSED [ 75%]
test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[3-1-256] PASSED [100%]
============================== 4 passed in 10.56s ==============================
```

main `3b3ffc977` (md5 825b1d0d5c9ea5cfe591734cd399b6e0):
```
E       AssertionError: JIT compiled after warmup: ['CombineTopkSwaIndicesKernel.kernel', 'CombineTopkSwaIndicesKernel.kernel', 'CombineTopkSwaIndicesKernel.kernel']
...
FAILED test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[0-1-0]
FAILED test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[0-1-256]
FAILED test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[3-1-0]
FAILED test_deepseek_v4_combine_topk_swa_warmup.py::test_warmup_covers_chunked_prefill_pointer_alignments[3-1-256]
============================== 4 failed in 11.34s ==============================
```
</details>

<details>
<summary>PTX / SASS comparison</summary>

Offline compile of the kernel source at both commits (`triton==3.8.0`, no GPU), each with its own `do_not_specialize`; PTX compared after stripping `.loc`/`.file`/comments:

```
triton 3.8.0
base do_not_specialize: ['combined_indices_stride', 'topk_indices_stride', 'M', 'N']
PR   do_not_specialize: ['combined_indices_ptr', 'combined_indices_stride', 'combined_lens_ptr', 'topk_indices_ptr', 'topk_indices_stride', 'query_start_loc_ptr', 'seq_lens_ptr', 'gather_lens_ptr', 'left_visible_ptr', 'right_visible_ptr', 'M', 'N']
pointers specialized by base: ['combined_indices_ptr', 'combined_lens_ptr', 'topk_indices_ptr', 'query_start_loc_ptr', 'seq_lens_ptr', 'gather_lens_ptr', 'left_visible_ptr', 'right_visible_ptr']
pointers specialized by PR: []
sm90 ratio=4 topk=512 img=0: 230 lines, ld={'ld.global.b32': 9} st={'st.global.b32': 6}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm90 ratio=4 topk=512 img=256: 260 lines, ld={'ld.global.b32': 11} st={'st.global.b32': 8}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm90 ratio=128 topk=512 img=0: 230 lines, ld={'ld.global.b32': 9} st={'st.global.b32': 6}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm90 ratio=128 topk=512 img=256: 260 lines, ld={'ld.global.b32': 11} st={'st.global.b32': 8}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm90 ratio=1 topk=0 img=0: 225 lines, ld={'ld.global.b32': 9} st={'st.global.b32': 6}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm90 ratio=1 topk=0 img=256: 255 lines, ld={'ld.global.b32': 11} st={'st.global.b32': 8}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm100 ratio=4 topk=512 img=0: 230 lines, ld={'ld.global.b32': 9} st={'st.global.b32': 6}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm100 ratio=4 topk=512 img=256: 260 lines, ld={'ld.global.b32': 11} st={'st.global.b32': 8}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm100 ratio=128 topk=512 img=0: 230 lines, ld={'ld.global.b32': 9} st={'st.global.b32': 6}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm100 ratio=128 topk=512 img=256: 260 lines, ld={'ld.global.b32': 11} st={'st.global.b32': 8}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm100 ratio=1 topk=0 img=0: 225 lines, ld={'ld.global.b32': 9} st={'st.global.b32': 6}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
sm100 ratio=1 topk=0 img=256: 255 lines, ld={'ld.global.b32': 11} st={'st.global.b32': 8}, identical to PR: [base, all specializable pointers aligned]=True, [base, offset chunk (metadata pointers unaligned)]=True, [base, nothing aligned]=True
ALL IDENTICAL: True
control (strides also aligned, sm90): {'ld.global.b32': 9} {'st.global.b32': 6}
```

On-device compile on H100 (torch 2.14.0+cu130), 7 constexpr variants, pointers aligned (`off0`) and offset by one int32 (`off1`). Raw PTX md5 differs between main and this PR only through debug line info (the PR adds 3 comment lines); SASS is identical in every variant:
```
{"variant": {"TOP_K": 512, "COMPRESS_RATIO": 4, "PADDED_TOP_K": 512, "IMAGE_WIDTH": 0}, "ptx_md5": {"base_off0": "71bb2e0b63", "base_off1": "71bb2e0b63", "pr_off0": "411b93b834", "pr_off1": "411b93b834"}, "sass_md5": {"base_off0": "b9b8a90fb4", "base_off1": "b9b8a90fb4", "pr_off0": "b9b8a90fb4", "pr_off1": "b9b8a90fb4"}, "ptx_pr_aligned==pr_offset": true, "sass_base_aligned==pr": true, "ld_st": {"base_off0": ["ld.global.b32", "st.global.b32"], "pr_off0": ["ld.global.b32", "st.global.b32"]}}
...
SUMMARY {"triton": "3.8.0", "torch": "2.14.0+cu130", "gpu": "NVIDIA H100 80GB HBM3", "variants": 7, "all_identical": false}
```
(`all_identical` compares raw PTX including debug info.)
</details>

---

<details>
<summary> Pull Request Checklist </summary>

- [x] I used vLLM's `/pr-checklist` skill. (Mandatory for agents, optional for humans).
- [x] AI assistance was used during the creation of this PR.

- [x] **Design Fit:** Minimizes impact on core components, reuses existing functionality, and justifies added complexity.
- [x] **Testing and Validation:** Validates the change and ensures any added tests are meaningful and reliable, with CI coverage or documented CI resource constraints and validation performed outside CI.
- [x] **Code Quality and Style:** Keeps code and comments clear and concise, and updates relevant documentation and examples.
- [x] **Pull Request Contents:** Includes a brief summary and relevant links, supports claims with evidence, explains root causes and implementation trade-offs, and follows the contributing guide.
</details>

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_013BG6BZun7DTB2KjiBxZN9U
