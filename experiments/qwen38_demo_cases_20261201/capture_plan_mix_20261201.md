# Baseline/fault mix: C1/C2 two forwards, C3 three forwards (2026-12-01)

C1/C2 follow `c9a6daac-8a1c-4d97-8b13-11b7cbb93d7a`. C3 now follows `04f842e1-8d00-44cd-ad53-b6590a89f8de`: keep the original eight-request batch, record differences from g22, require at least six clearly abnormal answers and identical two-owner outputs. Only baseline and fault statistics are delivered. Off/health still execute without msprobe.

## Scope and schedule

BLUE_COMBINATION: A2 Ascend910B4, Qwen3.8 W8A8, 0.26rc1/CANN9.1, TP2. Product mechanisms/admission remain unchanged. C1 under4 and C2 39op use their original four prompts and 4-token product limit. C3 is the unchanged g22 ND research mechanism at layer31; question8 is the target for capturing the first differing output token. h24 running that question alone produced the correct answer despite changed logits. The user then explicitly approved preserving the original eight-request batch for h25; all eight requests are captured together, with question8 the target anomaly and the other seven retained as batch context. Questions 1–6 first diverge at token27; question7 is not abnormal. Selection and source SHA are in g22-selection.json. C3 retains a 512-token generation limit, same prompt and scheduler settings across baseline/fault, and records each historical g22 text/token comparison without requiring historical equality.

msprobe: task=statistics, level=mix, summary_mode=statistics, data_mode=["all"], rank=[]. Full model, all64layers, both ranks; no size-driven scope reduction. Capture complete prefill and decode1 for C1/C2; C3 also captures decode2. Require observed prefill and reject mixed/chunked/duplicate/missing stages. Stop dump after each real execute_model including logits and before trace fingerprinting. C3 must capture question8's first differing token; if later than token3, record why and extend to that step in a new immutable attempt.

C1/C2: baseline steps0–7, fault steps8–15; consecutive pairs map to prefill/decode1 for P1–P4. C3 with three forwards: baseline0–2, fault3–5 for the original eight-request batch. Complete saved tensors are split by actual scheduler IDs and row counts for per-request metrics; mix statistics remain batch-wide. Actual request-ID generation is source-verified in request-id-source.json. Questions1/8 are the analysis focus, all eight outputs are reported.

## Three independent proofs

1. Transparency: compare observed/unobserved requests within baseline, and separately within fault. Complete hidden/logits byte fingerprints must match at every generation step; saved tensor bytes at every captured step must also match.
2. Effect: fault must differ from baseline. Save complete compute_logits input (sample_hidden_states), all hidden rows, and logits for every captured forward as pickle-free raw tensor files. Compute element changes, bit changes, max/mean absolute errors and NaN/Inf counts from those files. Nonfinite error is null, never zero; finite-pair errors are reported separately. Text/tokens must show the acknowledged abnormality.
3. Recovery: off/health must match baseline in full hidden/logits, tokens and text, with resources/leases zero. No off/health statistics are delivered.

Experimental Trace reuses its existing complete CPU byte copy to save tensors after the observer stops. Product trace start receives stage/max_tokens only for file naming and capture-step selection (two for product cases, three for C3). No mechanism, guard, lifecycle or admission changes. Complete raw tensors and archives remain ignored locally and on124; only derived metrics go to Git.

Product phase order: warmup, baseline, baseline_repeat, capture_baseline, fault(A), capture_fault(A), fault_repeat(B), off, health. Research order: warmup, alias install, baseline, mix install, captured baseline_repeat, captured fault(A), uncaptured fault_repeat(B), off, health. C3 logical research owners are not ProductClient qualification.

## Observer compatibility and past attempts

h15 failed before starting any container (launcher placeholder substitution). h16 baseline was transparent, then product correctly rejected UNREVIEWED_FUSED_NORM_SOURCE: msprobe had installed its optional checkpoint-exception forward wrapper. Observer-only compatibility keeps module forward identity and retains all mix/API hooks, without relaxing product guards. Newly added statistics callback reads alone run outside product TorchDispatchMode; real forwards and product consumers stay inside.

h19 failed before model startup because the nested read-only runtime mount destination was missing. h20 creates an empty destination in its new snapshot, then mounts the original g22 runtime read-only. No original g22 file or alias guard changed. h17/h18/h20 passed prefill-only collection. h21 passed prefill+decode1 but also captured off under the preceding task; its off statistics are not delivered. h22 onward add complete tensors/top5 and collect baseline/fault only.

C3 install order remains no-fault warmup → alias → mix. Do not relax storage/ownership guards, create a fake copy chain, or change the ND mechanism. Restore only observer-owned wrappers before alias cleanup; remaining global observer instrumentation ends with the isolated process. Three unsuccessful fixes for the same guard conflict stop and retain original L1 evidence. C1/C2 accepted text/token drift invalidates capture. For C3, historical g22 differences are recorded; two-owner equality, full within-phase transparency, anomaly and recovery remain mandatory.

h24: single question8 had real alias write loss and changed logits but a correct answer. h25: original eight-request batch had seven abnormal answers; Q8 divergence moved to token3. It stopped after fault and did **not** execute fault_repeat/off/health. Neither failed ZIP is delivered. Batch dependence is observed; allocation history and residual base contents remain a candidate explanation.

h26 uses a C3-only observer backend: original msprobe get_stat_info reductions receive read-only CPU copies instead of allocating reduction outputs on NPU. The private NZ skip is preserved; tensor metadata and all-layer mix coverage remain. This is an experimental observer change, not a mechanism change. Transparency must pass complete hidden/logits comparisons. C1/C2 runtime files and h22/h23 raw evidence remain unchanged.

## Size, isolation and publication

h9 L1:54files,1,965,577bytes raw/110,693compressed; h13:54files,2,627,835raw/123,356compressed. Initial full-model first-prefill estimate was0.25–0.7GB raw/15–50MB compressed; actual h17/h18 first-prefill ZIPs were8.9/9.4MB. The current scope adds decode1 but removes off statistics. Publish only files <=50MB; otherwise existing LFS or Release assets, never reduce scope.

New immutable attempts only; originals h1–h14/g remain unchanged. Each container <=25minutes. Stop only external containers with a nonempty device set wholly within2/5; log time/name/image, retain external containers and data, never alter dispatcher/Docker entry/host stack. Release the bounded monitor at every window end. Only this task's containers may be cleaned. Branch codex/qwen38-three-fault-cases-20261201; no main/tag changes. 33 long-context work is separate.
