# v1.1 计划依据索引

本次V4补充：12-02角色层方案、11-25 D0/D1、11-26 P2/G0、11-30 S3/S13及新附件的原件路径/SHA见 [v4-evidence-review.json](v4-evidence-review.json)。同文件记录公开v0.30.0固定提交的8个审查文件、Git blob核验和SHA256；黄区实装匹配仍为NOT_AVAILABLE。对应 [特征档案](v4-feature-profile-draft.md)、[65项矩阵](v4-applicability-draft.md)、[黄区补充清单](yellow-v4-readonly-supplement.md)。

只读核对；SHA 为提交对象原始字节，存档文件为本地原件字节。完整路径与 SHA 见 [source-review.json](source-review.json)。

|编号|依据|固定提交|
|---|---|---|
|S01|[fault_injection/b3/recipes.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/recipes.py)|`cf6dc0ac`|
|S02|[fault_injection/b3/runtime.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/runtime.py)|`cf6dc0ac`|
|S03|[fault_injection/b3/group.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/group.py)|`cf6dc0ac`|
|S04|[dcatpfi_tools/b3_control.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/dcatpfi_tools/b3_control.py)|`cf6dc0ac`|
|S05|[dcatpfi_tools/b3_cli.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/dcatpfi_tools/b3_cli.py)|`cf6dc0ac`|
|S06|[fault_injection/b3/acceptance_trace.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/acceptance_trace.py)|`cf6dc0ac`|
|S07|[fault_injection/b3/frame_evidence.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/frame_evidence.py)|`cf6dc0ac`|
|S08|[fault_injection/b3/storage.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/storage.py)|`cf6dc0ac`|
|S09|[fault_injection/b3/attention.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/attention.py)|`cf6dc0ac`|
|S10|[fault_injection/b3/communication.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/communication.py)|`cf6dc0ac`|
|S11|[fault_injection/b3/native.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/native.py)|`cf6dc0ac`|
|S12|[fault_injection/b3/row26.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/row26.py)|`cf6dc0ac`|
|S13|[dcatpfi_tools/b3_serve.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/dcatpfi_tools/b3_serve.py)|`cf6dc0ac`|
|S14|[experiments/b3_full_20261205/acceptance_extract.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/experiments/b3_full_20261205/acceptance_extract.py)|`cf6dc0ac`|
|S15|[fault_injection/b3/quant.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/quant.py)|`cf6dc0ac`|
|S16|[src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/src/demoncat/runtime/vllm_ascend/worker_extension/b3_engine.py)|`cf6dc0ac`|
|S17|[fault_injection/b3/generic.py](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/fault_injection/b3/generic.py)|`cf6dc0ac`|
|P01|[docs/b3-design-20261205/b3-plan.md](https://github.com/spike677/vllm_ascend_op_fi/blob/cf6dc0ace9641661fad41982645acf390dadb2ca/docs/b3-design-20261205/b3-plan.md)|`cf6dc0ac`|
|P02|[docs/b3-design-20261205/rc2-generic-parameters-design.md](https://github.com/spike677/vllm_ascend_op_fi/blob/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/docs/b3-design-20261205/rc2-generic-parameters-design.md)|`fcab96a0`|
|E01|[docs/b3-design-20261205/B3-ALLPROFILES-RC1-SUPPLEMENT-20261206.md](https://github.com/spike677/vllm_ascend_op_fi/blob/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/docs/b3-design-20261205/B3-ALLPROFILES-RC1-SUPPLEMENT-20261206.md)|`fcab96a0`|
|E02|[docs/b3-design-20261205/remaining-profiles-20261206/allprofiles-final-review.json](https://github.com/spike677/vllm_ascend_op_fi/blob/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/docs/b3-design-20261205/remaining-profiles-20261206/allprofiles-final-review.json)|`fcab96a0`|
|E03|[docs/b3-design-20261205/remaining-profiles-20261206/c22-final-byte-comparison.json](https://github.com/spike677/vllm_ascend_op_fi/blob/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/docs/b3-design-20261205/remaining-profiles-20261206/c22-final-byte-comparison.json)|`fcab96a0`|
|E04|[docs/b3-design-20261205/c22-linux-preflight.json](https://github.com/spike677/vllm_ascend_op_fi/blob/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/docs/b3-design-20261205/c22-linux-preflight.json)|`fcab96a0`|
|M01|[dcatpfi_tools/model_adaptation.py](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/dcatpfi_tools/model_adaptation.py)|`4cd56f12`|
|M02|[fault_injection/sites/mla_rope22.py](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/fault_injection/sites/mla_rope22.py)|`4cd56f12`|
|M03|[fault_injection/sites/mla28.py](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/fault_injection/sites/mla28.py)|`4cd56f12`|
|M04|[fault_injection/sites/moe8.py](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/fault_injection/sites/moe8.py)|`4cd56f12`|
|M05|[fault_injection/sites/sparse_mla_v41.py](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/fault_injection/sites/sparse_mla_v41.py)|`4cd56f12`|
|M06|[docs/worker_core_v1/q38_a2_full_20261201/v11-architecture-draft-20261204.md](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/docs/worker_core_v1/q38_a2_full_20261201/v11-architecture-draft-20261204.md)|`4cd56f12`|
|M07|[docs/worker_core_v1/q38_a2_full_20261201/v11-adapter-contracts-draft-20261204.md](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/docs/worker_core_v1/q38_a2_full_20261201/v11-adapter-contracts-draft-20261204.md)|`4cd56f12`|
|M08|[docs/worker_core_v1/q38_a2_full_20261201/night-v2-single-cycle-review-20261204.json](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/docs/worker_core_v1/q38_a2_full_20261201/night-v2-single-cycle-review-20261204.json)|`4cd56f12`|
|M09|[docs/worker_core_v1/q38_a2_full_20261201/night-v2-moe-mla-adaptation-plan-20261204.md](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/docs/worker_core_v1/q38_a2_full_20261201/night-v2-moe-mla-adaptation-plan-20261204.md)|`4cd56f12`|
|M10|[docs/worker_core_v1/q38_a2_full_20261201/night-v2-moe-runtime-review-20261204.json](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/docs/worker_core_v1/q38_a2_full_20261201/night-v2-moe-runtime-review-20261204.json)|`4cd56f12`|
|M11|[tests/product_tools/test_model_adaptation.py](https://github.com/spike677/vllm_ascend_op_fi/blob/4cd56f128d96488fd43a58f7d439d2b137c6e637/tests/product_tools/test_model_adaptation.py)|`4cd56f12`|
|P03|[docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204/v1.1-business-adaptation-plan.md](https://github.com/spike677/vllm_ascend_op_fi/blob/616cc3b1b393d0167eb20c29131724269c452ef9/docs/worker_core_v1/q38_a2_full_20261201/b1-r2-product-20261204/v1.1-business-adaptation-plan.md)|`616cc3b1`|
|P04|[docs/worker_core_v1/q38_a2_full_20261201/identity-and-control-package-correction-20261204.md](https://github.com/spike677/vllm_ascend_op_fi/blob/616cc3b1b393d0167eb20c29131724269c452ef9/docs/worker_core_v1/q38_a2_full_20261201/identity-and-control-package-correction-20261204.md)|`616cc3b1`|
|A01|[DemonCATPFI_v1.1计划_20261203.md](<D:/CodexArchives/20261203/decision-log/DemonCATPFI_v1.1计划_20261203.md>)|本地原件 SHA 已记录|
|A02|[DemonCATPFI_r2黄区接入与v1.1分阶段验证方案.md](<D:/CodexArchives/20261204/DemonCATPFI_r2黄区接入与v1.1分阶段验证方案.md>)|本地原件 SHA 已记录|
|U01|[已粘贴的文本.txt](<C:/Users/admin/.codex/attachments/000a2282-ed36-4017-826d-b5a517d96662/已粘贴的文本.txt>)|本地原件 SHA 已记录|
|U02|[已粘贴的文本.txt](<C:/Users/admin/.codex/attachments/7fbe9195-f5d5-4c3f-9bac-941d44625076/已粘贴的文本.txt>)|本地原件 SHA 已记录|
