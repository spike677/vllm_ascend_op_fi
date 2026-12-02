# 执行代码迁入产品（开发中，未重新冻结）

已按负责人要求先完成并报告 49 项盘点。旧身份 `730b2e9b…` 缺少持久实现，不能再作为完整产品资格依据。旧 35 项窗口已停止；作废记录见 `text35-invalidated-20261202.json`，原件不改写。新冻结后的顺序为文本 36 项（KV、row2、row40、row24、LM-head 优先），然后 B8、8K、视觉、tokens16、补跑和跨进程。

迁入 `demoncat.runtime.vllm_ascend.worker_extension.qwen38`：

| 内容 | 产品模块 | 保留边界 |
|---|---|---|
| 5 个持久 provider | parameter_provider、weight_body_provider、lm_head_provider、kv_rows_provider、kv_misdirect_provider | 14 个名称，算法、写入、恢复和拒绝条件原样迁移 |
| 基类及存储辅助 | weight_scale、kv_base、physical_storage_witness、kv_byte_audit、kv_pre_rope | 真实消费者、物理字节范围和恢复证明 |
| 请求页面协议 | kv_pages、kv_engine | 原请求代际/序号检查和释放屏障；原来的 v2 Runtime 不变 |
| 部署探查及关闭证明 | census、canary | 实际张量/消费者探查；完整 hidden/logits 金丝雀 |
| 命名变体与配置 | catalog、site_factories、quant31_config | 不依赖工具提供数值参数；不从 RPC 动态导入代码 |
| 可信安装入口 | bootstrap、extension | 部署提供 authority/鉴权回调，沿用现有准入与租约，不在产品里创建蓝区测试权限 |

实验目录的 provider 文件仅兼容导入产品类。`SharedProfileExtension` 调用产品 bootstrap 和控制函数；保留在测试中的部分是测试权限初始化、算术观测、原件输出及审查。`wave_quant` 的 JSONL 输出只包装产品工厂，不再拥有数学实现。历史专项测试入口不代表产品安装入口。

安装后的部署接线：

```python
from demoncat.runtime.vllm_ascend.worker_extension.qwen38.extension import (
    Qwen38PersistentExtension, configure_qwen38_bootstrap,
)

# 在真实 Worker 模型加载之后的可信本地初始化中调用。
# authority 为部署现有的身份/鉴权对象，不能从用户 RPC 创建。
configure_qwen38_bootstrap(
    worker,
    authority=authority,
    operator=deployment_operator,
    options={
        "mechanisms": reviewed_explicit_mechanisms,
        "censuses": actual_rank_local_census_records,
        "canary_tokens": actual_processed_canary_tokens,
        "native_library": reviewed_native_path_or_none,
        "native_sha256": reviewed_native_sha_or_none,
    },
)
```

Worker 使用上述产品扩展，或在现有扩展中组合它。控制 RPC 为 `demoncat_qwen38_control(action, payload, operator)`，提供 select、audit、boundary、canary_start/end、permit/cleanup；它不能安装自己的权限。现有 `PersistentProductClient`、`PersistentIngress` 和全 rank 控制协议不变。产品权重/KV范围不因此扩大。KV 部署通过 `demoncat.runtime.vllm_ascend.worker_extension.qwen38.kv_engine:register` 安装原释放屏障，且必须显式设置 `DCAT_V2_KV_PAGE_PROBE=1`。

本轮证明分开记录：原算法/守卫/恢复函数的归一化 AST 相等；真实 CPU 正负例；全新 wheel 的导入路径及 14 项工厂；A2 实际入口；最终冻结后 49 项回归。迁移前的安装结果和实机结果不能替代这些检查。

LM-head 消费守卫另有独立修正，不能算作纯迁移：A2 无注入观测证明，普通 decode 不请求 API logprobs 时，旧 BF16 logits 仅被 alias-schema 的 aten::to 读取并复制到 FP32；共享守卫将它当作视图而跳过。只在 LM-head 新增完整区域、不同存储、精确 BF16→FP32 值一致的读取证明；共享 norm 守卫不改。详见 lm-head-sampler-diagnosis-20261202.md。引擎异常处理策略尚未修改。

## 当前检查记录（不是最终资格）

- 全部 49 项的保守本地 Python 依赖闭包共 258 个文件，均进入实现清单和安装 wheel；逐项路径见 `execution-scope-migrated-20261202.json`。该静态结果不把可选导入说成实际命中。
- 36 项文本入口（包含全部 14 个持久变体）在 A2 TP2 无许可、无 enable 条件下全部通过 capabilities 与 dcat list/show，结束后资源清零、隔离撤销。原件索引见 `migration-entry-review-20261202.json`。
- 源码 `34dc2a397c80f9811766f1431ff2f5a197b6fb74` 的三份 wheel 在全新无设备容器中安装通过，校验 470 个 Python/JSON 文件；14 个工厂及基类来自安装目录。见 `install-34dc2a39-check.json`。
- 完整 CPU 门禁共 556 项：554 通过，2 项按原理由跳过；当前产品文件 SHA 与 CPU 输入一致。
- 候选实现 SHA `ccd0390b6ccbb0497fdf86b6cab12e3ab21924175c06f7a57007bd49957bb225`：673 个产品文件，旧 652 个文件逐字节未改，增加 21 个 qwen38 产品模块；三个 Native ELF 未变。见 `migration-byte-proof-20261202.json`。
- A2 权重组 `p1-1796213685101802291` 验证 row2 两档及 LM-head 的两个 owner / 三循环，原件独立复审三项全部通过。它不是新冻结身份的最终 49 项回归。

最终候选入口复核窗口：`p1-1796214811341726391`，候选实现 SHA 与上述 `ccd0390b…` 相同；等待该窗口完成后再冻结。
