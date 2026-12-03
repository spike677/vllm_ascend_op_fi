# A2 + 0.26 v1 安装与失败恢复

状态：R7 / P5-B 接入说明。P5-A.1 已恢复 alias15，共49项历史验收链；R7 无许可验证进度及最终资格以新的 P5-B 完成索引为准，不以本页提前声明完成。本页承接 `v1-effective-task.md` §9，历史 A3 交接草稿不扩大本次资格。

## 取件和安装

只使用 P5 清单指向的三个 wheel、Native ELF、sidecar、构建回执、环境身份和登记文件。先核对外层包 SHA，再核对解压后的逐文件 SHA。保留来源标签、源码提交、发行提交及本地安装检查原件；不从开发工作树补入执行模块。

在匹配的目标镜像中使用同一 Python 环境安装三个 wheel：

```sh
python -m pip install --no-index --no-deps --no-compile --force-reinstall ./candidate/wheels/*.whl
```

不以 pip 成功替代身份检查。按随包安装检查器核对实际导入位置与文件 SHA；在 Host 和每个 Worker 上核对，排除源码目录的 PYTHONPATH 遮蔽。Native 三份库与 sidecar 分别核对，禁止跨 CANN 或按文件名替换。原件索引中的大型回执保留在索引指定位置；复审需要取回原字节，不从一页摘要重建原件。

R7候选之间可能使用相同wheel版本号，因此安装到已有环境必须显式强制重装；更推荐新的隔离环境。不能因版本号相同就跳过安装。安装检查失败时不得启动正式服务。

唯一资格环境为 A2 Ascend910B4、Qwen3.8-27B W8A8、TP2、eager、vLLM 0.26、CANN 9.1.0，且驱动/固件、模型 config、量化描述、全部权重索引及实际软件版本与登记精确一致。正式登记核对硬件、驱动/固件、软件、模型制品及 TP/eager；服务参数只记录，准入范围随真实服务配置。1024/4-token 是已验证工作负载，不代表 B8、8K、视觉、16-token 或更大范围已由该记录实测。

## 可信接入顺序

1. 切换测试或服务前停止旧 API server，检查端口、PID、健康检查及 Worker 启动身份都属于新服务。对外入口与私有 vLLM 后端分离。
2. 部署在 Worker 本地可信初始化阶段安装 authority 和鉴权回调；RPC 不能创建自己的信任。使用安装包的 bootstrap 与固定 qwen38 catalog，不从 experiments 导入故障实现。持久区必须先取得真实区域 census、所有者与派生存储信息。
3. 配置完整 profile，逐 rank 查询 capabilities，核对机制、命名变体、实际部署身份和 range。查询不安装许可、不注入。验收模式仍需受审许可；正式模式必须匹配有效登记，不能把静态目录或本地 L3 文本当作 Worker 权限。
4. 宿主创建可信会话 socket，绑定实际 ProductClient 或 PersistentProductClient。鉴权、请求排空、真实金丝雀和 readiness 接线由部署提供。CLI 不创建 socket，不管理模型或 NPU 进程。
5. 普通请求先做范围校验，再通过可信 `request()` 提交边界；保持 vLLM 后端不可被用户绕过直接访问。正式模式不再硬编码1024/4-token政策；请求必须适合真实服务容量，视觉、KV归属、fresh条件及恢复安全守卫仍保留。

固定命名变体不接受自由数值参数。`28.fia.query_partition_proxy` 是 fresh-prefill 效果代理，decode/cached prefix 不适用；不把它称为原硬件 tiling 故障。所有具体边界从最终元数据和能力查询读取。

## 用户命令路径

下面使用随 wheel 安装的 Python 兼容入口和正式登记前端，不能据此声称测试了黄区 C++ dcat ELF。先按 `r7-formal-integration.md` 在所有 Worker 的可信初始化器中安装同包固定 SHA 的正式 authority，不能安装临时许可。示例名称不是额外授权。

```sh
export DCAT_SOCKET=/path/to/trusted/session.sock
export DCAT_L3=/path/to/p5/registration/l3.json
export DCAT_METADATA=/path/to/installed/dcatpfi_tools/metadata.json
dcat-compat 'list fault' --cfe /path/to/p5/registration/registered.cfe
dcat-compat 'show 18.api_half' --cfe /path/to/p5/registration/registered.cfe
dcat-compat 'inject 18.api_half' --cfe /path/to/p5/registration/registered.cfe
# 通过该部署的真实推理入口提交范围内请求。
dcat-compat 'query 18.api_half' --cfe /path/to/p5/registration/registered.cfe
dcat-compat 'clean 18.api_half' --cfe /path/to/p5/registration/registered.cfe
```

关闭后由宿主检查两 rank 的 leases、owners、bindings、wrappers 都为整数0，并核对恢复证明。重复 inject/clean、未知机制和范围错误应结构化拒绝；不能因为 CLI 返回码符合预期就省掉后续审计。新组合的验收路径使用独立只读工具生成当前 session 的 `acceptance.cfe` / `acceptance-l3.json`，明确未授资格且仍需验收许可；见正式接线说明。不能修改正式记录的 mode 或借旧部署摘要。E0、不适用及 v1 关闭项不得导出成可执行正式条目。

## A、B、C 与服务恢复

具体接线与证据见 `v1-failure-boundaries.md`。A 只用于账本证明尚未写入；B 必须由全 rank 的排空、字节恢复并校验、资源清零、新请求金丝雀共同证明。该故障项即使恢复成功仍记 FAILED，不能登记为通过。

C 表示不能证明可继续安全服务。readiness 返回503，status/audit 保留首次失败和 recovery_required；拒绝普通请求与新 enable。未证明有合法返回值的 hook/算子/通信边界保留原异常，可能导致引擎退出。不得重放算子、强写旧快照、重复 disable 或修改标志强行解封。

C 后保留日志、所有 rank 的状态、回执和 SHA；停止对外流量并由部署重建本服务，再核对新 Worker 身份、执行健康检查。无法读取的租约数必须记未知，不能写0。只有 B 的完整恢复证明允许原 Worker 组继续下一项。

历史 P5-A/P5-A.1 的许可模式 dcat 结果保留，不冒充 R7 无许可路径。P5-B 的49项新循环和独立8192/seq4/6token大配置 dcat 原件分别列在新索引中；只有最终索引通过才标完成。普通请求经可信宿主串行排队，B8保留真实并发。

该机制只验证过串行请求；开启期间宿主会把并发请求排队逐个执行。绕过宿主入口的并发请求可能触发守卫，使服务进入 C 隔离，需要重建服务。

## 原件归档与离线复审

P5-B 核心 ZIP 和一份完整内容寻址原件归档分别校验；原件ZIP留在 D 盘，Git 只存索引和 SHA。历史两份原件归档保留，不删除。取回原件后，从安装 ZIP 解压目录运行：

```sh
python verify_delivery.py --core-dir . --archive /data/P5-B-R7-originals.zip --restore-originals --review-chains
```

先按交付索引校验安装 ZIP 的外层 SHA。上述命令校验包内文件与原件归档 SHA，将原件按内容地址恢复到 registration/originals，随后用同一 wheel 的离线门禁逐条重审 L3。不会替换已有的不同字节，不改写历史原件，也不会安装许可或启动注入。尚未拿到原件归档时可以只运行 `--core-dir .` 核对安装包字节；这不代表完成证据复审。

正式状态数量和最终 RF 标签以 P5 清单为准；原 R7 candidate-manifest 保留候选时的原文，不回写其历史状态。
