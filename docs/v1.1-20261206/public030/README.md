# T8公开摘要独立复算

按842ad015更正，黄区只需回传过滤后的行数与总摘要，不再要求传两份完整清单。此目录保留蓝区复算材料。

两份清单均只包含包目录下的*.py，排除__pycache__，按UTF-8路径字节排序（等价LC_ALL=C），内容为`sha256  包名/相对路径`，LF换行；不改源码换行。

|包|commit|文件数|清单SHA256|
|---|---|---|---|
|vllm|ced6857afa0ea7b2e3f0846a62e1394e90f15607|2479|99d616d7bff80920fa5a708a63aa8645b100716094f01226e99953c56088db74|
|vllm-ascend|c09d3e20b9c45c80b34ae3781440d90904a44023|714|4cf275c9bc16c14daea0933ee7dcff40a491c48e86eb992e620c2aafdd0332b1|

T1的45个独立路径，加T3补充的qwen3_vl.py与communication_op.py，共47个：23 ascend、24 vllm，全部匹配。安装目录多文件是否全属构建生成物，等T8逐个路径/SHA后判断。

随附工具`experiments/v11_20261206/compare_installed_python.py`只读包目录，不import框架、不用卡。例：

```sh
python compare_installed_python.py --root /实际/site-packages/vllm --package vllm --manifest vllm-v0.30.0-python.SHA256SUMS --output T8-vllm.json
python compare_installed_python.py --root /实际/vllm_ascend --package vllm_ascend --manifest vllm-ascend-v0.30.0-python.SHA256SUMS --output T8-ascend.json
```

root指向包本身。回传仅安装有、仅公开有、同路径不同SHA三类；不删除或覆盖现场文件。T9补模型包内名称、config/量化描述/索引SHA、指定层键→类型及内层scheme；T10补V4量化/分片和48行来源；T11确认no-op及是否另有真实拒绝负例。模板不要求传权重数值。


## 本次更正

T1=45(22 vllm+23 ascend)，T3另补2，共47。新增回传已确认公共 Python 全树3193文件（2479+714），缺失0、SHA差异0；过滤后清单摘要与本地独立复算值一致。依据及归档SHA见full-common-tree-evidence.json；不是由47个重点文件外推。

删行只允许vllm/_version.py；ascend的_build_info.py、_version.py及指定dynamic目录的52个Python文件。保留其他行的原始字节、路径顺序、LF换行，再算总摘要。工具filtered_manifest_digest会拒绝额外文件数量不符或重复路径，且保留原换行，避免将格式改写误当源码一致。

52文件的逐项文件名和SHA仍未收到；回传已找到csrc/build_aclnn.sh与setup.py构建入口，具体构建批次仍未证明，StackAdapter档案独立记录build_generated_tbe_python，均标UNKNOWN。DSA/indexer、MLA/attention、MoE/gating与GMM是待逐个关联的融合调用类别；仅凭公开_C_ascend调用不能把具体52文件或二进制归属判定为已验证。torch_npu的MC2 dispatch_v2/combine_v2也不能自动归到这52个文件。以后按生成脚本→算子注册名→实际加载路径/二进制→运行消费者关联。

标准A3镜像只用于无设备Native编译/链接/dlopen，不与黄区无RepoDigest的a3-lmcache-plus视为同一身份。产物在黄区现场镜像完成上卡、负例和登记前，不获得A3资格。
