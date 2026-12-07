# 环境匹配与兼容性补充审查（2026-12-07）

本轮只改交付文档与包外只读预检工具。原产品ZIP、四个wheel、两个.so和CFE原字节保留，不占卡、不启动推理、不打标签、不切LATEST。12月6日两包不覆盖，新增12月7日目录。

## 代码确认与产品问题（rc1保持不改）

|阶段|实际行为|用户可见结果与缺口|
|---|---|---|
|首次bootstrap及list|Worker初始化循环对逐配方ValueError记录supported=false/reason；宿主缓存该结果|list显示不可用状态，但不显示原因；不是每次重新探测环境|
|show|从宿主bootstrap缓存取各rank结果，CLI拒绝展示只取首个rank的reason|rank0通过、rank1拒绝时可能只显示通用提示，具体原因要查看JSON；已用冻结CLI函数复现|
|全局dispatcher安装|quant.install、opaque_consumers.install等源码/签名守卫在配方循环外|失败可导致初始化整体失败，不会生成完整逐项不可用清单；不能承诺换版本只拒绝某项|
|postwrite三项|初始化检查路径/SHA；enable才经native.factory→NativeRegions→NativePostwriteLibrary执行CDLL和符号检查|list可用不能证明库能加载；加载/符号不兼容可能推迟到inject拒绝或错误。按请求记录为产品预检缺口|
|HCCL原生项|初始化实际TP组、源码、SHA、RTLD_NOLOAD预加载和符号检查|SHA/未预加载ValueError可逐项拒绝；缺符号等异常可能越过逐项捕获导致初始化失败|

源码依据均从rc1 ZIP里的最终安装wheel核对，不借用开发线实现；逐文件SHA在同名JSON。主要位置：fault_injection/b3/runtime.py初始化循环及enable；native.py configuration/factory；communication.py NativeHCCL；engines/native_regions.py；deployments/postwrite.py；dcatpfi_tools/b3_control.py bootstrap/command；b3_cli.py render。三处产品待办：list原因展示；show汇总拒绝rank；postwrite加载/符号预检前移。本轮不实现。

## 预检范围与验证

脚本读取架构、宿主Driver/Firmware安装记录、当前CANN记录、四个Python发行元数据、两个Native SHA，共10项。只用标准库元数据/文件读取，不导入torch或torch_npu，不调用npu-smi，不执行dlopen，不打开设备、不写原文件。未知和不同退出1，配置错误退出2。返回0不代表源码、算子、模型、TP/eager或ABI资格。

首轮真实环境发现vLLM发行元数据为0.26.0+empty，旧清单写0.26.0，脚本正确报差异；依据已验证镜像的实际读取结果补全清单，未采用后缀忽略或宽松匹配。首轮原件保留。最终124无设备容器：全10项一致退出0；不挂驱动/固件记录退出1；缺库目录退出1。容器network=none、无设备挂载且全部退出，Driver/Firmware仅两个version.info只读挂载。

本地6组CPU测试覆盖10项逐项不一致、10项逐项缺失、Version精确键、冲突记录、CANN当前路径优先及无设备导入。冻结CLI回放确认list不显示reason、show首rank原因及peer-only拒绝显示缺口。

## 文档与保留事项

使用说明新增2.2节，区分4个Native项和61个Python/张量项，解释四种环境变化、SHA与overlay边界。合入说明删除2.2末尾默认PATH转调段，以2.1 A/B方案为准。明确HCCL构建工具缺口，多镜像适配包流程归v1.1，不直接在0.30运行rc1。

未验证26.1.0驱动/CANN 9.1.0组合，也未验证910B3；需要部署方保存对应官方兼容表并完成现场实测。元数据匹配不替代这些检查。产品源码与库没有改动，未重跑NPU资格。

最终两包在全新目录及124无设备容器解压，全部包内SHA通过；从包内执行环境预检、四wheel离线安装、41个覆盖文件字节核对、65项CFE导出与合并均通过。20个文档Bash片段及脚本语法通过；使用说明21页、合入说明10页，已逐页检查。130个请求仍与原KIT字节一致。GitHub固定提交重新下载的两包、外层SHA文件及包内全部SHA均通过；记录见environment-package-download-verification-20261207.json。
