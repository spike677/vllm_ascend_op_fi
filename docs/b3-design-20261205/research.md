# 第0步：公开实现源码核查

2026-12-05；源码下载到主工作区 `.codex-tmp/b3-research/`，未安装第三方依赖、未执行其模型或脚本。分支默认 HEAD 由下载时 Git 记录，不能把上游可变分支名当发行身份。文件 SHA、仓库 URL、提交号及 GoldenEye 的锁定子模块见 source-manifest.json；清单同时记录工作树字节SHA与Git原始blob/内容SHA，避免Windows换行转换混淆。

| 项目 | 此次实际下载提交 |
|---|---|
| PyTorchFI | `1acb34294c5aaa2618e892be6a7c1d31ae9b8cfe` |
| TensorFI | `2f5a8d5d0846581f82ead5420d984558399fd6f0` |
| BinFI | `a4367c9e7610f9c31fb7663655b584ab71a96fdf` |
| GoldenEye | `6ecd77a3d76ecd79274fdff59f00a5cc4ba223d6` |

许可证文件头核对：PyTorchFI为University of Illinois/NCSA；其余三个根仓库为MIT。此处只记录源码随附身份；没有把依赖/子模块许可证等同于根仓库，也没有将上游代码加入产品。

| 项目与已核对源码 | 实际原语 / 目标 | 选点 | 关闭与恢复 | 对 B.3 的意义 |
|---|---|---|---|---|
| [PyTorchFI](https://github.com/pytorchfi/pytorchfi)；`pytorchfi/core.py:155,220,315`、`weight_error_models.py`、`neuron_error_models.py:155` | 权重或前向神经元值替换、自定义变换、随机值、权重置零；single_bit_flip_func 对按层范围归一化的有符号整数表示翻位，再映回浮点。此次所核主分支没有据此证明梯度故障支持 | 层编号、batch、张量维度索引，初始化前向得到形状 | 权重/神经元 declare 对原模型 deepcopy；reset 移除 hooks、丢弃 corrupted model。不是在线服务逐字节回滚协议 | 可借鉴位置与变换分离；27B 服务不能直接照搬整模型 deepcopy |
| [TensorFI](https://github.com/DependableSystemsLab/TensorFI)；`TensorFI/faultTypes.py:10–170`、`fiConfig.py:120`、`tensorFI.py:23,138` | graph 算子输出标量/张量的随机替换、置零、随机元素替换、元素/张量 bit fault | YAML 指定算子类型、概率及注入模式；session.run 映射到带故障的图 | turnOffInjections 转回原图执行，done 恢复原 session.run；未证明已被故障污染的持久状态自动回滚 | 图分流不是字节快照恢复；只能借鉴算子选点/模式分离 |
| [BinFI / TensorFI-BinaryFI](https://github.com/DependableSystemsLab/TensorFI-BinaryFI)；`TensorFI/faultTypes.py:191,248,311,460,471` | TensorFI 基础故障，加 binaryBitFlip、sequentialBitFlip；对象仍为算子标量/张量 | 根据上一轮 SDC 结果二分选择位，或顺序遍历；不是一种新的张量目标 | 沿用 TensorFI 图/会话路径；搜索状态由 initBinaryInjection/sequentialFIinit 重置，不等价于权重/KV恢复 | 借鉴离线敏感位搜索；日常服务不能把多次试错搜索塞进 inject |
| [GoldenEye](https://github.com/ma3mool/goldeneye)；`src/goldeneye.py:77,177,215,259`、`num_sys_class.py`；锁定 PyTorchFI 子模块 `eb94ea001734cd6b9e725213eccac1ebcc49ff1e` | 层输出的定点/浮点/BF16/可设指数尾数位/块浮点/AdaptivFloat 仿真、选位翻转、共享数值元数据扰动 | PyTorchFI 的层/batch/坐标，格式位和层范围 | 输出 hook 改写；底层旧 PyTorchFI declare 在副本模型上装 hook。未找到在线 TP/KV恢复协议 | 借鉴格式定义和原语复用；其 CUDA/QPyTorch 仿真不能直接作为 Ascend 原生格式实现 |

重要源码区别：TensorFI/BinFI 的相关 bit 实现会把数值分为整数/小数的二进制表达再加减位权，不应直接描述成 IEEE 内存的指数位/尾数位翻转。B.3 必须按真实 dtype 位布局实现；GoldenEye 的格式仿真也要与“物理存储 bit flip”分开命名。

四个项目均未提供本任务所需的完整证据：多 rank 原子启停、请求/页面代际、在线 KV 恢复、恢复失败 readiness 隔离。不能因使用同一原语就继承其可靠性或本产品资格。对梯度、数据集改写、索引误址、专家丢弃等未在已审入口看到的能力，不从 README 广告推断支持。

## 二次核查：哪些能复用，哪些只是名字相似

| 本任务要的能力 | 源码核查结果 | 采用方式 |
|---|---|---|
| 缩放、偏移、常数、置零、随机值 | PyTorchFI 有替换/回调和权重置零；TensorFI 有随机替换/置零。随机替换不是加性噪声 | 自己定义纯张量原语，不把可传任意 callback 说成已内建所有原语 |
| 符号/指数/尾数位操作 | PyTorchFI 示例是量化整数位翻转；TensorFI/BinFI 是数值二进制展开；GoldenEye 有自定义格式位表示 | 统一定义 bit 编号、dtype、端序、NaN payload；逐格式验证，不能直接复制为 NPU 内存位操作 |
| NaN/Inf、固定置位0/1 | PyTorchFI 值替换接口可以传特殊值；所核 helper 并无完整的本任务专用目录。TensorFI 的标准故障枚举未提供完整目录 | “能通过扩展实现”与“已内建”分开；B.3 自己提供显式原语 |
| 精度与舍入 | GoldenEye 提供多格式仿真；PyTorchFI 定点位翻转依赖层范围；TensorFI/BinFI 不是完整量化框架 | 可借鉴 GoldenEye 分层；fp8 E4M3/E5M2、int4 packing 与 BF16 位舍入仍需独立规范 |
| 索引错读/写错页/专家丢弃 | 审阅入口中未找到本任务需要的现成协议 | 不宣称支持；保留本产品的真实站点和请求归属层 |
| 开关与恢复 | PyTorchFI 副本/移除hook；TensorFI/BinFI切回原图；GoldenEye借用旧 PyTorchFI | 只能借鉴启停界面，不能取代持久权重字节恢复、KV页代际与跨rank审计 |

兼容性核查：PyTorchFI 的 requirements 固定 torch 1.10.0/torchvision 0.11.1；TensorFI 使用 Python 2 语法、`has_key` 和 TF `py_func`；GoldenEye 数值模块导入时调用 C++/CUDA extension load，变换中还有 `.cuda()` 与 `torch.cuda.empty_cache()`。这些是阻止直接接入现有 Ascend 服务的具体源码证据。GoldenEye README 提到的根目录 requirements.txt 在此次提交中不存在，不能照 README 直接认定安装链完整。

本轮没有运行第三方测试，也没有得出“开源实现比 B.2 快”的实测结论。完整固定提交链接见 [source-links.md](source-links.md)。优先借鉴 GoldenEye 的数值格式分层、PyTorchFI 的目标/变换分离；BinFI 的搜索只适合离线研究；TensorFI 的图分流不作为 vLLM 动态接线方案。

## DemonCAT 来源边界

已检索 `DemonCAT FaultInjector`、`DemonCAT fault_type.py`、`DemonCAT github SourceCode fault`，未定位到可验证的目标公开仓库；这不是证明源码不公开。此项依据负责人指定存档 `D:/CodexArchives/20261205/DemonCAT与蓝区PFI的注入和推理耗时对照.md`，身份见 manifest，标为“提供方描述，未取得实现”。

该材料描述 FaultInjector 保存原始参数后做位翻转、NaN、Inf、置零、反激活、精度损失，再重载原参数；同时说明 dcat 返回快可能只是配置落盘或后台任务启动。它与 Qwen3.8 在线 TP2 没有同条件计时对照，不能把“毫秒级配置写入”当成本产品 inject 目标的实测依据。材料中的定制 PyTorchFI 分支也不能与本次下载的主分支混为一谈。

供负责人转交的待补清单（本轮不直接联系黄区）：

1. `SourceCode-master/Linux/User/AI_Frame/fault_injection.py`、`fault_type.py` 及其本地导入依赖。
2. `mindFI_model_proc_param`、对应配置样例、启动/恢复入口；原语参数和恢复范围的文字契约。
3. 定制 `pytorchfi-hi-devel/pytorchfi/core.py`、error models、`fault_injection_inference.py`；特别是梯度/权重 hook 与公开分支的差异。
4. 仓库 URL（若可公开）、commit、逐文件 SHA、许可，以及计时起止点和真实负载说明。

本设计仅借鉴接口分层和已核实算法，不复制上游源码进产品。后续若复用代码，先做许可证/归属清单并独立审查，不把第三方项目放进运行时依赖。
