# P5-A 黄区审视材料（独立补充，不改冻结包）

基线标签 blue-q38-a2-v1-rf-p5-20261202，发行提交12a56f25dfc60639988eabebef48a3d8dc8d9a46。P5-A主ZIP SHA256 4e284b76dc066877a6f4567163b59bf70810b8a1aba0504952f5d1f7e6e27ee7。该目录是在原标签之后独立添加；原ZIP、manifest和标签保持不变。

黄区先用自己的 dcat ELF，按验收许可模式核对命令解析、cfe和返回码。这里的 actual-output 是蓝区真实服务通过已安装Python dcat-compat取得的原始输出，不代表黄区ELF已验证。all/class 的本地静态解析样例与服务资格分开标注。正式登记路径待R7/P5-B，不能把当前离线registered.cfe当成外部/持久免许可可用证明。正式版本切换登记和CFE文件，命令语法保持；如有变化会更新本目录。

## 命令（在黄区 dcat 的命令输入位置使用）

```text
list fault
list fault (all) values (true)
list fault (class) values (A.precision)
show 18.api_half
inject 18.api_half
query 18.api_half
query fault
clean 18.api_half
```

用 list 返回的精确class和机制名。v1无数值参数；有参数返回2。蓝区等价入口 `dcat-compat '命令全文' --cfe acceptance.cfe`；黄区ELF如何加载配置遵循黄区自身入口，不能照搬Python的选项。

## CFE

section 为 `m` 加机制名UTF-8字节的十六进制。例如18.api_half为m31382e6170695f68616c66。mechanism字段仍为原名。随附acceptance.cfe是实际导出原件；registered.cfe仅用于格式预审。

```ini
[ m31382e6170695f68616c66 ]
mechanism = 18.api_half
socket_arg =
session_arg =
check_arg =
param_args =
json_arg =
+ = dcatpfi-registry enable $mechanism$ #socket_arg# #session_arg# #check_arg# #param_args#
? = dcatpfi-registry status $mechanism$ #socket_arg# #session_arg# #json_arg#
- = dcatpfi-registry disable $mechanism$ #socket_arg# #session_arg#
```

`$var$`是必需字段，缺失返回2，使用shell单参数引用；`#var#`是可选参数片段，未定义替换为空串，来自可信CFE而非用户输入。模板只允许程序dcatpfi-registry。param_args保持空，不能借模板绕过固定变体。默认通过DCAT_SOCKET、DCAT_L3指定socket和登记文件。数字行别名有多候选时必须先选择明确变体。

## 返回码

|码|含义|
|---|---|
|0|命令成功；查询成功不代表注入已验收|
|2|语法、缺参数、v1不支持自由参数|
|4|契约拒绝、未登记、重复注入/关闭等，保留body拒绝码|
|5|传输、服务异常或损坏响应，不能当作预期负例|
|101|兼容前端映射为4；其余非0/2/4错误映射5|

注入成功后必须实际提交推理请求、query、clean、核对两rank恢复和audit=0。重复inject/clean的exit4原件在actual-output中。

## 可信接入、两种L3

Worker模型加载完成后、执行线程本地调用 `configure_deployment_acceptance(worker, source=..., authorize_operator=...)` 建立authority。source绑定实际制品来源；authorize_operator由宿主鉴权提供，不接受用户RPC替换。核心路径调用 `configure_product_bootstrap(worker, source=..., authorize_operator=..., paths=[可信部署JSON], canary_tokens={...})`。路径本地固化；随后bootstrap RPC仅允许configure/permit/remove_permit和固定字段。

固定Qwen外部/持久catalog：本地 `qwen38.bootstrap.bind(worker, authority=authority, product_operator=..., persistent_operator=...)`；受权configure字段严格为 mechanisms、censuses、canary_tokens、native_library、native_sha256。censuses必须真实逐rank区域；不能构造假范围。

验收模式：profiles使用PRODUCT_ACCEPTANCE_ONLY，可信侧configure后安装permit（operator、mechanisms、attempt、source_manifest_sha256），宿主创建ProductClient或PersistentProductClient和可信session socket。设置DCAT_L3指向acceptance-l3.json、CFE用acceptance.cfe；clean后drain、恢复验证、detach、remove_permit、逐rank audit。CLI不创建authority/socket、不管理NPU进程。

正式登记模式目标：可信初始化装载精确实现/环境对应的FORMAL_PASS审查记录及准入记录，profile为PRODUCT_REGISTERED；宿主DCAT_L3指向正式L3，CFE用registered.cfe，不安装验收permit。仅改DCAT_L3不能赋予Worker权限。P5-A尚未完成所有类别免许可运行，当前请只审查格式；R7/P5-B给出经实测的正式bootstrap与加载命令。

## 环境

完整原始environment.json随附。A2 Ascend910B4、卡2/5、TP2、eager；驱动25.5.0.b060、固件7.8.0.5.201、CANN9.1.0；镜像sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702。torch2.10.0+cpu、torch_npu2.10.0.post4、vLLM运行版本0.26.0（distribution0.26.0+empty）、vllm-ascend0.26.0rc1。

Qwen3.8-27B-W8A8：config SHA191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab；量化描述SHAae7835acbab2264a4e9940e1b45507fdc80be75b527fec2dbc21f0701c7c178b；quant_model_weights.safetensors.index.json SHA939c73d639e0ad8b758e7d9f17b282b0d2ce5fbc39ce751fbd2b49ef508cbe92。A2证明不能登记成黄区A3资格。

补充校正：正式格式原件实际文件名为registered.cfe和l3.json，本版一并附上；它们仍不是免许可运行的证明。query fault的CPU无会话输出返回5，真实全会话query须黄区在其socket上核对。
