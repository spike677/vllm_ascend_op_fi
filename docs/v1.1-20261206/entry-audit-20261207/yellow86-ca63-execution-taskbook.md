> 2026-12-08 审批调整：本版已撤回待审，不可下发或执行。先完成 0.30 同镜像无设备源码守卫检查及 A2 驱动兼容评估，再修订候选、方案和任务书报批。旧准备包仅保留为审查原件。ca63 的 A2 0.26 回归继续，仅代表同环境回归稳定性。

# 黄区 .86：ca63 两窗口执行任务书（待负责人批准，未发送黄区）

R1 21/21、R2 8/8 已在同一ca63候选独立复核通过。准备包SHA256为 `cd09420e9329922f6d4a8a492db5dd096e8bd4b98664ba546b3ea76c9024bf22`，4724992字节。本文件尚未批准执行。现场任务只在负责人转交并批准后执行；不改 rc1、LATEST，不授予 L3。只使用物理卡4/5，其他服务不动。

## 取件与固定身份

分支 `codex/blue-v11-contracts-20261207`。源码提交 `1aa0d59d5c585949a3f33d82b90e7861a00b3c19`，候选 ca63，共465文件。交付包放在 `deliveries/v11-ca63-yellow86-preparation-20261208/`，最终包名和SHA见同目录 `DELIVERY.json`。批准消息将给出交付提交号，取件时固定该提交，不使用移动标签。

```bash
set -euo pipefail
export DELIVERY_COMMIT='填写负责人批准的交付提交号'
export WORK=/var/tmp/dcat-ca63-yellow86
export MODEL='填写本机只读Qwen3.8-27B-W8A8模型目录'
test -d "$MODEL"
mkdir -p "$WORK"
git init --bare "$WORK/blue-source.git"
git --git-dir="$WORK/blue-source.git" fetch --depth=1 \
  https://github.com/spike677/vllm_ascend_op_fi.git "$DELIVERY_COMMIT"
git --git-dir="$WORK/blue-source.git" cat-file -e "$DELIVERY_COMMIT^{commit}"
git --git-dir="$WORK/blue-source.git" archive "$DELIVERY_COMMIT" \
  deliveries/v11-ca63-yellow86-preparation-20261208 | tar -x -C "$WORK"
cd "$WORK/deliveries/v11-ca63-yellow86-preparation-20261208"
sha256sum -c SHA256SUMS
tar -xzf yellow86-ca63-preparation.tar.gz -C "$WORK"
export BUNDLE="$WORK/yellow86-ca63"
cd "$BUNDLE"
sha256sum -c SHA256SUMS
```

必须核对三项固定SHA：

|制品|SHA256|
|---|---|
|source-manifest.json|`5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`|
|ca63 wheel|`c0b9c31a5e58101360bb5f4b3689de590cb36b1de63485fadefd64132e1eb574`|
|原始源码/测试包 input.tar.gz|`56df22c2ba48213df08995e0d16a73f5f5f7d13d037e2dbe1c42131c14bdc5e7`|

包带三份基础wheel和ca63 wheel，均保留A2实际使用字节；不在宿主覆盖现有安装。外部执行辅助脚本不属于465文件候选身份，不修改Worker或配方。

## 第0步：预检

使用宿主Python 3.10或更高版本。所有输出在任务目录，模型目录只读，不能在其中创建文件。

```bash
cd "$BUNDLE"
mkdir -p "$WORK/precheck"
python3 --version
npu-smi info | tee "$WORK/precheck/npu-private.txt"
df -h /home "$WORK" | tee "$WORK/precheck/disk-private.txt"
python3 - <<'PY'
import shutil,socket,subprocess
assert shutil.disk_usage('/home').free >= 10*1024**3, 'HOME_FREE_BELOW_10_GIB'
s=subprocess.check_output(['npu-smi','info'],text=True)
assert all('No running processes found in NPU %s'%i in s for i in (4,5)), 'CARDS_NOT_IDLE'
with socket.socket() as p:p.bind(('127.0.0.1',19374))
print('CARDS_4_5_PORT_19374_DISK_PASSED')
PY
docker image inspect --format '{{.Id}}' quay.io/ascend/vllm-ascend:v0.30.0
python3 tools/yellow86_ca63_model_preflight.py "$MODEL" "$WORK/precheck/model-all-files.json"
```

镜像必须为 `sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db`。模型预检逐文件计算SHA；读取实际权重索引，核对10个分片的完整SHA集合，记录文件名对应关系。原文字回执没有分片文件名，所以不凭“第几个”推断文件名。其他模型文件也全部登记，不能只比较config。

无设备版本检查：

```bash
docker run --rm --runtime runc --network none --entrypoint python \
  sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db -c '
import importlib.metadata as m,json,sys
expected={"vllm":"0.30.0","vllm-ascend":"0.30.0","torch":"2.10.0+cpu","torch-npu":"2.10.0.post7","transformers":"5.14.1"}
actual={n:m.version(n) for n in expected}
print(json.dumps({"python":sys.version,"software":actual},indent=2))
assert actual==expected and sys.version_info[:3]==(3,12,16)
' | tee "$WORK/precheck/software.json"
```

另保存驱动26.1.0、固件9.0.0.6.200、CANN9.2.1（inner V100R001C12SPC002B201）的现场版本原件。任何版本/模型/镜像身份差异先回报，不能改预期SHA继续。卡忙、端口占用、空间不足时不启动，也不停止别人的进程。

## 普通服务基线

```bash
python3 tools/yellow86_ca63_window.py baseline \
  --root "$BUNDLE" --model "$MODEL" --evidence "$WORK/windows/baseline" \
  --approved-by-owner
```

启动器只映射物理4/5，容器内 `ASCEND_RT_VISIBLE_DEVICES=0,1`，不使用privileged。普通服务保持TP2/eager、8192长度及prefill、max-num-seqs=1、显存比例0.8、seed42、关闭prefix cache和async scheduling。发送 `Reply with the word OK.`，4 token、temperature=0、非流式，保存完整请求及响应；与只读回执的 `\n\nOK` 核对。结束后自动停止本任务容器，保存卡位/退出回执。

普通基线失败不开始候选窗口。不要用注入服务的输出代替普通基线。

## 离线安装和两个独立窗口

安装发生在每个新容器内：先离线安装包内三份基础wheel，再安装ca63 wheel，使用 `--no-index --no-deps --no-compile`；不修改镜像或现有服务。`rc1_identity.py` 核对每个实际安装模块的字节和模型全部文件。Worker的路径由启动器设置：清除旧PYTHONPATH后加载镜像原有CANN环境，候选从site-packages导入；不把候选源码或只读kit放进Worker路径。

蓝区0.26验证为了处理原镜像overlay问题，挂回了同镜像原字节CANN库；黄区0.30本次不照搬蓝区9.1库挂载，使用本镜像9.2.1原有环境。如果现场出现库路径问题，停止并回传，不替换库、不升级CANN。

R1：C01/C02+C04/C05/C07，模块13+量化8，共21名。

```bash
python3 tools/yellow86_ca63_window.py R1 \
  --root "$BUNDLE" --model "$MODEL" --evidence "$WORK/windows/R1" \
  --approved-by-owner
```

R2：C32–C35，权重8名。R1完成标准清理且无共享恢复失败，确认窗口关闭后执行；启动器还会检查这些前置回执。

```bash
python3 tools/yellow86_ca63_window.py R2 \
  --root "$BUNDLE" --model "$MODEL" --evidence "$WORK/windows/R2" \
  --approved-by-owner
```

两窗口均max-num-seqs=8；相较普通基线由1改8，满足B8。其他推理参数保持。每次新进程重建底座和实际绑定，绝不导入蓝区PASS。R2需重新采模块/量化消费证据及参数证据，但只执行权重8项故障。

每名的顺序固定：基线→正式registry inject→真实消费观测和故障请求→query→标准clean→新恢复请求→双rank审计。inject内M2请求是第一条故障请求，不重放、不重置选点计数。请求使用包内c22原文、顺序、seed；通常8题×4/8token，B8为两轮各8请求，按choice index对齐。

模块和量化逐目标applied=consumed>0且failed=0；权重applied>0、consumed>0且failed=0。LM-head非归属rank零写入须通过现场词表分片证明。权重同时核对原始、故障、恢复的真实参数字节SHA，不用私有缓冲区试验代替真实恢复。

同一实例恢复回答和完整logits必须与其基线逐位相同，双rank审计归零。与A2/c22的跨软件栈差异逐项写入 `c22_equal`，不能当成黄区故障/恢复已通过；最终结论等待原件独立复核，不授予L3。

## 停止、清理与回传

单项失败先记录首次原因、停止新请求、标准clean、双rank归零、health正常、完整恢复对照通过后，才允许下一项；不自动修复或改变配方。失败项仍记失败。缺rank、clean失败、状态不明或共享控制/恢复失败，停止整个窗口，不启动下一窗口。单窗口总上限7200秒；执行器在剩余时间不足时结束测试，尝试标准clean，随后只停止本任务容器，保留原件。

结束后检查：

```bash
python3 - <<'PY'
import json,os,pathlib
root=pathlib.Path(os.environ['WORK'])/'windows'
for g in ('baseline','R1','R2'):
 p=root/g/'window-result.json'
 if p.exists():print(g,json.loads(p.read_bytes()))
PY
npu-smi info
```

回传清单：全部安装/模型/软件清单、普通基线、两个窗口的启动公开参数、当前进程绑定、逐项show/inject/query/clean回执、全部请求响应和logits哈希、观察器summary及所有pages、词表分片与ACL恢复原件、审计/健康/清理回执、首次失败及差异表、逐文件SHA和整包SHA。分别报告历史A2累计61/65、蓝区单一ca63计数、黄区本进程可开启数；窗口关闭后黄区可开启为0/65。

去身份信息：IP、主机名、用户名、工号不得进入普通回传包。`*-private.*` 留在黄区原件目录，回传公开启动文件和脱敏副本。事件页和证明JSON不能直接改字节后沿用原SHA；如其中发现身份字段，保留原件、另出脱敏副本及新SHA、说明映射和对应原SHA，先请负责人决定可回传范围。rank、owner关联、函数/算子名、张量形状、数值/证据SHA等验证字段不能丢。不得声称脱敏副本仍是原始字节。

原件留黄区；由负责人转交已批准的回传包，蓝区只接收分析，不主动连接黄区安装或注入。
