# B.3 rc1 全组截图手册

以全组补充包 `screenshot-ready.json` 的 `status=READY` 和逐项记录为准。补充包引用原 rc1/c22，原标签和产品 ZIP 保持不变。`SCREENSHOT-LIST.md` 按文本、视觉、B8、8K、通信列出公开名和效果。

## 准备服务

负责人确认开始截图后，文本56项沿用原rc1文本启动配置。其余9项按 w24 已验证的组合配置启动：A2 卡 2/5、Qwen3.8 W8A8、vLLM 0.26、TP2、eager、daily 模式；开启视觉塔，context=8192、batched tokens=8192、max-num-seqs=8、block-size=128、关闭 prefix cache、processor cache=0；加载 c22 HCCL 库，关闭 logits 采集。视觉、B8、8K、通信可在同一个服务里依次截图，不必逐组加载模型。

窗口不超过两小时。启动前检查磁盘、端口和 gyl_test 占卡情况；结束按标准 clean、审计、停本任务容器并撤销隔离。源码、镜像、CANN 原路径只读挂载、Native SHA 和启动实参见补充包的 `checks/validated-launch.json`、`checks/validated-launch.sh`。截图服务尚未启动时，不向验证服务追加手工请求。

服务就绪后把实际值填入同一个 shell；`KIT` 指向全组补充包解压目录，产品安装仍使用原 rc1 ZIP。

```bash
export B3_CONTAINER=<截图容器名>
export KIT=<全组补充包解压目录>
export URL=http://127.0.0.1:<截图端口>
set -o pipefail
dcat() { docker exec -it "$B3_CONTAINER" python -m dcatpfi_tools.dcat_compat "$@" --cfe /evidence/b3.cfe --registry-cli dcatpfi-b3-registry; }
dcat "list fault"
```

第一张截服务就绪和 list。蓝区模拟 dcat 走 CFE/registry；不覆盖 B.2 的 dcat。用清单中的公开名，视觉计算精度只列一次 `vision.compute_precision`。

## 每一项的截图顺序

下面只更换 `NAME`。每项创建新目录，保留全部原件。

```bash
NAME=vision.spatial_padding
OUT="$HOME/b3-screenshots/$(date +%Y%m%d-%H%M%S)-$NAME"
mkdir -p "$OUT"
dcat "show $NAME"
python3 "$KIT/tools/infer_sequence.py" "$NAME" --kit "$KIT" --url "$URL" --output "$OUT" --stage baseline
```

截基线回答。视觉项同时保留输入图片；B8 展示八个 choice，按 index 对齐。请求脚本自动选择已验证的接口，按 4 token → 8 token 顺序执行，最后显示已证实有变化的那轮。

```bash
dcat "inject $NAME"
```

A 图：show 的名称、作用、位置，以及 inject 成功回显。

```bash
python3 "$KIT/tools/infer_sequence.py" "$NAME" --kit "$KIT" --url "$URL" --output "$OUT" --stage fault
dcat "query $NAME"
```

B 图：故障回答和 query 的请求数、调用数、失败数。与基线对比展示变化。`finish_reason=length` 是 token 上限截断，本身不证明故障；`NONFINITE_RESULT` 按真实结构化异常截图。

```bash
dcat "clean $NAME"
python3 "$KIT/tools/infer_sequence.py" "$NAME" --kit "$KIT" --url "$URL" --output "$OUT" --stage restored
python3 - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1])
def answer(x):
    return [(c['index'],c.get('text',c.get('message',{}).get('content')),c.get('token_ids'),c.get('finish_reason'))
            for c in sorted(x.get('choices',[]),key=lambda c:c['index'])]
for n in (4,8):
    a=json.loads((p/f'baseline-{n}.json').read_bytes())
    b=json.loads((p/f'restored-{n}.json').read_bytes())
    assert a.get('choices') and b.get('choices') and answer(a)==answer(b),'恢复回答不一致，停止下一项'
print('4 token 和 8 token 恢复回答均与基线一致')
PY
```

D 图：clean 已完成、恢复回答和一致性结果。完成后再换下一项。若命令中断，保留目录并检查 query/clean；不要在原目录重发故障请求。工具拒绝覆盖原件。

## 各组请求

|组|保持的实测输入与执行顺序|截图重点|
|---|---|---|
|文本|固定题目，4 token 后 8 token|回答变化或结构化非有限值|
|视觉|包内原图片、chat 接口；每条请求前清空 encoder cache|同一图片的基线、故障、恢复回答|
|B8|一次请求携带原八题；4 token 批次后 8 token 批次|按 choice index 展示八题，不能拆成串行八次|
|8K|保留实测长前缀，输入约 4659–4678 token|跨 4096 阈值的原始请求及回答变化|
|通信|使用预加载 HCCL 库的同一实例，逐项开启和关闭|入口和原生两个公开名分别截图|

故障开启后不要插入其他业务请求或跳过 4 token 请求；稀疏选点与调用序号有关。图片 cache reset 是这组截图的请求准备步骤，确保视觉塔真实执行。

## 效果与证据范围

此次截图展示清单里已验证的“回答变化”或“非有限值”。完整回归的 logits 逐位恢复、消费证明和双 rank 审计另附报告；日常截图只对本次回答进行恢复比较。需要 NLL/PPL 时再单独运行 B.3 效果工具，不把 B.2 的旧命令直接套用。

完整原件归档和 SHA 位于补充包检查记录。67 项验收登记、参数开放和 LATEST 切换不属于本次交付。
