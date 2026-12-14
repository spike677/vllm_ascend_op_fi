# 黄区管理员取件与安装

材料只从 [项目 GitHub](https://github.com/spike677/vllm_ascend_op_fi) 获取。原件留在现场，向负责人回传文字。rc1 文本产品和 V4 八卡验证包分别使用干净容器，不能混装。

## rc1 文本产品

宿主机使用新的工作目录。以下取件点是 12 月 7 日的代码包。环境预检另用本次交付提交中的脚本，旧 ZIP 保持原样。先将 REVIEW 设为负责人提供的本次完整提交号。

```bash
set -euo pipefail
: "${REVIEW:?填写本次交付的40位提交号}"
repo=https://github.com/spike677/vllm_ascend_op_fi.git
git clone --branch codex/blue-v11-contracts-20261207 --single-branch "$repo" review
git -C review checkout --detach "$REVIEW"
test "$(git -C review rev-parse HEAD)" = "$REVIEW"
curl -fL https://raw.githubusercontent.com/spike677/vllm_ascend_op_fi/d09ecc1f966f50aefaf9d75587e0f717ae583ba1/releases/demoncat-pfi-rc1-20261207/demoncat-pfi-rc1-code-20261207.zip -o code.zip
echo 'f756c6814466f71d33c95472ffd460370d5282f607f2253462c26350669ce102  code.zip' | sha256sum -c -
mkdir code
python3 -m zipfile -e code.zip code
(cd code && sha256sum -c SHA256SUMS)
```

把 code 和 review 只读挂至 /code 与 /review，另给新容器一个空的 /work。进入目标容器执行以下命令。使用镜像自带的 Python。框架包按 RECORD 所列源码和二进制内容核对，版本仅供追溯。驱动、固件、CANN 安装信息和 Native 文件另行核对。

```bash
set -euo pipefail
cd /work
export CODE_DIR=/code INSTALL_WORK=/work/rc1
PYTHON=python bash /review/docs/precision-fault-injection/package-tools/check_environment.sh \
  --requirements /code/runtime-requirements.json --native-dir /code/native \
  --package-content /review/docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/rc1-content.json --json | tee preflight.json
bash /code/scripts/install_product.sh
```

预检不一致或缺项时停止安装，回传字段、期望和实际 SHA、退出码。安装脚本会先验包，依次离线安装内层 baseline 和 candidate wheel，最后应看到 PRODUCT_IMPORT_OK。保留完整命令和文件校验结果。

## V4 验证包

独立取件点为 yellow-kit-v4-r2，提交 12b837d1700fcc95bfd49814ee3bf418fe71a52e。此包仅做八卡开发验证。按 [分阶段说明](yellow-kit/README.md) 选择对应标签与镜像，先核对 SHA256SUMS 自身，再验包内文件。本次查询远端只找到 yellow-kit-v4-r2。V4.1 等对应标签和完整提交发布后再取件。

```bash
git clone --branch yellow-kit-v4-r2 --depth 1 https://github.com/spike677/vllm_ascend_op_fi.git trial
test "$(git -C trial rev-parse HEAD)" = 12b837d1700fcc95bfd49814ee3bf418fe71a52e || exit 1
cd trial/docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/yellow-kit
echo '13af058c15419d5d256935db8db7cf21fe30fee9d538125ca448b8ec2698e31d  SHA256SUMS' | sha256sum -c - && sha256sum -c SHA256SUMS || exit 1
```

offline 和 tools 阶段由 stage.py 校验并离线安装四个 wheel，plain 阶段保持裸服务。回传标签、提交、镜像 ID、脚本校验、退出码和 FORMAT 至 EVIDENCE_SHA256 原文。八卡控制、A3 专用分支、真实权重加载与效果在现场验证。不要回传模型、日志包、源码或二进制。
