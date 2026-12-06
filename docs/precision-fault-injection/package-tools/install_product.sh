#!/usr/bin/env bash
set -euo pipefail
: "${CODE_DIR:?请设置代码包解压目录的绝对路径}"
: "${INSTALL_WORK:?请设置新的解压目录，必须尚不存在}"
cd "$CODE_DIR"
sha256sum -c SHA256SUMS
mkdir "$INSTALL_WORK"
python -m zipfile -e "$CODE_DIR/product/blue-b3-text-rc1.zip" "$INSTALL_WORK"
python -m pip install --no-index --no-deps --no-compile "$INSTALL_WORK"/baseline/wheels/*.whl
python -m pip install --no-index --no-deps --no-compile "$INSTALL_WORK"/candidate/*.whl
python -c 'import dcatpfi_tools.b3_registry; import demoncat.runtime.vllm_ascend.worker_extension.b3_extension; print("PRODUCT_IMPORT_OK")'
printf '安装完成。继续按合入说明集成命令入口并启动服务。\n'
