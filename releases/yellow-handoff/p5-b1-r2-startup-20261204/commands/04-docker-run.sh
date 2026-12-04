#!/bin/bash
set -euo pipefail
echo '123d67c313f743e5d6f2e856f40c24d5edac376975cf0a7a1019e079b4171480  /home/dcat-q38-full-20261201/manual-mapped-runtime/libascendcl.so
7bc2b610dff552df2f114c95701156b4aba43ffcba24e06e3c249e1cf57bbc21  /home/dcat-q38-full-20261201/manual-mapped-runtime/libruntime.so' | sha256sum --check
docker run -d --runtime runc --name dcat-r2-manual-text-20261204-01 \
 --label dcat.task=q38-full --network host --cpus 12 --memory 64g --shm-size 4g \
 --device /dev/davinci2 --device /dev/davinci5 --device /dev/davinci_manager \
 --device /dev/devmm_svm --device /dev/hisi_hdc \
 -v /opt/dcatpfi-r2/config/text/startup-policy.json:/startup-policy.json:ro \
 -v /opt/dcatpfi-r2/release:/release:ro \
 -v /home/models/Eco-Tech/Qwen3.8-27B-w8a8:/model:ro \
 -v /opt/dcatpfi-r2/ops:/manual:ro \
 -v /opt/dcatpfi-r2/ops/logs:/service-logs:rw \
 -v /opt/dcatpfi-r2/row6-evidence:/row6-evidence:rw \
 -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
 -v /usr/local/dcmi:/usr/local/dcmi:ro \
 -v /dev/null:/etc/ld.so.preload:ro \
 -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
 -v /home/dcat-q38-full-20261201/manual-mapped-runtime/libascendcl.so:/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libascendcl.so:ro \
 -v /home/dcat-q38-full-20261201/manual-mapped-runtime/libruntime.so:/usr/local/Ascend/cann-9.1.0/aarch64-linux/lib64/libruntime.so:ro \
 -e PYTHONDONTWRITEBYTECODE=1 --entrypoint bash \
 sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702 \
 -c 'exec sleep infinity'
docker inspect dcat-r2-manual-text-20261204-01 > /opt/dcatpfi-r2/ops/docker-inspect.json
