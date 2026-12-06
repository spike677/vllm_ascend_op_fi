export B3_CONTAINER=dcat-b3-screenshot-combined-20261206-01
export KIT=/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/deliveries/rc1-allprofiles-20261206/kit
export URL=http://127.0.0.1:18952
export SESSION="$HOME/b3-screenshots-combined-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "$SESSION"
set -o pipefail
set -o noclobber
dcat() {
  docker exec -it "$B3_CONTAINER" python -m dcatpfi_tools.dcat_compat "$@" \
    --cfe /evidence/b3.cfe --registry-cli dcatpfi-b3-registry
}
clear
{
  printf 'B.3 rc1 | Qwen3.8 | A2 TP2 | 组合截图服务（视觉 / B8 / 8K / 通信）\n' &&
  curl -fsS --max-time 15 "$URL/health" && printf 'API health OK\n' &&
  curl -fsS --max-time 15 "$URL/b3/readiness" |
    jq -e 'select(.ready == true and .recovery_required == false) | {ready, mode, recovery_required}' &&
  dcat "list fault"
} | tee "$SESSION/public-combined-ready-list.txt"
