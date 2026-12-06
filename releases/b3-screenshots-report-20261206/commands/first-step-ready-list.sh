export B3_CONTAINER=dcat-b3-screenshot-text-20261206-01
export KIT=/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/deliveries/rc1-allprofiles-20261206/kit
export URL=http://127.0.0.1:18949
export SESSION="$HOME/b3-screenshots-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "$SESSION"
set -o pipefail
set -o noclobber
dcat() {
  docker exec -it "$B3_CONTAINER" python -m dcatpfi_tools.dcat_compat "$@" \
    --cfe /evidence/b3.cfe --registry-cli dcatpfi-b3-registry
}
clear
{
  printf 'B.3 rc1 | Qwen3.8 | A2 TP2 | 文本截图服务\n' &&
  curl -fsS --max-time 15 "$URL/health" && printf 'API health OK\n' &&
  curl -fsS --max-time 15 "$URL/b3/readiness" |
    jq -e 'select(.ready == true and .recovery_required == false) | {ready, mode, recovery_required}' &&
  dcat "list fault"
} | tee "$SESSION/public-text-ready-list.txt"
