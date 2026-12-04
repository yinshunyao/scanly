#!/usr/bin/env bash
# 注册推理服务开机自启。优先 systemd；否则 cron；再否则 AutoDL /etc/autodl.sh。
# 用法（在目标机、已部署代码后）：
#   bash /root/autodl-tmp/scanly/defects/predict/supervisor/install-autostart.sh
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CONF="${HERE}/supervisord.conf"
UNIT_SRC="${HERE}/scanly-predict.service"
SUPERVISORD="${SUPERVISORD:-/root/miniconda3/bin/supervisord}"
SUPERVISORCTL="${SUPERVISORCTL:-/root/miniconda3/bin/supervisorctl}"
MARKER="scanly/defects/predict/supervisor/supervisord.conf"

if [[ ! -f "$CONF" ]]; then
  echo "missing $CONF" >&2
  exit 1
fi
if [[ ! -x "$SUPERVISORD" ]]; then
  echo "missing supervisord: $SUPERVISORD" >&2
  exit 1
fi

# 先保证当前实例在跑
if ! "$SUPERVISORCTL" -c "$CONF" status >/dev/null 2>&1; then
  "$SUPERVISORD" -c "$CONF"
  sleep 2
fi
"$SUPERVISORCTL" -c "$CONF" status || true

if command -v systemctl >/dev/null 2>&1 && systemctl is-system-running >/dev/null 2>&1; then
  cp "$UNIT_SRC" /etc/systemd/system/scanly-predict.service
  systemctl daemon-reload
  systemctl enable --now scanly-predict.service
  systemctl status scanly-predict.service --no-pager | head -20
  echo "registered: systemd unit scanly-predict.service"
  exit 0
fi

START_LINE="[ -x ${SUPERVISORD} ] && ${SUPERVISORD} -c ${CONF}"

if command -v crontab >/dev/null 2>&1; then
  TMP="$(mktemp)"
  crontab -l 2>/dev/null | grep -v "$MARKER" >"$TMP" || true
  echo "@reboot ${SUPERVISORD} -c ${CONF}" >>"$TMP"
  crontab "$TMP"
  rm -f "$TMP"
  echo "registered: crontab @reboot → supervisord -c $CONF"
  crontab -l | grep "$MARKER" || true
  exit 0
fi

# AutoDL：customer.cmd.sh 会执行 /etc/autodl.sh
AUTODL_SH="/etc/autodl.sh"
BLOCK_BEGIN="# BEGIN scanly-predict"
BLOCK_END="# END scanly-predict"
BLOCK=$(cat <<EOF
${BLOCK_BEGIN}
# Scanly 缺陷推理 supervisord（由 install-autostart.sh 写入）
if [ ! -S ${HERE}/supervisor.sock ]; then
  ${START_LINE}
fi
${BLOCK_END}
EOF
)
if [[ -f "$AUTODL_SH" ]] && grep -q "$BLOCK_BEGIN" "$AUTODL_SH" 2>/dev/null; then
  # 替换旧块
  TMP="$(mktemp)"
  awk -v b="$BLOCK_BEGIN" -v e="$BLOCK_END" '
    $0==b {skip=1; next}
    $0==e {skip=0; next}
    !skip {print}
  ' "$AUTODL_SH" >"$TMP"
  printf "%s\n" "$BLOCK" >>"$TMP"
  cat "$TMP" >"$AUTODL_SH"
  rm -f "$TMP"
else
  {
    if [[ -f "$AUTODL_SH" ]]; then cat "$AUTODL_SH"; echo; fi
    printf "%s\n" "$BLOCK"
  } >"${AUTODL_SH}.new"
  mv "${AUTODL_SH}.new" "$AUTODL_SH"
fi
chmod 755 "$AUTODL_SH"
echo "registered: AutoDL $AUTODL_SH （实例开机 customer.cmd → autodl.sh）"
grep -A5 "$BLOCK_BEGIN" "$AUTODL_SH" || true
