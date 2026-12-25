#!/usr/bin/env bash
# Execute only when the owner has authorized tests, on a separate development
# machine with a prepared dependency environment. Never run this on Mystic's
# production droplet. No app credentials or production database are inherited.
set -euo pipefail

if [[ "${MYSTIC_TESTS_AUTHORIZED:-}" != "yes" ]]; then
    printf '%s\n' 'Tests are not authorized. Set MYSTIC_TESTS_AUTHORIZED=yes only after the owner explicitly requests testing.' >&2
    exit 2
fi
if [[ "$(hostname -s)" == "mystic-prod" ]] || [[ -d /home/mystic/mystic ]]; then
    printf '%s\n' 'Refusing the full release gate on the production host/path. Use an isolated development runner.' >&2
    exit 2
fi
if [[ "$(id -u)" == 0 ]]; then
    printf '%s\n' 'Run as a development user with a prepared virtual environment, not root.' >&2
    exit 2
fi
repo=$(git rev-parse --show-toplevel)
sha=${1:?Provide the exact candidate commit SHA}
python_bin=${MYSTIC_GATE_PYTHON:?Set MYSTIC_GATE_PYTHON to the absolute Python path in a prepared virtual environment}
[[ "$sha" =~ ^[0-9a-f]{40}$ ]] && [[ -x "$python_bin" ]]
[[ "$python_bin" = /* ]]
[[ "$(git -C "$repo" rev-parse "$sha^{commit}")" == "$sha" ]]
work=$(mktemp -d)
printf 'Isolated test evidence directory: %s\n' "$work"
mkdir -p "$work/src" "$work/home" "$work/tmp"
git -C "$repo" archive "$sha" | tar -xf - -C "$work/src"
printf 'Candidate %s tree %s\n' "$sha" "$(git -C "$repo" rev-parse "$sha^{tree}")"
# No fallback to the real network or a shared Redis instance. The development
# runner must support unprivileged user/network namespaces.
unshare --user --map-root-user --net --fork bash -c '
    set -euo pipefail
    work=$1
    python_bin=$2
    ip link set lo up
    [[ "$(ip -o link show | wc -l)" == 1 ]]
    redis-server --bind 127.0.0.1 --port 6379 --daemonize yes --pidfile "$work/redis.pid" --logfile "$work/redis.log" --dir "$work" --save "" --appendonly no
    trap "kill \$(cat \"$work/redis.pid\") 2>/dev/null || true" EXIT
    cd "$work/src"
    env -i HOME="$work/home" TMPDIR="$work/tmp" PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0 MYSTIC_TEST_DB="$work/isolated.db" DATABASE_PATH="$work/isolated.db" REDIS_URL=redis://127.0.0.1:6379/0 MYSTIC_TRADING_MODE=paper LIVE_EXECUTION=false LIVE_TRADES_ALLOWED=false FULL_LIVE_CONFIRMED=false SCALP_LIVE=false DAY_LIVE=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$python_bin" -m pytest -q --basetemp="$work/tmp/pytest"
' bash "$work" "$python_bin" 2>&1 | tee "$work/release-gate.log"
