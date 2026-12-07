#!/usr/bin/env bash
# Run the notebook on a Jetson (or any remote GPU box) directly in this repo, mounted there over sshfs:
# the remote machine sees this very folder at ~/welch-psd-gpu, so results land here immediately.
#
#   scripts/orin.sh status                 mount, running GPU jobs, Python env on the Orin
#   scripts/orin.sh mount | umount         (re)attach / detach the sshfs mount on the Orin
#   scripts/orin.sh notebook [src] [dst]   run the notebook (default: welch_psd_gpu.ipynb, in place), nsys on PATH
#   scripts/orin.sh py [python args...]    any Python command, e.g. py -c 'import cupy'
#   scripts/orin.sh shell                  interactive shell on the Orin, in ~/welch-psd-gpu
#
# Environment: ORIN_HOST and DEV_HOST (required, no host name is stored in the repo), ORIN_VENV (default
# ~/gpu-welch-benchmark/.venv), ORIN_MOUNT (default ~/mnt/welch-psd-gpu), ORIN_LINK (default ~/welch-psd-gpu),
# FORCE=1 to start even if another GPU job is running (it would disturb both measurements).
set -euo pipefail

die() { echo "orin.sh: $*" >&2; exit 1; }
log() { echo "orin.sh: $*" >&2; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -n "${ORIN_HOST:-}" ]] || die "set ORIN_HOST (e.g. export ORIN_HOST=<jetson ssh name>)"
[[ -n "${DEV_HOST:-}" ]] || die "set DEV_HOST (how the Jetson reaches this machine over ssh)"
[[ $# -ge 1 ]] || die "usage: scripts/orin.sh status|mount|umount|notebook|py|shell [args...]"
command -v ssh >/dev/null || die "ssh not found"

ORIN_VENV="${ORIN_VENV:-~/gpu-welch-benchmark/.venv}"
ORIN_MOUNT="${ORIN_MOUNT:-~/mnt/welch-psd-gpu}"
ORIN_LINK="${ORIN_LINK:-~/welch-psd-gpu}"
# the mount source: this folder, relative to the home of this machine; DEV_HOST is how the Orin reaches
# this machine over ssh (an ssh alias or host name in the Orin's ~/.ssh/config)
REL="$(realpath --relative-to="$HOME" "$HERE")"
[[ "$REL" != ..* ]] || die "the repo must be inside $HOME for the sshfs mount"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10 "$ORIN_HOST")

# shell snippet run on the Orin: make sure the mount is there and points at this repo
REMOTE_MOUNT="
set -e
mkdir -p $ORIN_MOUNT
if ! mountpoint -q $ORIN_MOUNT; then
  sshfs $DEV_HOST:$REL $ORIN_MOUNT -o reconnect,ServerAliveInterval=15,ServerAliveCountMax=3
fi
[ -e $ORIN_LINK ] || ln -s $ORIN_MOUNT $ORIN_LINK
[ -d $ORIN_LINK/results ] || { echo 'mount is up but results/ is missing' >&2; exit 1; }
"
# refuse to start a GPU job while another one runs, unless FORCE=1
REMOTE_BUSY_CHECK="
busy=\$(pgrep -af 'nbclient|nsys' | grep -v pgrep || true)
if [ -n \"\$busy\" ] && [ \"${FORCE:-0}\" != 1 ]; then
  echo 'another GPU job is running on the Orin (set FORCE=1 to start anyway):' >&2
  echo \"\$busy\" >&2
  exit 3
fi
"
REMOTE_ENV="cd $ORIN_LINK && export NUMBA_ENABLE_CUDASIM=0 MPLBACKEND=Agg"
PY="$ORIN_VENV/bin/python"
# venv first (the notebook's "!python ..." cells), then nsys (Nsight Systems unpacked in the venv)
REMOTE_PATH="export PATH=$ORIN_VENV/bin:\$(ls -d $ORIN_VENV/opt/nsys/opt/nvidia/nsight-systems/*/target-linux-tegra-armv8 2>/dev/null | tail -1):\$PATH"

quote_args() { local out="" a; for a in "$@"; do out+=" $(printf '%q' "$a")"; done; echo "$out"; }

cmd="$1"; shift
case "$cmd" in
  status)
    "${SSH[@]}" "
      if mountpoint -q $ORIN_MOUNT; then echo 'mount:  up ($ORIN_MOUNT, link $ORIN_LINK)'; else echo 'mount:  down'; fi
      busy=\$(pgrep -af 'nbclient|nsys' | grep -v pgrep || true)
      if [ -n \"\$busy\" ]; then echo 'GPU jobs:'; echo \"\$busy\"; else echo 'GPU jobs: none'; fi
      [ -x $PY ] && echo \"python: \$($PY --version 2>&1)\" || echo 'python: venv missing'"
    ;;
  mount)
    "${SSH[@]}" "$REMOTE_MOUNT echo 'mounted: $ORIN_LINK -> $ORIN_MOUNT'"
    ;;
  umount)
    "${SSH[@]}" "cd ~ && { mountpoint -q $ORIN_MOUNT && fusermount -u $ORIN_MOUNT && echo unmounted; } || echo 'not mounted'"
    ;;
  notebook)
    src="${1:-welch_psd_gpu.ipynb}"
    dst="${2:-$src}"
    log "running $src on the Orin (about 5 minutes), output: $dst"
    "${SSH[@]}" "$REMOTE_MOUNT $REMOTE_BUSY_CHECK $REMOTE_ENV && $REMOTE_PATH && $PY scripts/run_notebook.py$(quote_args "$src" "$dst")"
    ;;
  py)
    [[ $# -ge 1 ]] || die "usage: scripts/orin.sh py <python args...>"
    "${SSH[@]}" "$REMOTE_MOUNT $REMOTE_BUSY_CHECK $REMOTE_ENV && $PY$(quote_args "$@")"
    ;;
  shell)
    ssh -t "$ORIN_HOST" "$REMOTE_MOUNT $REMOTE_ENV && exec \$SHELL -l"
    ;;
  *)
    die "unknown command '$cmd' (status|mount|umount|notebook|py|shell)"
    ;;
esac
