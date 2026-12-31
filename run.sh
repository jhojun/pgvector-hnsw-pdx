#!/usr/bin/env bash
# A new socket, data directory and extension installation for every run.
set -euo pipefail
umask 077
repo="$(cd "$(dirname "$0")" && pwd)"
cd "$repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PDX_CACHE="$repo/.cache" PDX_REPO="$repo"
unset PYTHONOPTIMIZE PYTHONPATH PGSERVICE PGSERVICEFILE PGHOSTADDR PGOPTIONS PGDATA PGPORT PGHOST PGDATABASE PGUSER
mode=${1:-smoke}
case "$mode" in
    smoke) buffers=256MB; family=direct ;;
    worker) buffers=2GB; family=switch ;;
    shards) buffers=12GB; family=shards ;;
    single|big) buffers=32GB; family=direct ;;
    *) echo "Usage: bash run.sh [smoke|worker [1|2|3]|shards|single|big]"; exit 2 ;;
esac
if [[ $(id -u) == 0 ]]; then echo 'Run as a non-root user.' >&2; exit 2; fi
grep -qw avx512_vnni /proc/cpuinfo || { echo 'AVX-512 VNNI required.' >&2; exit 1; }
python3 -c "import numpy,h5py; assert __debug__"
if [[ ! -e .build/.ready ]] || [[ -n "$(find kernels scripts -type f -newer .build/.ready \( -name '*.h' -o -name '*.cc' -o -name 'patch*.py' -o -name 'build.sh' \) -print -quit)" ]]; then
    bash scripts/build.sh
fi
mkdir -p runs
out="$(mktemp -d "$repo/runs/$mode-XXXXXXXX")"
echo "Output: $out"
temp="$(mktemp -d /tmp/pdx-run-XXXXXXXX)"
export PGHOST="$temp" PGDATA="$temp/db" PGPORT=58341 PGDATABASE=postgres PGUSER="$(id -un)"
export PATH="$temp/pg/bin:$PATH"
cleanup() {
    if [[ -e "$PGDATA/postmaster.pid" ]]; then
        pg_ctl -D "$PGDATA" -m fast -w -t 240 stop || return 1
    fi
    [[ ! -f "$temp/server.log" ]] || cp "$temp/server.log" "$out/server.log"
    if [[ "$temp" == /tmp/pdx-run-???????? && ! -e "$PGDATA/postmaster.pid" ]]; then
        python3 -c 'import shutil,sys;shutil.rmtree(sys.argv[1])' "$temp"
    fi
}
trap cleanup EXIT
cp -a .build/{pg,live.so,worker,vector-*.so} "$temp/"
cp "kernels/$family.sql" "$temp/register.sql"
cd "$temp"
mkdir prep
ln -s "$out" results
initdb -D "$PGDATA" --locale=C -E UTF8 --auth-local=peer --auth-host=reject >"$out/init.log"
cat >> "$PGDATA/postgresql.conf" <<CFG
listen_addresses=''
unix_socket_directories='$PGHOST'
unix_socket_permissions=0700
port=$PGPORT
shared_buffers='${PDX_BUFFERS:-$buffers}'
max_connections=64
maintenance_work_mem='512MB'
max_worker_processes=40
max_parallel_workers=32
max_parallel_maintenance_workers=0
work_mem='64MB'
jit=off
checkpoint_timeout='60min'
max_wal_size='8GB'
track_io_timing=on
CFG
pg_ctl -D "$PGDATA" -l "$temp/server.log" -w start
test "$(psql -XAtq -c 'show data_directory')" = "$PGDATA"
psql -XqAt -v ON_ERROR_STOP=1 -c "CREATE EXTENSION vector; SELECT version(),extversion FROM pg_extension WHERE extname='vector'"
python3 -u "$repo/scripts/experiment.py" "$mode" "${@:2}" | tee "$out/run.log"
