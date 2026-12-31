#!/usr/bin/env bash
# Private install only. Never install the benchmark extension into a system DB.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
case "$repo" in *[[:space:]]*) echo 'Use a checkout path without whitespace' >&2; exit 1;; esac
jobs=${JOBS:-4}
mkdir -p .build .cache
get_source() {
    local file=".cache/$1" url=$2 expected=$3
    if [[ ! -f $file ]]; then
        curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$url" -o "$file.part"
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$expected" "$file" | sha256sum -c -
}
get_source postgresql-17.12.tar.bz2 https://ftp.postgresql.org/pub/source/v17.12/postgresql-17.12.tar.bz2 9cf136a703d8ee2f83465c43be4e9e8e7930c82b0bfba13be7e2537be769ac55
get_source pgvector-1.0.0.tar.gz https://github.com/pgvector/pgvector/archive/refs/tags/v1.0.0.tar.gz 4c51677b5620bce4544f06b34e354805ce05662be58927ae6119ce54c4d15952
cd .build
prefix="$PWD/pg"
if [[ ! -f .postgres-ok ]]; then
    tar xf ../.cache/postgresql-17.12.tar.bz2
    (
        cd postgresql-17.12
        ./configure --prefix="$prefix" --without-icu --without-zlib --without-readline --without-llvm > ../configure.log
        make -s -j"$jobs"
        make -s -j"$jobs" install
    )
    touch .postgres-ok
fi
export PATH="$prefix/bin:$PATH"
tar xf ../.cache/pgvector-1.0.0.tar.gz
pgmake() {
    make -s -C "$1" -j"$jobs" PG_CONFIG="$prefix/bin/pg_config" "${@:2}"
}
pgmake pgvector-1.0.0
pgmake pgvector-1.0.0 install
cp pg/lib/postgresql/vector.so vector-vanilla.so
mkdir -p lab
cp -a pgvector-1.0.0/. lab/
python3 ../scripts/patch.py
for kind in switch direct; do
    cp "../kernels/$kind.h" lab/src/switch.h
    touch lab/src/hnswutils.c
    pgmake lab
    cp lab/vector.so "vector-$kind.so"
done
python3 ../scripts/patch_shards.py
cp ../kernels/shards.h lab/src/pdx_lab.h
touch lab/src/hnswutils.c
pgmake lab
cp lab/vector.so vector-shards.so
g++ -std=c++17 -O3 -Wall -shared -fPIC -Ipg/include ../scripts/live.cc -Lpg/lib -Wl,-rpath,'$ORIGIN/pg/lib' -lpq -o live.so
g++ -std=c++17 -O3 -Wall -pthread -Ipg/include ../scripts/worker.cc -Lpg/lib -Wl,-rpath,'$ORIGIN/pg/lib' -lpq -o worker
pg/bin/postgres --version
sha256sum vector-*.so
touch .ready
