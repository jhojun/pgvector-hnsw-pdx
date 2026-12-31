"""Load a private PostgreSQL cluster with the binary COPY protocol."""
import subprocess
from pathlib import Path
import numpy as np


def sql(stmt, data=None):
    proc = subprocess.run(['psql', '-XAtq', '-v', 'ON_ERROR_STOP=1', '-c', stmt],
                          input=data, stdout=subprocess.PIPE, check=True)
    return proc.stdout.decode().strip()


def encode(ids, x):
    d = x.shape[1]
    rows = np.zeros(len(ids), dtype=[
        ('cols','>i2'),('il','>i4'),('id','>i4'),('vl','>i4'),
        ('dim','>i2'),('pad','>i2'),('v','>f4',(d,))])
    rows['cols'] = 2
    rows['il'] = 4
    rows['id'] = ids
    rows['vl'] = 4 + 4*d
    rows['dim'] = d
    rows['v'] = x
    return b'PGCOPY\n\xff\r\n\0' + bytes(8) + rows.tobytes() + b'\xff\xff'


def table(t, x, ids, primary=False, plain=False, logged=False):
    kind = '' if logged else 'UNLOGGED'
    key = 'primary key' if primary else 'not null'
    sql(f"CREATE {kind} TABLE {t} (id int {key}, v vector({x.shape[1]}) NOT NULL) WITH (autovacuum_enabled=false)")
    if plain:
        sql(f'ALTER TABLE {t} ALTER COLUMN v SET STORAGE PLAIN')
    for offset in range(0, len(ids), 40000):
        sel = ids[offset:offset+40000]
        sql(f'COPY {t} FROM STDIN (FORMAT binary)', encode(sel, x[sel]))
    assert int(sql(f'SELECT count(*) FROM {t}')) == len(ids)
    sql(f'ANALYZE {t}')


def index(t, m=16, workers=0, memory='512MB'):
    print(f"Building {t}_h, M={m}, workers={workers}", flush=True)
    if workers:
        sql(f"ALTER TABLE {t} SET (parallel_workers={workers})")
    sql(f"SET maintenance_work_mem='{memory}'; SET max_parallel_maintenance_workers={workers};"
        f" CREATE INDEX {t}_h ON {t} USING hnsw (v vector_l2_ops) WITH (m={m},ef_construction=128); ANALYZE {t}")


def valid(k, x):
    return np.flatnonzero(np.any(x != 0,axis=1)) if k=='news' else np.arange(len(x))
