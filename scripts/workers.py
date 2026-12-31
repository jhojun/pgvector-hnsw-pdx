"""Slide 2. Run one of the three independent 30-condition worker replicas."""
from pathlib import Path
import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import numpy as np
from api import install, register
from datasets import SMALL, load
from loader import valid, encode, table, index, sql
from metrics import worker_pairs, report_workers


def sample(name):
    x,q,_ = load(name)
    chosen = np.random.default_rng(20261225+SMALL.index(name)).choice(
        valid(name,x), 24000, replace=False)
    ids = valid(name,q)
    qids = np.r_[ids[ids<2300],ids[ids>=3000][:1536]]
    recorded = json.loads((Path(os.environ['PDX_REPO'])/'results/workload.json').read_text())
    ref, = [v for v in recorded if v['dataset']==name]
    for a, ix, key in [(x,chosen,'base_sha'), (q,qids,'query_sha')]:
        digest = hashlib.sha256(encode(ix,a[ix])).hexdigest()
        assert digest == ref[key], (name,key,digest)
    return x,q,chosen,qids


def run_worker(node):
    if node not in (1,2,3):
        raise ValueError('worker ID must be 1, 2 or 3')
    order = {1:[8,16,32],2:[16,32,8],3:[32,8,16]}[node]
    names = [os.environ['PDX_DATASET']] if os.getenv('PDX_DATASET') else list(SMALL)
    assert set(names) <= set(SMALL)
    register('switch')
    install('vector-vanilla.so')

    def build(k):
        x,q,rows,qids = sample(k)
        table('q'+k,q,qids,primary=True,plain=True)
        for m in order:
            table(f'{k}{m}',x,rows)
            index(f'{k}{m}',m=m)
        return q.shape[1]

    # Each thread loads a separate table. Index construction is serial per table.
    with concurrent.futures.ThreadPoolExecutor(len(names)) as pool:
        dims = dict(zip(names,pool.map(build,names)))
    sql('CHECKPOINT')
    rank = 0
    trials = []
    for m in order:
        for name in names:
            rank += 1
            subprocess.run(['./worker',name,str(dims[name]),str(m),str(rank),str(node)],check=True)
            with open(f'results/{name}_{m}_trials.csv') as f:
                trials.extend(csv.DictReader(f))
    pairs = worker_pairs(node,trials)
    assert len(pairs)==len(names)*3*2*6
    with open('results/paired.csv','w') as f:
        w = csv.writer(f)
        w.writerow(['worker','dataset','m','clients','block','static_ns','switch_ns'])
        w.writerows(pairs)
    report_workers(pairs)
