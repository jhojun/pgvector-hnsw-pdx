"""Slide 3. One shared graph per dataset and an unmodified reference session."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from api import idx, install, log, put, register, start
from client import batch, binary, prepare
from datasets import load
from loader import index, table, valid

METHODS = ['stock','one','direct','direct16','row','pdx']


def measure(out, name, pick, data, gold, keys, methods, train):
    """Each 500-ID main interval or 100 extra requests is a paired block."""
    rng = random.Random(872540 + len(methods))
    x = data[train]
    for m in methods:
        ids, distances, _ = batch(pick(m), x)
        if m == methods[0]:
            saved = ids, distances
        assert np.array_equal(saved[0], ids) and np.array_equal(saved[1], distances)
    groups = ([keys[keys//500==g] for g in np.unique(keys//500)]
              if name=='main' else [keys[j:j+100] for j in range(0,len(keys),100)])
    totals = {m:0 for m in methods}
    with (out/(name+'-live.csv')).open('w') as f:
        writer = csv.writer(f)
        writer.writerow('method b rev pos qid ns id_errors distance_errors'.split())
        for b, group in enumerate(groups,1):
            query = data[group]
            target = gold[np.searchsorted(gold[:,0,0],group)]
            assert np.array_equal(group,target[:,0,0])
            order = methods.copy()
            rng.shuffle(order)
            for rev, sequence in enumerate((order,order[::-1]),1):
                for pos, m in enumerate(sequence):
                    ids, distances, ns = batch(pick(m),query)
                    e1 = (ids!=target[:,:,1]).sum(axis=1)
                    e2 = (distances!=target[:,:,2]).sum(axis=1)
                    writer.writerows((m,b,rev,pos,i,t,e,d) for i,t,e,d in zip(group,ns,e1,e2))
                    assert not e1.sum() and not e2.sum(), (name,m,b)
                    totals[m] += int(ns.sum())
            f.flush()
    qps = {m:2*len(keys)*1e9/t for m,t in totals.items()}
    log(out.name, name, 'QPS', {m:round(v,2) for m,v in qps.items()})
    return qps


def run(k):
    out = Path('results',k)
    out.mkdir()
    x,q,truth = load(k)
    ids, qids = valid(k,x), valid(k,q)
    table(k,x,ids)
    table('q'+k,q,qids,plain=True)
    put(Path('prep',k+'.json'),dict(dim=x.shape[1],count=len(ids)))
    del x
    workers = {'demo':0, 'big':22}.get(k,4)
    workers = min(workers, max(0, int(os.getenv('PDX_BUILD_WORKERS',workers))))
    index(k,workers=workers,memory={'big':'32GB','demo':'256MB'}.get(k,'6GB'))
    test = qids[qids>=3000]
    keep = np.isin(test%10,[1,6])
    core, extra = test[keep], test[~keep]
    training = qids[(qids>=2000)&(qids<2200)]
    data = binary(q)
    original_mask = os.sched_getaffinity(0)
    cpu = sorted(original_mask)
    client_cpu = 2 if 2 in cpu and 4 in cpu else cpu[0]
    server_cpu = 4 if 2 in cpu and 4 in cpu else cpu[-1]
    os.sched_setaffinity(0,{client_cpu})
    stock = lab = None
    try:
        install('vector-vanilla.so')
        stock = start(k,server_cpu)
        register()
        lab = start(k,server_cpu)

        def pick(m,profile=False):
            if m=='stock':
                return stock
            lab.choose(m,profile)
            return lab

        stock.cmd('set enable_seqscan=on')
        assert int(stock.cmd(f'select count(v) from {k}')) == len(ids)
        stock.cmd('set enable_seqscan=off')
        for db in [stock,lab]:
            prepare(db)
        refs, accuracy = {}, []
        efs = [100] if k=='demo' else [100,40,200]
        for ef in efs:
            stock.cmd(f'set hnsw.ef_search={ef}')
            refs[ef] = stock.fetch(3000,len(q),'all' if ef==100 else 'core')
        stock.cmd('set hnsw.ef_search=100')
        gold = np.loadtxt(io.BytesIO(refs[100]),delimiter=',').reshape(-1,10,3)
        assert np.array_equal(gold[:,0,0],test)

        start_time = perf_counter()
        n = lab.boot()
        common,extra_bytes,slots,edges = json.loads(lab.cmd('select sx_direct()'))
        assert int(lab.cmd('select sx_check()'))==edges and slots==32*n
        log(k,'verified',edges,'row references')
        summary = dict(vertices=n,edges=edges,one_bytes=common,direct_bytes=common+extra_bytes,
                       boot_direct_s=perf_counter()-start_time)
        if k in ('big','demo'):
            for m in ['one','direct']:
                assert idx(pick(m).timed(2000,2200)['Plan'])['Index Name']==k+'_h'
            summary['extra'] = measure(out,'more',pick,data,gold,extra,['one','direct'],training)
        start_time = perf_counter()
        rank,row,tiles = json.loads(lab.cmd('select sx_dense()'))
        assert row==tiles
        summary.update(replicated_bytes=common+rank+tiles,dense_s=perf_counter()-start_time)
        profiles = {}
        for ef in efs:
            tag = 'all' if ef==100 else 'core'
            ev = test if ef==100 else core
            profile = {}
            for m in METHODS:
                db = pick(m,True)
                db.cmd(f'set hnsw.ef_search={ef}')
                raw = db.fetch(3000,len(q),tag)
                assert raw==refs[ef], (k,ef,m,'Top-10 mismatch')
                if m!='stock':
                    z = db.stats()
                    assert z['nq']==len(ev) and z['tested']>0
                    if m!='one':
                        for key in ('path','expanded','unvisited','tested','hist'):
                            assert z[key]==profile['one'][key], (m,key)
                    profile[m] = z
            profiles[ef] = profile
            result = np.loadtxt(io.BytesIO(raw),delimiter=',').reshape(-1,10,3)
            assert np.array_equal(result[:,0,0],ev)
            recall = (float((result[:,:,1,None]==truth[ev,None,:]).any(axis=2).mean())
                      if truth is not None else None)
            accuracy.append(dict(dataset=k,ef=ef,queries=len(ev),comparisons=len(ev)*(len(METHODS)-1),
                                 mismatches=0,recall=recall,sha256=hashlib.sha256(raw).hexdigest()))
            log(k,ef,'matched ID, order and distance',len(ev),'queries')
        put(out/'profiles.json',profiles)
        put(out/'accuracy.json',accuracy)
        for db in (stock,lab):
            db.cmd('set hnsw.ef_search=100')
        for m in METHODS:
            assert idx(pick(m).timed(2000,2300)['Plan'])['Index Name']==k+'_h'
        summary['main'] = measure(out,'main',pick,data,gold,core,METHODS,training)
        summary['saved_pct'] = 100*(1-summary['direct_bytes']/summary['replicated_bytes'])
        summary['retained_pct'] = 100*summary['main']['direct']/summary['main']['pdx']
        put(out/'summary.json',summary)
        log(k,'saved memory %, retained throughput %',round(summary['saved_pct'],2),round(summary['retained_pct'],2))
        return sum(a['comparisons'] for a in accuracy)
    finally:
        for db in [stock,lab]:
            if db:
                db.close()
        install('vector-vanilla.so')
        os.sched_setaffinity(0,original_mask)
