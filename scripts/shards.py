"""Slide 2. Four independent HNSW indexes, two nearest centroids per query."""
import concurrent.futures
import csv
import os
import random
import threading
from pathlib import Path
import numpy as np
from api import idx, install, put, register, start
from datasets import load
from loader import index, table
from metrics import report_shards

METHODS = ['stock','one8','row8','tile8','hot8']
# Ordinal values of the original experiment's enum LabMode.
POLICIES = {'train8':22,'one8':23,'row8':24,'tile8':25,'hot8':26}


def nearest(x, centers):
    return np.argmin(np.sum(centers*centers,axis=1)-2*(x@centers.T),axis=1)


def cluster(k, x, q):
    rng = np.random.default_rng(20261223)
    is_sift = k=='sift'
    sample = x[rng.choice(len(x),min(150000 if is_sift else 120000,len(x)),replace=False)]
    centers = [sample[rng.integers(len(sample))]]
    distance = np.full(len(sample),np.inf)
    for _ in range(3):
        distance = np.minimum(distance,((sample-centers[-1])**2).sum(1))
        centers.append(sample[rng.choice(len(sample),p=distance/distance.sum())])
    c = np.array(centers)
    for subset, reps in ((sample,25),(x,4)):
        for _ in range(reps):
            labels = nearest(subset,c)
            nc = np.array([subset[labels==i].mean(0,dtype=np.float64) for i in range(4)],dtype='f4')
            done = np.allclose(c,nc,atol=.01) if is_sift else np.array_equal(nc,c)
            c = nc
            if done:
                break
    labels = np.concatenate([nearest(b.astype(float),c.astype(float)) for b in np.array_split(x,32)])
    route = np.argsort(np.stack([np.linalg.norm(q.astype(float)-v,axis=1) for v in c],axis=1),axis=1)
    return labels, route[:,:2]


def metadata(x, ids, i):
    # The original extension also accepts PCA and PQ policies. Rebuild their
    # input metadata outside the timing window even for the uint8 comparison.
    rng = np.random.default_rng(20261224+i)
    sample = x[rng.choice(ids,min(30000,len(ids)),replace=False)].astype('f8')
    centered = sample - sample.mean(axis=0)
    cov = centered.T@centered/len(sample)
    order = np.argsort(-np.diag(cov),kind='stable')
    axes = np.linalg.eigh(cov)[1][:,::-1].T[:64]
    reduced = sample@axes[:32].T
    books = []
    for j in range(8):
        y = reduced[:,4*j:4*j+4].copy()
        c = y[rng.choice(len(y),16,replace=False)].copy()
        for _ in range(12):
            labels = nearest(y,c)
            for z in range(16):
                if np.any(labels==z):
                    c[z] = y[labels==z].mean(0)
        books.append(c)
    return axes.astype('<f8').tobytes()+order.astype('<i4').tobytes()+np.array(books,dtype='<f4').tobytes()


def prepare_shards(k):
    x,q,_ = load(k)
    labels, route = cluster(k,x,q)
    out = {}
    for i in range(4):
        name = k+str(i)
        ids = np.flatnonzero(labels==i)
        chosen = np.flatnonzero(np.any(route==i,axis=1))
        table(name,x,ids,logged=True)
        table('q'+name,q,chosen,plain=True,logged=True)
        index(name,workers=min(5,max(0,int(os.getenv('PDX_BUILD_WORKERS',5)))),memory='2GB')
        out[name] = (len(ids),x.shape[1],metadata(x,ids,i),chosen)
    return out


def choose(db,m,profile=False):
    db.cmd(f'select pdx_choose({POLICIES[m]},{str(profile).lower()})')


def search(t, setting, stock, db, barrier):
    count,dim,meta,chosen = setting
    db.cmd(f"select pdx_boot('{t}_h',{count},{dim},decode('{meta.hex()}','hex'))")
    choose(db,'train8',True)
    db.timed(0,2000)
    # Unvisited neighbor profile and validation use a disjoint 1,400 queries.
    ref = stock.fetch(3000,10000,'profile')
    profile = None
    for m in METHODS[1:]:
        choose(db,m,True)
        assert db.fetch(3000,10000,'profile')==ref, (t,m)
        if m=='tile8':
            profile = list(map(int,db.cmd('select pdx_stats()').split(',')))
    for m in METHODS:
        session = stock if m=='stock' else db
        if session==db:
            choose(db,m)
        assert idx(session.timed(2000,2300)['Plan'])['Index Name']==t+'_h'
    rng = random.Random(20261225+int(t[-1])+sum(map(ord,t)))
    results = []
    barrier.wait(timeout=1800)
    for b,lo in enumerate(range(3000,10000,500),1):
        order = METHODS.copy()
        rng.shuffle(order)
        expected = np.count_nonzero((chosen>=lo)&(chosen<lo+500)&(chosen%5!=0))
        for rev, sequence in enumerate([order,order[::-1]],1):
            for m in sequence:
                session = stock if m=='stock' else db
                if session==db:
                    choose(db,m)
                plan = session.timed(lo,lo+500,'validate')
                assert idx(plan['Plan'])['Actual Loops']==expected
                results.append((t,b,rev,m,plan['Execution Time'],expected))
            barrier.wait(timeout=1200)
    return results,profile


def run_shards():
    names = ['sift','glove','fashion']
    if os.getenv('PDX_DATASET'):
        assert os.environ['PDX_DATASET'] in names
        names = [os.environ['PDX_DATASET']]
    settings = {}
    for k in names:
        settings.update(prepare_shards(k))
    tables = [k+str(i) for i in range(4) for k in names]
    cpus = sorted(os.sched_getaffinity(0))
    mask = {t:cpus[(4+j)%len(cpus)] for j,t in enumerate(tables)}
    stocks, tests = {}, {}
    barrier = threading.Barrier(len(tables))
    def task(t):
        try:
            return search(t,settings[t],stocks[t],tests[t],barrier)
        except BaseException:
            barrier.abort()
            raise
    try:
        install('vector-vanilla.so')
        for t in tables:
            stocks[t] = start(t,mask[t])
        register('shards')
        for t in tables:
            tests[t] = start(t,mask[t])
        with concurrent.futures.ThreadPoolExecutor(len(tables)) as pool:
            measured = list(pool.map(task,tables))
    finally:
        for db in [*stocks.values(), *tests.values()]:
            db.close()
        install('vector-vanilla.so')
    raw = [row for rows,_ in measured for row in rows]
    with open('results/timings.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['table','block','order','method','ms','calls'])
        writer.writerows(raw)
    paired = []
    for k in names:
        pro = [p for t,(_,p) in zip(tables,measured) if t[:-1]==k]
        print(k,'new neighbors per expansion',sum(p[2] for p in pro)/sum(p[1] for p in pro))
        for b in range(1,15):
            group = [r for r in raw if r[0][:-1]==k and r[1]==b]
            for m in METHODS:
                assert sum(r[5] for r in group if r[3]==m)==1600
            paired.append((k,b,*(sum(r[4] for r in group if r[3]==m) for m in ('row8','tile8'))))
    with open('results/paired.csv','w') as f:
        writer = csv.writer(f)
        writer.writerow(['dataset','block','row_ms','pdx_ms'])
        writer.writerows(paired)
    report_shards(paired)
