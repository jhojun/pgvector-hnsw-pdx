from api import c, p, i
from pathlib import Path
import numpy as np
live=c.CDLL(str(Path('live.so').resolve())).run_live
live.argtypes=[p,p,i,i,p,p,p];live.restype=i
def prepare(db):
    db.cmd("set plan_cache_mode=force_generic_plan;set hnsw.ef_search=100;prepare ann(vector) as select id,v <-> $1 as dist from "+db.t+" order by v <-> $1 limit 10")
def binary(q):
    n,d=q.shape
    data=np.empty((n,4+d*4),np.uint8)
    data[:,:4]=np.array([d,0],dtype='>i2').view('u1')
    data[:,4:]=np.ascontiguousarray(q,dtype='>f4').view('u1')
    return data
def batch(db,v):
    n,width=v.shape
    assert v.flags.c_contiguous
    ids=np.empty((n,10),np.int32);ds=np.empty((n,10),np.float64);ns=np.empty(n,np.int64)
    code=live(db.p,v.ctypes.data,width,n,ns.ctypes.data,ids.ctypes.data,ds.ctypes.data)
    assert code==0 and ns.min()>0 and np.isfinite(ds).all(),code
    return ids,ds,ns
