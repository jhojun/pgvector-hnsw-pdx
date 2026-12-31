import os,sys,json,ctypes as c, time, numpy as np
from pathlib import Path
lib=c.CDLL(str(Path('pg/lib/libpq.so').resolve()))
p=c.c_void_p; s=c.c_char_p; i=c.c_int
def fun(name,out,*args):
    f=getattr(lib,name);f.restype=out;f.argtypes=list(args);return f
connect=fun('PQconnectdb',p,s);status=fun('PQstatus',i,p);error=fun('PQerrorMessage',s,p)
finish=fun('PQfinish',None,p);execute=fun('PQexec',p,p,s);res=fun('PQresultStatus',i,p)
value=fun('PQgetvalue',s,p,i,i);clear=fun('PQclear',None,p);nrows=fun('PQntuples',i,p)
class DB:
 def __init__(self):
    self.p=connect(b'connect_timeout=4')
    assert self.p and status(self.p)==0,error(self.p)
    assert self.cmd('show data_directory')==str(Path('db').resolve())
 def cmd(self,query):
    r=execute(self.p,query.encode())
    if not r: raise RuntimeError(error(self.p))
    try:
        if res(r) not in [1,2]: raise RuntimeError(str(error(self.p))[:500]+query[:100])
        if nrows(r):return value(r,0,0).decode()
    finally:clear(r)
 def close(self):
    if self.p:finish(self.p);self.p=None
 def start(self,t,cpu):
    self.t=t
    self.cmd("load '$libdir/vector'; set max_parallel_workers_per_gather=0; set enable_seqscan=off; set hnsw.ef_search=100; set hnsw.iterative_scan=off; set jit=off; set work_mem='64MB'; begin read only")
    self.pid=int(self.cmd("SELECT pg_backend_pid()"))
    os.sched_setaffinity(self.pid,{cpu})
    assert self.cmd('show hnsw.ef_search')=='100'
 def boot(self):
    o=json.loads(Path('prep/'+self.t+'.json').read_text())
    return int(self.cmd(f"select sx_boot('{self.t}_h',{o['count']},{o['dim']},16)"))
 def choose(self,name,profile=False):
    v,pct,th=policies[name]
    return int(self.cmd(f"select sx_use({v},{pct},{th},{str(profile).lower()})"))
 def stats(self):
    ar=list(map(int,self.cmd('select sx_stats()').split(',')))
    return dict(zip(['nq','expanded','unvisited','tested','skipped','blocks','hot','used','path','eligible','distinct','neighbors','limit','hist'],ar[:13]+[ar[13:]]))
 def sql(self,lo,hi,tag):
    flt={'core':'and id%10 in (1,6)','validate':'and id%5<>0','profile':'and id%5=0','all':''}[tag]
    return f'select q.id as qid, r.id as iid,r.dist as dist from (select id,v from q{self.t} where id>={lo} and id<{hi} {flt} order by id) q cross join lateral (select id, v <-> q.v as dist from {self.t} order by v <-> q.v limit 10) r'
 def timed(self,lo,hi,tag='all'):
    return json.loads(self.cmd('explain (analyze, buffers, timing off, summary, format json) '+self.sql(lo,hi,tag)))[0]
 def fetch(self,lo,hi,tag='all'):
    return self.cmd("select string_agg(qid::text||','||iid::text||','||dist::text,chr(10)) from ("+self.sql(lo,hi,tag)+') s').encode()
policies={k:(m+1,0,50) for m,k in enumerate(['one','direct','direct16','row','pdx'])}
def install(filename):
 import shutil
 path=Path('pg/lib/postgresql/vector.so')
 new=path.with_suffix('.pending')
 shutil.copyfile(filename,new);new.chmod(0o700);os.replace(new,path)
def register(kind="direct"):
 import subprocess
 install(f"vector-{kind}.so")
 subprocess.run(['psql','-XqAt','-v','ON_ERROR_STOP=on','-f','register.sql'],check=True)
def idx(a):
 if a['Node Type']=='Index Scan':return a
 for z in a.get('Plans',[]):
    v=idx(z)
    if v:return v
def put(f,v):f.write_text(json.dumps(v,indent=1))
def log(*x):print(time.strftime('%T'),*x,flush=True)
def start(t,cpu):
 db=DB();db.start(t,cpu);return db
