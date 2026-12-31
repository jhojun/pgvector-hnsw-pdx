#include <libpq-fe.h>
#include <pthread.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>
using namespace std;
using Tick=chrono::steady_clock;
using DB=PGconn*;
static const int N=256,C=8;
static const string methods[5]={"stock","one","hotrow","static","switch"};
static const string args[5]={"","1,0,0","2,5,0","3,5,0","3,5,50"};
[[noreturn]] static void die(string s){cerr<<s<<endl;exit(3);}
void ensure(bool b,string s){if(!b)die(s);}
PGresult *ok(DB db,PGresult *r){
 if(!r||(PQresultStatus(r)!=PGRES_COMMAND_OK&&PQresultStatus(r)!=PGRES_TUPLES_OK))die(PQerrorMessage(db));
 return r;
}
string sql(DB db,const string& s){
 auto r=ok(db,PQexec(db,s.c_str()));string o=PQntuples(r)?PQgetvalue(r,0,0):"";PQclear(r);return o;
}
void swaplib(bool orig){
 string f=orig?"vector-vanilla.so":"vector-switch.so";
 constexpr auto part="pg/lib/postgresql/vector.tmp";
 ifstream in(f,ios::binary);
 ofstream out(part,ios::binary);out<<in.rdbuf();out.close();
 ensure(in&&out&&rename(part,"pg/lib/postgresql/vector.so")==0,"library swap");
}
template<typename F> void par(int c,F f){
 vector<thread> threads;
 for(int j=0;j<c;j++)threads.emplace_back(f,j);
 for(auto& t:threads)t.join();
}
struct Result{unsigned char buf[120]{};};
void execute(DB db,const char* id,Result &out){
 auto r=ok(db,PQexecPrepared(db,"knn",1,&id,nullptr,nullptr,1));
 if(PQntuples(r)!=10||PQnfields(r)!=2||PQgetlength(r,0,0)!=4||PQgetlength(r,0,1)!=8)die("bad result");
 for(int i=0;i<10;i++){
   memcpy(out.buf+i*12,PQgetvalue(r,i,0),4);
   memcpy(out.buf+i*12+4,PQgetvalue(r,i,1),8);
 }
 PQclear(r);
}
int main(int argc,char **argv){
 ensure(argc==6,"arguments");
 string k=argv[1],dim=argv[2],m=argv[3],t=k+m,rank=argv[4],node=argv[5];
 string base="results/"+k+"_"+m+"_";
 ofstream f(base+"trials.csv"),l(base+"latency.csv"),info(base+"plan.txt");
 f<<"dataset,m,c,block,reverse,position,method,ns,queries,errors\n";
 l<<"dataset,m,c,block,reverse,method,qid,ns\n";
 DB stocks[C],dbs[C];
 string sub=" from q"+k+" q cross join lateral (select id,v <-> q.v dist from "+t+" order by v <-> q.v limit 10) r ";
 string query="select r.id,r.dist"+sub+"where q.id=$1";
 auto setup=[&](bool orig){
   swaplib(orig);
   par(C,[&](int j){
     DB b=PQconnectdb("connect_timeout=5");
     if(PQstatus(b)!=CONNECTION_OK)die(PQerrorMessage(b));
     (orig?stocks:dbs)[j]=b;
     sql(b,"load '$libdir/vector'; set max_parallel_workers_per_gather=0; set enable_seqscan=off; set jit=off; set hnsw.iterative_scan=off; set hnsw.ef_search=100; begin read only");
     if(!orig){
        sql(b,"select sx_boot('"+t+"_h',24000,"+dim+","+m+")");
        sql(b,"select sx_use(0,0,0,false)");
        sql(b,"select count(*) from (select v from q"+k+" where id<2000 order by id) q cross join lateral (select id from "+t+" order by v <-> q.v limit 10) r");
        for(int u=1;u<=4;u++)sql(b,"select sx_use("+args[u]+",false)");
     }
     ok(b,PQprepare(b,"knn",query.c_str(),1,nullptr));
     auto r=ok(b,PQexec(b,"explain (analyze,buffers,timing off) execute knn(2001)"));
     string plan;
     for(int a=0;a<PQntuples(r);a++)plan+=string(PQgetvalue(r,a,0))+"\n";
     ensure(plan.find(t+"_h")!=string::npos,"HNSW plan missing "+plan);
     if(!j)info<<(orig?"original\n":"test\n")<<plan<<endl;
     PQclear(r);
   });
 };
 setup(true);setup(false);
 auto ids=[&](string where){
    auto r=ok(stocks[0],PQexec(stocks[0],("select id from q"+k+" where "+where+" order by id").c_str()));
    vector<string> v; for(int i=0;i<PQntuples(r);i++)v.emplace_back(PQgetvalue(r,i,0));PQclear(r);return v;
 };
 auto ev=ids("id>=3000");auto warm=ids("id>=2000 and id<2300");ensure(ev.size()==1536&&warm.size()>=256,"qid size");
 vector<Result> ref(ev.size());
 par(C,[&](int j){for(size_t i=j;i<ev.size();i+=C)execute(stocks[j],ev[i].c_str(),ref[i]);});
 for(int u=1;u<=4;u++){
   sql(dbs[0],"select sx_use("+args[u]+",true)");
   sql(dbs[0],"select count(*)"+sub+"where q.id>=3000");
   auto stats=sql(dbs[0],"select sx_stats()");
   ensure(stats.rfind("1536,",0)==0,"inactive extension "+stats);
   info<<methods[u]<<" "<<stats<<endl;
 }
 mt19937 rng(stoi(rank)*17+stoi(node)*23+stoi(m)*71+20261225);
 int err=0;
 for(int b=0;b<6;b++){
   array<int,5> order={0,1,2,3,4};
   shuffle(order.begin(),order.end(),rng);
   for(int c0=0;c0<2;c0++){
     int c=(b+stoi(node)+c0+stoi(rank))%2?C:1;
     for(int rev=0;rev<2;rev++){
       for(int pos=0;pos<5;pos++){
         int u=order[rev?4-pos:pos]; DB *arr=u?dbs:stocks;
         array<Result,N> results{};array<long long,N> latency{};
         array<Tick::time_point,C> begin,end;
         pthread_barrier_t start;
         pthread_barrier_init(&start,nullptr,c);
         par(c,[&](int j){
           auto db=arr[j];
           if(u)sql(db,"select sx_use("+args[u]+",false)");
           Result tmp;
           for(int i=0;i<6;i++)execute(db,warm[(i*C+j+b*32)%warm.size()].c_str(),tmp);
           pthread_barrier_wait(&start);
           begin[j]=Tick::now();
           for(int i=j;i<N;i+=c){
             auto t0=Tick::now();
             execute(db,ev[b*N+i].c_str(),results[i]);
             latency[i]=chrono::duration_cast<chrono::nanoseconds>(Tick::now()-t0).count();
           }
           end[j]=Tick::now();
         });
         pthread_barrier_destroy(&start);
         auto ns=chrono::duration_cast<chrono::nanoseconds>(*max_element(end.begin(),end.begin()+c)-*min_element(begin.begin(),begin.begin()+c)).count();
         int miss=0;
         for(int i=0;i<N;i++){
            if(memcmp(ref[b*N+i].buf,results[i].buf,120))miss++;
            l<<k<<','<<m<<','<<c<<','<<b<<','<<rev<<','<<methods[u]<<','<<ev[b*N+i]<<','<<latency[i]<<'\n';
         }
         f<<k<<','<<m<<','<<c<<','<<b<<','<<rev<<','<<pos<<','<<methods[u]<<','<<ns<<','<<N<<','<<miss<<endl;
         err+=miss;
       }
     }
   }
 }
 for(auto db:stocks)PQfinish(db);
 for(auto db:dbs)PQfinish(db);
 cout<<t<<" errors="<<err<<endl;
 ensure(err==0,"Top-10 differs from pgvector");
 return 0;
}
