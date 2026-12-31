#include <libpq-fe.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <chrono>
using Timer=std::chrono::steady_clock;
// Input is PostgreSQL's binary vector, results are int4 and float8 in network byte order.
extern "C" int run_live(PGconn *db, const char *vec, int width,int n,int64_t *ns,int32_t *ids,double *ds) {
    const int binary=1;
    for(int j=0;j<n;j++){
        const char *val=vec+size_t(j)*width;
        auto start=Timer::now();
        auto r=PQexecPrepared(db,"ann",1,&val,&width,&binary,1);
        if(!r||PQresultStatus(r)!=PGRES_TUPLES_OK||PQntuples(r)!=10||PQnfields(r)!=2){
            std::fprintf(stderr,"PQ error %s\n",PQerrorMessage(db));if(r)PQclear(r);return -1;
        }
        for(int i=0;i<10;i++){
            if(PQgetlength(r,i,0)!=4||PQgetlength(r,i,1)!=8){PQclear(r);return -2;}
            uint32_t id;uint64_t dist;
            std::memcpy(&id,PQgetvalue(r,i,0),4);std::memcpy(&dist,PQgetvalue(r,i,1),8);
            ids[j*10+i]=int32_t(__builtin_bswap32(id));
            dist=__builtin_bswap64(dist);std::memcpy(ds+j*10+i,&dist,8);
        }
        PQclear(r);
        ns[j]=std::chrono::duration_cast<std::chrono::nanoseconds>(Timer::now()-start).count();
    }
    return 0;
}
