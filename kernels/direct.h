/* Private read-only PostgreSQL 17 benchmark for immutable pgvector 1.0.0
 * HNSW vector_l2_ops. Dimensions in these datasets are fixed and
 * divisible by four. TIDs and caches expire with the transaction. */
#include "access/xact.h"
#include "utils/builtins.h"
#include "utils/memutils.h"
#include "miscadmin.h"
#include <immintrin.h>
#define POSMAX 64
#define MXDIM 800
#include <time.h>

enum Variant {ONE=1,DIRECT=2,DIRECT16=3,PACKED=4,PDX=5};
typedef struct {uint8 *tiles;int limit;} Layout;
typedef struct {
  Oid idx;
  int d,n,L,blocks,variant,limit,threshold;
  int *map,*rank;
  uint32 *eid;
  uint8 *seen;
  ItemPointerData *ids;
  uint8 *one,*tiles,*packed;
  bool profile;
  uint64 nq,expanded,unvisited,passed,skipped,blocks_tested,hot,used,digest,hist[65];
  uint64 distinct,eligible,hit_neighbors;
} PdxLab;
typedef struct {uint8 q8[MXDIM]; int bias8; float err8;} PdxQuery;
static PdxLab *lab=NULL;
static void release_lab(void *unused){lab=NULL;}
static inline void *bigdata(Size n){return MemoryContextAllocHuge(TopTransactionContext,n);}
static inline int lookup_t(PdxLab *a,BlockNumber b,OffsetNumber off){
  int j;
  if(unlikely(b>=(uint32)a->blocks || off>=POSMAX)) elog(ERROR,"TID out of range");
  j=a->map[(Size)b*POSMAX+off];
  if(unlikely(j<0||j>=a->n))elog(ERROR,"bad TID mapping");
  return j;
}
static inline int lookup(PdxLab *a,ItemPointer t){return lookup_t(a,ItemPointerGetBlockNumber(t),ItemPointerGetOffsetNumber(t));}
static inline bool normalized(int d){return d==100||d==256;}
static int encode8(const float *x, uint8 *out, float *err, int d, bool query){
  int s=0,t=0,shift=(normalized(d)?128:0),mult=(normalized(d)?127:1);
  double delta=0;
  for(int l=0;l<d;l++){
    int z=lrintf(x[l]*mult)+shift;
    double e;
    if(z<0||z>255)elog(ERROR,"U8 scale mismatch");
    e=x[l]-(z-shift)/(double)mult;
    delta+=e*e;
    out[l]=query?(z^128):z;
    s+=(z-128)*(z-128);t+=z-128;
  }
  if(!normalized(d)&&delta!=0)elog(ERROR,"Unacknowledged quantization error");
  *err=(float)sqrt(delta);
  return s+(query?256*t:0);
}
#pragma GCC push_options
#pragma GCC target("arch=x86-64-v4,avx512vnni,prefer-vector-width=512")
#pragma GCC optimize("O3")
static inline float bound8(int dist,float err,const PdxQuery *q,int d){
  float lo;
  if(!normalized(d))return (float)dist;
  lo=Max(sqrtf((float)dist)*(1.0f/127.0f)-err-q->err8,0.0f);
  return lo*lo;
}
static float row8_score(const uint8 *x,const PdxQuery *q,int d){
  __m512i acc=_mm512_setzero_si512();
  int i,base;float err;
  for(i=0;i+64<=d;i+=64)
    acc=_mm512_dpbusd_epi32(acc,_mm512_loadu_si512(x+i),_mm512_loadu_si512(q->q8+i));
  if(i<d){
    uint64 mask=(UINT64CONST(1)<<(d-i))-1;
    acc=_mm512_dpbusd_epi32(acc,_mm512_maskz_loadu_epi8(mask,x+i),_mm512_maskz_loadu_epi8(mask,q->q8+i));
  }
  memcpy(&base,x+d,4);memcpy(&err,x+d+4,4);
  return bound8(base+q->bias8-2*_mm512_reduce_add_epi32(acc),err,q,d);
}
/* Each SIMD lane represents an adjacent vertex. One pass uses 16,32 or
 * 64 lanes, depending on the level-zero width of the graph. */
static inline void block8(const uint8 *p,const PdxQuery *q,int d,float *s,int L){
  __m512i acc[4];
  int n=L/16;
  for(int g=0;g<n;g++)acc[g]=_mm512_setzero_si512();
  for(int l=0;l<d;l+=4){
    int v;
    __m512i x;
    memcpy(&v,q->q8+l,4);x=_mm512_set1_epi32(v);
    for(int g=0;g<n;g++)
      acc[g]=_mm512_dpbusd_epi32(acc[g],_mm512_loadu_si512(p+L*l+64*g),x);
  }
  for(int g=0;g<n;g++){
    __m512i base=_mm512_add_epi32(_mm512_loadu_si512(p+L*d+64*g),_mm512_set1_epi32(q->bias8));
    __m512 v=_mm512_cvtepi32_ps(_mm512_sub_epi32(base,_mm512_slli_epi32(acc[g],1)));
    if(normalized(d)){
      __m512 err=_mm512_loadu_ps(p+L*(d+4)+64*g);
      v=_mm512_sub_ps(_mm512_mul_ps(_mm512_sqrt_ps(v),_mm512_set1_ps(1.0f/127.0f)),err);
      v=_mm512_max_ps(_mm512_sub_ps(v,_mm512_set1_ps(q->err8)),_mm512_setzero_ps());
      v=_mm512_mul_ps(v,v);
    }
    _mm512_storeu_ps(s+16*g,v);
  }
}
static void tile8_score(const uint8 *p,const PdxQuery *q,int d,float *s,int L){
  if(L==32)block8(p,q,d,s,32);
  else if(L==16)block8(p,q,d,s,16);
  else block8(p,q,d,s,64);
}
#pragma GCC pop_options

PG_FUNCTION_INFO_V1(sx_boot);
Datum sx_boot(PG_FUNCTION_ARGS){
  Oid oid=PG_GETARG_OID(0);
  int cap=PG_GETARG_INT32(1),d=PG_GETARG_INT32(2),m=PG_GETARG_INT32(3),L=m*2;
  PdxLab *a;
  Relation r;
  MemoryContextCallback *cb;
  if(!superuser()||!XactReadOnly||lab||cap<1||cap>10000000||
     m!=16||!(d==100||d==128||d==256||d==784))
    elog(ERROR,"Requires experiment role, exact dataset, and new read-only transaction");
  r=index_open(oid,AccessShareLock);
  a=MemoryContextAllocZero(TopTransactionContext,sizeof(*a));
  a->idx=oid;a->L=L;a->d=d;a->blocks=RelationGetNumberOfBlocks(r);
  if(a->blocks<2||a->blocks>1600000)elog(ERROR,"check relation size");
  {
    Buffer buf=ReadBuffer(r,0);HnswMetaPage meta;
    LockBuffer(buf,BUFFER_LOCK_SHARE);meta=HnswPageGetMeta(BufferGetPage(buf));
    if(meta->magicNumber!=HNSW_MAGIC_NUMBER||meta->dimensions!=d||meta->m!=m)elog(ERROR,"unexpected graph");
    UnlockReleaseBuffer(buf);
  }
  a->map=bigdata((Size)a->blocks*POSMAX*4);memset(a->map,0xff,(Size)a->blocks*POSMAX*4);
  a->one=bigdata((Size)cap*(d+8));a->ids=bigdata((Size)cap*L*sizeof(ItemPointerData));
  for(int b=1;b<a->blocks;b++){
    Buffer buf=ReadBuffer(r,b);Page page;int max;
    LockBuffer(buf,BUFFER_LOCK_SHARE);page=BufferGetPage(buf);max=PageGetMaxOffsetNumber(page);
    if(max>=POSMAX)elog(ERROR,"too many offsets");
    for(int off=1;off<=max;off++){
      HnswElementTuple et=(HnswElementTuple)PageGetItem(page,PageGetItemId(page,off));
      if(HnswIsElementTuple(et)){
        HnswElementData el;
        ItemPointerData *ids;
        int j=a->n++,norm;uint8 *p;
        if(j>=cap||et->deleted||et->data.dim!=d)elog(ERROR,"unsupported contents");
        a->map[(Size)b*POSMAX+off]=j;p=a->one+(Size)j*(d+8);
        norm=encode8(et->data.x,p,(float*)(p+d+4),d,false);memcpy(p+d,&norm,4);
        el.level=et->level;el.version=et->version;
        el.neighborPage=ItemPointerGetBlockNumber(&et->neighbortid);
        el.neighborOffno=ItemPointerGetOffsetNumber(&et->neighbortid);
        ids=a->ids+(Size)L*j;
        if(el.neighborPage==(BlockNumber)b){
          HnswNeighborTuple nt=(HnswNeighborTuple)PageGetItem(page,PageGetItemId(page,el.neighborOffno));
          if(!HnswIsNeighborTuple(nt)||nt->count!=(el.level+2)*m||nt->version!=el.version)elog(ERROR,"bad links");
          memcpy(ids,nt->indextids+el.level*m,L*sizeof(ItemPointerData));
        }else{
          LockBuffer(buf,BUFFER_LOCK_UNLOCK);
          if(!HnswLoadNeighborTids(&el,ids,r,m,L,0))elog(ERROR,"invalid snapshot");
          LockBuffer(buf,BUFFER_LOCK_SHARE);
        }
      }
    }
    UnlockReleaseBuffer(buf);CHECK_FOR_INTERRUPTS();
  }
  index_close(r,NoLock);
  a->seen=MemoryContextAllocZero(TopTransactionContext,a->n);
  cb=MemoryContextAllocZero(TopTransactionContext,sizeof(*cb));cb->func=release_lab;
  MemoryContextRegisterResetCallback(TopTransactionContext,cb);lab=a;
  PG_RETURN_INT32(a->n);
}
static void pack(PdxLab *a,int j,uint8 *p){
  const Size sz=a->d+8;int L=a->L;
  ItemPointer ids=a->ids+(Size)j*L;
  memset(p,0,L*sz);
  for(int i=0;i<L&&ItemPointerIsValid(ids+i);i++){
    uint8 *x=a->one+(Size)lookup(a,ids+i)*sz;
    for(int l=0;l<sz;l+=4)memcpy(p+l*L+4*i,x+l,4);
  }
}
static void materialize_rows(PdxLab *a,Layout *z){
  Size sz=a->d+8, stride=(Size)a->L*sz;
  a->packed=bigdata((Size)z->limit*stride);
  for(int j=0;j<z->limit;j++){
    uint8 *rows=a->packed+(Size)j*stride;
    uint8 *tile=z->tiles+(Size)j*stride;
    for(int i=0;i<a->L;i++)for(Size l=0;l<sz;l+=4)
      memcpy(rows+(Size)i*sz+l,tile+l*a->L+4*i,4);
    if(j%4096==0)CHECK_FOR_INTERRUPTS();
  }
}
PG_FUNCTION_INFO_V1(sx_stats);
Datum sx_stats(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  StringInfoData s;
  if(!a)elog(ERROR,"empty state");
  initStringInfo(&s);
  appendStringInfo(&s,"%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%d",a->nq,a->expanded,a->unvisited,
       a->passed,a->skipped,a->blocks_tested,a->hot,a->used,a->digest,a->eligible,a->distinct,a->hit_neighbors,a->limit);
  for(int j=0;j<=a->L;j++)appendStringInfo(&s,",%lu",a->hist[j]);
  PG_RETURN_TEXT_P(cstring_to_text(s.data));
}
static void prep_query(PdxLab *a,PdxQuery *q,Datum v){
  if(a->profile)a->nq++;
  q->bias8=encode8(((Vector*)DatumGetPointer(v))->x,q->q8,&q->err8,a->d,true);
}
/* Immutable, transaction-local adjacency array, keyed by parent and by
 * the original neighbor slot (never the packed position after visiting).
 * A value is an offset in rows, not a virtual address or a PostgreSQL TID. */
PG_FUNCTION_INFO_V1(sx_direct);
Datum sx_direct(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  Size edges,base;
  StringInfoData log;
  uint64 valid=0;
  if(!a||!XactReadOnly||a->eid||a->n<1||a->n>10000000||a->L!=32)
    elog(ERROR,"need fresh single graph");
  edges=mul_size((Size)a->n,a->L);
  a->eid=bigdata(mul_size(edges,sizeof(uint32)));
  for(int j=0;j<a->n;j++){
    Size k=(Size)j*a->L;
    ItemPointer ids=a->ids+k;
    int i=0;
    for(;i<a->L && ItemPointerIsValid(ids+i);i++){
      a->eid[k+i]=(uint32)lookup(a,ids+i);
      valid++;
    }
    for(;i<a->L;i++)a->eid[k+i]=UINT32_MAX;
    if((j&8191)==0)CHECK_FOR_INTERRUPTS();
  }
  base=GetMemoryChunkSpace(a->ids)+GetMemoryChunkSpace(a->map)+GetMemoryChunkSpace(a->one);
  initStringInfo(&log);
  appendStringInfo(&log,"[%lu,%lu,%lu,%lu]",base,GetMemoryChunkSpace(a->eid),edges,valid);
  PG_RETURN_TEXT_P(cstring_to_text(log.data));
}
PG_FUNCTION_INFO_V1(sx_check);
Datum sx_check(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  uint64 n=0;
  if(!a||!a->eid||!XactReadOnly)elog(ERROR,"missing edge numbers");
  for(int j=0;j<a->n;j++){
    Size k=(Size)j*a->L;
    for(int i=0;i<a->L;i++){
      ItemPointer id=a->ids+k+i;
      uint32 v=a->eid[k+i];
      if(v==UINT32_MAX){
        if(ItemPointerIsValid(id))elog(ERROR,"non-prefix neighbors");
        continue;
      }
      if(!ItemPointerIsValid(id)||v>=a->n||v!=(uint32)lookup(a,id))
        elog(ERROR,"neighbor mismatch");
      n++;
    }
    if((j&8191)==0)CHECK_FOR_INTERRUPTS();
  }
  PG_RETURN_INT64(n);
}
/* The two full controls use the original parent's identity ranking. */
PG_FUNCTION_INFO_V1(sx_dense);
Datum sx_dense(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  Layout z;
  Size stride,total;
  StringInfoData log;
  if(!a||!a->eid||!XactReadOnly||a->rank)elog(ERROR,"bad state");
  stride=mul_size((Size)a->L,(Size)(a->d+8));total=mul_size(a->n,stride);
  if(total>UINT64CONST(44000000000))elog(ERROR,"unexpected size");
  a->rank=bigdata((Size)a->n*sizeof(int));
  a->tiles=bigdata(total);
  for(int j=0;j<a->n;j++){
    a->rank[j]=j;
    pack(a,j,a->tiles+(Size)j*stride);
    if((j&8191)==0)CHECK_FOR_INTERRUPTS();
  }
  z.limit=a->n;z.tiles=a->tiles;
  materialize_rows(a,&z);
  initStringInfo(&log);
  appendStringInfo(&log,"[%lu,%lu,%lu]",GetMemoryChunkSpace(a->rank),
      GetMemoryChunkSpace(a->packed),GetMemoryChunkSpace(a->tiles));
  PG_RETURN_TEXT_P(cstring_to_text(log.data));
}
PG_FUNCTION_INFO_V1(sx_use);
Datum sx_use(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  int v=PG_GETARG_INT32(0);
  if(!a||!a->eid||!XactReadOnly||v<ONE||v>PDX||(v>=DIRECT16&&!a->rank))
    elog(ERROR,"bad state or variant");
  a->variant=v;a->threshold=(v>=DIRECT16)?16:1;a->limit=(v==ONE)?0:a->n;
  a->profile=PG_GETARG_BOOL(3);
  a->nq=a->expanded=a->unvisited=a->passed=a->skipped=a->blocks_tested=a->hot=a->used=a->digest=0;
  a->eligible=a->distinct=a->hit_neighbors=0;
  memset(a->hist,0,sizeof(a->hist));
  if(a->profile)memset(a->seen,0,a->n);
  PG_RETURN_INT64(v);
}
/* B and C use the same row kernel, exact survivor pass, original TID-based
 * visited set and original parent lookup. The selection is outside the loop. */
static inline void screen(PdxLab *a,PdxQuery *q,int parent,ItemPointer ids,int *slots,
    HnswUnvisited *unvisited,int *un,double upper){
  int n=*un,v=a->variant,L=a->L,d=a->d;
  Size sz=d+8;
  if(a->profile){
    a->expanded++;a->unvisited+=n;
    a->digest=(a->digest*UINT64CONST(1099511628211))^((uint64)parent+1);
  }
  if(n&&upper>0&&isfinite(upper)){
    float scores[64];
    double cutoff=upper*1.0005+1e-7;
    int k=0,pos=parent;
    int mode=v;
    if(v>=DIRECT16){
      pos=a->rank[parent];
      if(pos>=a->limit||n<16)mode=ONE;
    }
    if(a->profile){
      a->passed+=n;a->blocks_tested++;a->eligible+=(n>=a->threshold);
      a->hist[n]++;
      if(mode!=ONE){
        a->used++;a->hit_neighbors+=n;
        if(!a->seen[parent]){a->seen[parent]=1;a->distinct++;}
      }
    }
#define KEEP(candidate) do { if((double)(candidate)<=cutoff)unvisited[k++]=unvisited[j]; } while(0)
    if(mode==ONE){
      for(int j=0;j<n;j++){
        int i=slots[j];
        KEEP(row8_score(a->one+(Size)lookup(a,ids+i)*sz,q,d));
      }
    }else if(mode==DIRECT||mode==DIRECT16){
      const uint32 *id=a->eid+(Size)pos*L;
      for(int j=0;j<n;j++){
        int i=slots[j];
        KEEP(row8_score(a->one+(Size)id[i]*sz,q,d));
      }
    }else if(mode==PACKED){
      const uint8 *row=a->packed+(Size)pos*L*sz;
      for(int j=0;j<n;j++)KEEP(row8_score(row+(Size)slots[j]*sz,q,d));
    }else{
      tile8_score(a->tiles+(Size)pos*L*sz,q,d,scores,L);
      for(int j=0;j<n;j++)KEEP(scores[slots[j]]);
    }
#undef KEEP
    if(a->profile)a->skipped+=n-k;
    *un=k;
  }
}
