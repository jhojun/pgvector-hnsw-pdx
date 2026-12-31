/* Private read-only PostgreSQL 17 benchmark for immutable pgvector 1.0.0
 * HNSW vector_l2_ops. Dimensions in these five datasets are fixed and
 * divisible by four. TIDs and caches expire with the transaction. */
#include "access/xact.h"
#include "utils/builtins.h"
#include "utils/memutils.h"
#include "miscadmin.h"
#include <immintrin.h>
#define POSMAX 64
#define MXDIM 800
enum Variant {LEARN=0, SINGLE8, HOTROW, HOTPDX, ALLROW, ALLPDX};
typedef struct {
  Oid idx;
  int d,n,L,blocks,variant,limit,threshold;
  int *map,*heat,*rank;
  ItemPointerData *ids;
  uint8 *one,*tiles,*rows,*alltiles,*allrows;
  bool profile;
  uint64 nq,expanded,unvisited,passed,skipped,blocks_tested,hot,used,digest,hist[65];
} PdxLab;
typedef struct {uint8 q8[MXDIM]; int bias8; float err8;} PdxQuery;
static PdxLab *lab=NULL;
static void release_lab(void *unused){lab=NULL;}
static inline void *bigdata(Size n){return MemoryContextAllocHuge(TopTransactionContext,n);}
static inline int lookup_t(PdxLab *a,BlockNumber b,OffsetNumber off){
  int j;
  if(unlikely(b>=(uint32)a->blocks || off>=POSMAX)) elog(ERROR,"TID out of range");
  j=a->map[b*POSMAX+off];
  if(unlikely(j<0||j>=a->n))elog(ERROR,"bad TID mapping");
  return j;
}
static inline int lookup(PdxLab *a,ItemPointer t){return lookup_t(a,ItemPointerGetBlockNumber(t),ItemPointerGetOffsetNumber(t));}
static inline bool normalized(int d){return d==100||d==256;}
typedef struct { int c,id; } Heat;
static int heatcmp(const void *a,const void *b){
  const Heat *x=a,*y=b;
  return x->c==y->c?x->id-y->id:y->c-x->c;
}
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
  if(!superuser()||!XactReadOnly||lab||cap<1||cap>1300000||
     !(m==8||m==16||m==32)||!(d==100||d==128||d==256||d==784))
    elog(ERROR,"Requires experiment role, exact dataset, and new read-only transaction");
  r=index_open(oid,AccessShareLock);
  a=MemoryContextAllocZero(TopTransactionContext,sizeof(*a));
  a->idx=oid;a->L=L;a->d=d;a->blocks=RelationGetNumberOfBlocks(r);
  if(a->blocks<2||a->blocks>500000)elog(ERROR,"check relation size");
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
        a->map[b*POSMAX+off]=j;p=a->one+(Size)j*(d+8);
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
  a->heat=MemoryContextAllocZero(TopTransactionContext,sizeof(int)*a->n);
  cb=MemoryContextAllocZero(TopTransactionContext,sizeof(*cb));cb->func=release_lab;
  MemoryContextRegisterResetCallback(TopTransactionContext,cb);lab=a;
  PG_RETURN_INT32(a->n);
}
static void freeze_rank(PdxLab *a){
  Heat *seq=bigdata(a->n*sizeof(Heat));
  for(int i=0;i<a->n;i++){seq[i].id=i;seq[i].c=a->heat[i];}
  qsort(seq,a->n,sizeof(Heat),heatcmp);
  a->rank=bigdata(a->n*sizeof(int));
  for(int i=0;i<a->n;i++)a->rank[seq[i].id]=i;
  pfree(seq);
}
static void build_blocks(PdxLab *a,uint8 **target,bool pdx,bool full){
  Size sz=a->d+8;
  int L=a->L,count=full?a->n:a->n/5;
  uint8 *mem=bigdata((Size)count*L*sz);
  for(int j=0;j<a->n;j++){
    int rank=full?j:a->rank[j];
    uint8 *p;
    ItemPointer ids;
    if(rank>=count)continue;
    ids=a->ids+(Size)j*L;
    p=mem+(Size)rank*L*sz;
    memset(p,0,L*sz);
    for(int i=0;i<L&&ItemPointerIsValid(ids+i);i++){
      uint8 *x=a->one+(Size)lookup(a,ids+i)*sz;
      if(!pdx)memcpy(p+i*sz,x,sz);
      else for(int l=0;l<sz;l+=4)memcpy(p+l*L+4*i,x+l,4);
    }
    if(!(j%4096))CHECK_FOR_INTERRUPTS();
  }
  *target=mem;
}
PG_FUNCTION_INFO_V1(sx_use);
Datum sx_use(PG_FUNCTION_ARGS){
  int v=PG_GETARG_INT32(0),pct=PG_GETARG_INT32(1),frac=PG_GETARG_INT32(2);
  PdxLab *a=lab;
  Size bytes,sz;
  if(!a||!XactReadOnly||v<0||v>5||pct<0||pct>20||frac<0||frac>100)
    elog(ERROR,"unknown screening policy");
  if(v==LEARN&&a->rank)elog(ERROR,"heat was frozen");
  if(v>LEARN&&!a->rank)freeze_rank(a);
  a->variant=v;a->limit=a->n*pct/100;a->threshold=(a->L*frac+99)/100;
  a->profile=PG_GETARG_BOOL(3);
  a->nq=a->expanded=a->unvisited=a->passed=a->skipped=a->blocks_tested=a->hot=a->used=a->digest=0;
  memset(a->hist,0,sizeof(a->hist));
  if(v==HOTROW&&!a->rows)build_blocks(a,&a->rows,false,false);
  if(v==HOTPDX&&!a->tiles)build_blocks(a,&a->tiles,true,false);
  if(v==ALLROW&&!a->allrows)build_blocks(a,&a->allrows,false,true);
  if(v==ALLPDX&&!a->alltiles)build_blocks(a,&a->alltiles,true,true);
  sz=a->d+8;
  bytes=(Size)a->blocks*POSMAX*4+(Size)a->n*a->L*sizeof(ItemPointerData);
  if(v==HOTROW||v==HOTPDX)bytes+=(Size)a->n*4+(Size)a->limit*a->L*sz;
  if(v>=ALLROW)bytes+=(Size)a->n*a->L*sz;
  else bytes+=(Size)a->n*sz;
  PG_RETURN_INT64(bytes);
}
PG_FUNCTION_INFO_V1(sx_stats);
Datum sx_stats(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  StringInfoData s;
  if(!a)elog(ERROR,"empty state");
  initStringInfo(&s);
  appendStringInfo(&s,"%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu",a->nq,a->expanded,a->unvisited,
       a->passed,a->skipped,a->blocks_tested,a->hot,a->used,a->digest);
  for(int j=0;j<=a->L;j++)appendStringInfo(&s,",%lu",a->hist[j]);
  PG_RETURN_TEXT_P(cstring_to_text(s.data));
}
static void prep_query(PdxLab *a,PdxQuery *q,Datum v){
  if(a->profile)a->nq++;
  if(a->variant!=LEARN)q->bias8=encode8(((Vector*)DatumGetPointer(v))->x,q->q8,&q->err8,a->d,true);
}
static inline void screen(PdxLab *a,PdxQuery *q,int parent,ItemPointer ids,int *slots,
    HnswUnvisited *unvisited,int *un,double upper){
  int n=*un,v=a->variant,L=a->L,d=a->d;
  Size sz=d+8;
  if(v==LEARN){a->heat[parent]++;return;}
  if(a->profile){
    a->expanded++;a->unvisited+=n;
    a->digest=(a->digest*UINT64CONST(1099511628211))^((uint64)parent+1);
  }
  if(n&&upper>0&&isfinite(upper)){
    float scores[64];
    double cutoff=upper*1.0005+1e-7;
    int k=0,pos=-1;
    const uint8 *block=NULL;
    bool ispdx=false;
    if(v==HOTPDX||v==HOTROW){
      pos=a->rank[parent];
      if(pos<a->limit){
        if(a->profile){a->hot++;a->hist[n]++;}
        if(v==HOTROW)block=a->rows+(Size)pos*L*sz;
        else if(n>=a->threshold){block=a->tiles+(Size)pos*L*sz;ispdx=true;}
      }
    }else if(v>=ALLROW){
      ispdx=(v==ALLPDX);
      block=(ispdx?a->alltiles:a->allrows)+(Size)parent*L*sz;
    }
    if(a->profile){a->passed+=n;a->blocks_tested++;if(ispdx)a->used++;}
    if(ispdx)tile8_score(block,q,d,scores,L);
    for(int j=0;j<n;j++){
      int i=slots[j];
      float z=ispdx?scores[i]:row8_score(block?block+(Size)i*sz:a->one+(Size)lookup(a,ids+i)*sz,q,d);
      if((double)z<=cutoff)unvisited[k++]=unvisited[j];
    }
    if(a->profile)a->skipped+=n-k;
    *un=k;
  }
}
