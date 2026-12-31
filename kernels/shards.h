/* Experiment only: read-only fixed index, backend-private memory, layer zero,
 * pgvector v1.0.0 on PostgreSQL 17.12, M=16, vector_l2_ops, AVX512F.
 * Every approximate or lower-bound decision precedes pgvector's buffer request.
 * Caches are scoped to one transaction. No on-disk format changes. */
#include "access/xact.h"
#include "utils/builtins.h"
#include "utils/memutils.h"
#include "miscadmin.h"
#include "vecutils.h"
#include <immintrin.h>
#define LANES 32
#define MXDIM 800
#define POSMAX 64
enum LabMode {BASE, IDS, SHARED, PACK, ROW, PDX, NOSKIP, RAW8, RAW32, PCA8, PCA64,
              NORM32, NORM8, FULLPDX, TOP8, PQBOUND, ONPAGE, ROWRAW, SHARED64, ROW64, SHAREDFULL, ROWFULL, TRAIN8, ONE8, ROW8, TILE8, HOT8, NL_MODES};
typedef struct PdxLab {
  Oid idx;
  int d, n, blocks, active, profile;
  int *map;
  uint32 *page_in, *page_out, stamp;
  ItemPointerData *ids;
  float *raw, *pc, *norms, *shared;
  int rank[MXDIM];
  double *u;
  float books[8*16*4];
  char *cache[NL_MODES];
  Size stride[NL_MODES];
  int64 edges, q, expansions, unvisited, eligible, skip, pages, keptpages, pops, tested;
  uint64 digest; int *heat,*hot; uint8 *uints; char *tiles8;
} PdxLab;
typedef struct PdxQuery {
  float v[MXDIM], resnorm;
  uint8 lut[128];
  float unit;
  int mode, k; uint8 q8[MXDIM]; int bias8; float err8;
} PdxQuery;
static PdxLab *lab = NULL;
static void lab_forget(void *arg) {lab=NULL;}
static inline void *bigdata(Size n) {return MemoryContextAllocHuge(TopTransactionContext,n);}
static inline int lookup_t(PdxLab *a,BlockNumber b, OffsetNumber off){
  int j;
  if(unlikely(b>=(uint32)a->blocks || off>=POSMAX)) elog(ERROR,"lab tid invalid");
  j=a->map[b*POSMAX+off];
  if(unlikely(j<0||j>=a->n))elog(ERROR,"lab mapping invalid");
  return j;
}
static inline int lookup(PdxLab *a,ItemPointer t){return lookup_t(a,ItemPointerGetBlockNumber(t),ItemPointerGetOffsetNumber(t));}
static inline int ncoord(int mode,int d){
  if(mode==BASE||mode==IDS)return 0;
  if(mode==RAW8||mode==PCA8||mode==NORM8)return 8;
  if(mode==PCA64||mode==ROW64||mode==SHARED64)return 64;
  if(mode==SHAREDFULL||mode==ROWFULL)return d;
  return mode==FULLPDX?d:32;
}
static inline int column_type(int mode){
  if(mode==RAW8||mode==RAW32||mode==ROWRAW)return 1;
  return (mode==FULLPDX||mode==SHAREDFULL||mode==ROWFULL)?2:0;
}
#pragma GCC push_options
#pragma GCC target("arch=x86-64-v4,prefer-vector-width=512")
#pragma GCC optimize("O3")
static void project(const double *restrict U,const float *restrict x,float *restrict v,int k,int d){
  for(int a=0;a<k;a++){
    const double *w=U+(Size)a*d;
    double s=0;
    for(int b=0;b<d;b++)s+=w[b]*(double)x[b];
    v[a]=(float)s;
  }
}
static float residual(const float *x,const float *p,int d,int k){
  double s=0,t=0;
  for(int i=0;i<d;i++)s+=(double)x[i]*x[i];
  for(int i=0;i<k;i++)t+=(double)p[i]*p[i];
  return (float)sqrt(Max(s-t,0.0));
}
static void pq_table(PdxLab *a,PdxQuery *q){
  float lut[128],max=0;
  for(int i=0;i<128;i++){
    float s=0;
    for(int j=0;j<4;j++){
      float e=a->books[4*i+j]-q->v[(i/16)*4+j];s+=e*e;
    }
    lut[i]=s; max=Max(max,s);
  }
  q->unit=Max(1e-18f,max/255.0f);
  for(int i=0;i<128;i++)q->lut[i]=(uint8)Min(255,(int)(lut[i]/q->unit));
}
/* Two sets of sixteen codes per byte lane, four packed bytes per edge.
 * Each 16-entry lookup table is downward rounded. Sum, take square root,
 * subtract measured PQ reconstruction error, then add residual-norm term. */
static void pq_kernel(const PdxQuery *q,const char *codes,float *s){
  const float *err=(const float*)(codes+128);
  __m256i sum0=_mm256_setzero_si256(),sum1=sum0;
  const __m256i mask=_mm256_set1_epi8(15);
  for(int k=0;k<4;k++){
    __m256i both=_mm256_loadu_si256((const __m256i*)(codes+k*32));
    for(int z=0;z<2;z++){
      const __m256i lut=_mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)(q->lut+k*32+z*16)));
      __m256i v=_mm256_shuffle_epi8(lut,_mm256_and_si256(z?_mm256_srli_epi16(both,4):both,mask));
      sum0=_mm256_add_epi16(sum0,_mm256_cvtepu8_epi16(_mm256_castsi256_si128(v)));
      sum1=_mm256_add_epi16(sum1,_mm256_cvtepu8_epi16(_mm256_extracti128_si256(v,1)));
    }
  }
  for(int z=0;z<2;z++){
    __m512 v=_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(z?sum1:sum0));
    __m512 center=_mm512_sqrt_ps(_mm512_mul_ps(v,_mm512_set1_ps(q->unit)));
    __m512 lo=_mm512_max_ps(_mm512_setzero_ps(),_mm512_sub_ps(center,_mm512_loadu_ps(err+16*z)));
    __m512 rn=_mm512_sub_ps(_mm512_set1_ps(q->resnorm),_mm512_loadu_ps(err+32+z*16));
    _mm512_storeu_ps(s+16*z,_mm512_fmadd_ps(lo,lo,_mm512_mul_ps(rn,rn)));
  }
}
/* Two AVX-512 accumulators, one FP32 lane per neighbor. */
static void tile_kernel(const float *restrict x,const float *restrict q,int k,float *restrict scores){
  __m512 s0=_mm512_setzero_ps(),s1=s0;
  for(int i=0;i<k;i++){
    __m512 b=_mm512_set1_ps(q[i]);
    __m512 a=_mm512_sub_ps(_mm512_loadu_ps(x+32*i),b);
    __m512 c=_mm512_sub_ps(_mm512_loadu_ps(x+32*i+16),b);
    s0=_mm512_fmadd_ps(a,a,s0);s1=_mm512_fmadd_ps(c,c,s1);
  }
  _mm512_storeu_ps(scores,s0);_mm512_storeu_ps(scores+16,s1);
}
static void addnorm(float *scores,const float *n,float qn){
  for(int i=0;i<32;i++){float u=qn-n[i];scores[i]+=u*u;}
}
static void encode_pq(PdxLab *a,const float *x,uint8 *codes,float *errs){
  float err=0;
  for(int z=0;z<8;z++){
    int winner=0;float best=INFINITY;
    for(int j=0;j<16;j++){
      float w=0;
      for(int c=0;c<4;c++){float b=x[z*4+c]-a->books[z*64+j*4+c];w+=b*b;}
      if(w<best){best=w;winner=j;}
    }
    if(z%2)codes[z/2]|=(uint8)(winner<<4);else codes[z/2]=(uint8)winner;
    err+=best;
  }
  *errs=sqrtf(err);
}
#pragma GCC pop_options
PG_FUNCTION_INFO_V1(pdx_boot);
Datum pdx_boot(PG_FUNCTION_ARGS){
  Oid idx=PG_GETARG_OID(0);
  int cap=PG_GETARG_INT32(1),d=PG_GETARG_INT32(2);
  bytea *meta=PG_GETARG_BYTEA_PP(3);
  char *src=VARDATA_ANY(meta);
  Relation r;
  PdxLab *a;
  MemoryContextCallback *cb;
  if(!superuser()||!XactReadOnly||lab!=NULL||cap<1||cap>1300000||d<64||d>MXDIM||VARSIZE_ANY_EXHDR(meta)!=(64*d*8+4*d+8*16*4*4))
    elog(ERROR,"pdx_boot expects a private read-only transaction, verified L2 index, valid metadata and no previous cache");
  r=index_open(idx,AccessShareLock);
  a=MemoryContextAllocZero(TopTransactionContext,sizeof(PdxLab));
  a->d=d; a->idx=idx;
  a->blocks=RelationGetNumberOfBlocks(r);
  if(a->blocks<2 || a->blocks>500000)elog(ERROR,"unexpected block count");
  {
    Buffer b=ReadBuffer(r,0); HnswMetaPage m;
    LockBuffer(b,BUFFER_LOCK_SHARE);
    m=HnswPageGetMeta(BufferGetPage(b));
    if(m->magicNumber!=HNSW_MAGIC_NUMBER||m->dimensions!=d||m->m!=16)elog(ERROR,"bad graph metadata");
    UnlockReleaseBuffer(b);
  }
  a->map=bigdata((Size)a->blocks*POSMAX*sizeof(int));memset(a->map,0xff,(Size)a->blocks*POSMAX*sizeof(int));
  a->page_in=MemoryContextAllocZero(TopTransactionContext,a->blocks*4);
  a->page_out=MemoryContextAllocZero(TopTransactionContext,a->blocks*4);
  a->raw=bigdata((Size)cap*d*4);
  a->pc=bigdata((Size)cap*64*4);
  a->ids=bigdata((Size)cap*32*sizeof(ItemPointerData));
  a->u=bigdata((Size)d*64*8);
  memcpy(a->u,src,d*64*8);src+=d*64*8;
  memcpy(a->rank,src,4*d);src+=4*d;
  memcpy(a->books,src,sizeof(a->books));
  for(int z=0;z<d;z++)if(a->rank[z]<0||a->rank[z]>=d)elog(ERROR,"bad axis");
  for(int b=1;b<a->blocks;b++){
    Buffer buf=ReadBuffer(r,b); Page page; int max;
    LockBuffer(buf,BUFFER_LOCK_SHARE);page=BufferGetPage(buf);
    max=PageGetMaxOffsetNumber(page);
    if(max>=POSMAX)elog(ERROR,"too many TIDs");
    for(int off=1;off<=max;off++){
      HnswElementTuple et=(HnswElementTuple)PageGetItem(page,PageGetItemId(page,off));
      if(HnswIsElementTuple(et)){
        HnswElementData el;
        ItemPointerData *ids;
        int j=a->n++;
        if(j>=cap||et->deleted||et->data.dim!=d)elog(ERROR,"invalid index contents");
        a->map[b*POSMAX+off]=j;
        memcpy(a->raw+(Size)j*d,et->data.x,d*4);
        el.level=et->level;el.version=et->version;
        el.neighborPage=ItemPointerGetBlockNumber(&et->neighbortid);
        el.neighborOffno=ItemPointerGetOffsetNumber(&et->neighbortid);
        ids=a->ids+(Size)32*j;
        if(el.neighborPage==(BlockNumber)b){
          HnswNeighborTuple nt=(HnswNeighborTuple)PageGetItem(page,PageGetItemId(page,el.neighborOffno));
          if(!HnswIsNeighborTuple(nt)||nt->count!=(el.level+2)*16||nt->version!=el.version)elog(ERROR,"bad links");
          memcpy(ids,nt->indextids+el.level*16,32*sizeof(ItemPointerData));
        }else{
          LockBuffer(buf,BUFFER_LOCK_UNLOCK);
          if(!HnswLoadNeighborTids(&el,ids,r,16,32,0))elog(ERROR,"invalid snapshot");
          LockBuffer(buf,BUFFER_LOCK_SHARE);
        }
        for(int i=0;i<32&&ItemPointerIsValid(ids+i);i++)a->edges++;
      }
    }
    UnlockReleaseBuffer(buf);
    CHECK_FOR_INTERRUPTS();
  }
  index_close(r,NoLock);
  for(int i=0;i<a->n;i++){
    project(a->u,a->raw+(Size)i*d,a->pc+(Size)i*64,64,d);
    if(!(i%8192)) CHECK_FOR_INTERRUPTS();
  }
  cb=MemoryContextAllocZero(TopTransactionContext,sizeof(*cb));cb->func=lab_forget;
  MemoryContextRegisterResetCallback(TopTransactionContext,cb);
  lab=a;
  PG_RETURN_TEXT_P(cstring_to_text(psprintf("%d,%ld,%d",a->n,(long)a->edges,a->blocks)));
}
/* L2 screening on four-byte groups. The unsigned/signed offset used in
 * VPDPBUSD cancels exactly in the dot product identity. Internal use on
 * the three fixed datasets only. Input dimensions are divisible by 4. */
typedef struct { int c,id; } Heat;
static int heatcmp(const void *a,const void *b){
  const Heat *x=a,*y=b;
  return x->c==y->c?x->id-y->id:y->c-x->c;
}
static int encode8(const float *x, uint8 *out, float *err, int d, bool query){
  int s=0,t=0,shift=(d==100?128:0),mult=(d==100?127:1);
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
  if(d!=100&&delta!=0)elog(ERROR,"Unacknowledged quantization error");
  *err=(float)sqrt(delta);
  return s+(query?256*t:0);
}
static void setup8(PdxLab *a,int m){
  int d=a->d,n=a->n;
  Size sz=d+8, hdr=32*sizeof(ItemPointerData);
  char *mem;
  if(m==TRAIN8||m==ONE8||m==HOT8){
    a->stride[m]=hdr;
    a->cache[m]=(char*)a->ids;
  }
  if(m==TRAIN8){
    a->heat=MemoryContextAllocZero(TopTransactionContext,sizeof(int)*n);
    return;
  }
  if(!a->uints){
    a->uints=bigdata(n*sz);
    for(int j=0;j<n;j++){
      uint8 *v=a->uints+sz*j;
      int vnorm=encode8(a->raw+(Size)d*j,v,(float*)(v+d+4),d,false);
      memcpy(v+d,&vnorm,4);
    }
  }
  if(m==ONE8)return;
  if(m==HOT8){
    Heat *seq;
    if(!a->heat)elog(ERROR,"Training missing");
    seq=bigdata(n*sizeof(Heat));
    for(int i=0;i<n;i++){seq[i].id=i;seq[i].c=a->heat[i];}
    qsort(seq,n,sizeof(Heat),heatcmp);
    a->hot=bigdata(n*sizeof(int));
    for(int i=0;i<n;i++)a->hot[seq[i].id]=(i<n/20)?i:-1;
    pfree(seq);
    mem=a->tiles8=bigdata((n/20)*32*sz);
  }else{
    a->stride[m]=hdr+32*sz;
    mem=a->cache[m]=bigdata(n*a->stride[m]);
  }
  for(int i=0;i<n;i++){
    ItemPointer ids=a->ids+32*(Size)i;
    uint8 *p;
    if(m==HOT8){
      if(a->hot[i]<0)continue;
      p=(uint8*)mem+a->hot[i]*32*sz;
    }else{
      p=(uint8*)mem+i*a->stride[m];
      memcpy(p,ids,hdr);p+=hdr;
    }
    memset(p,0,32*sz);
    for(int j=0;j<32&&ItemPointerIsValid(ids+j);j++){
      const uint8 *src=a->uints+lookup(a,ids+j)*sz;
      if(m==ROW8)memcpy(p+j*sz,src,sz);
      else for(int l=0;l<sz;l+=4)memcpy(p+l*32+j*4,src+l,4);
    }
    if(!(i%4096))CHECK_FOR_INTERRUPTS();
  }
}
#pragma GCC push_options
#pragma GCC target("arch=x86-64-v4,avx512vnni,prefer-vector-width=512")
#pragma GCC optimize("O3")
static inline float bound8(int dist,float err,const PdxQuery *q,int d){
  float lo;
  if(d!=100)return (float)dist;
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
static void tile8_score(const uint8 *p,const PdxQuery *q,int d,float *s){
  __m512i a=_mm512_setzero_si512(),b=a;
  for(int l=0;l<d;l+=4){
    int v; __m512i x;
    memcpy(&v,q->q8+l,4);
    x=_mm512_set1_epi32(v);
    a=_mm512_dpbusd_epi32(a,_mm512_loadu_si512(p+32*l),x);
    b=_mm512_dpbusd_epi32(b,_mm512_loadu_si512(p+32*l+64),x);
  }
  for(int y=0;y<2;y++){
    __m512i base=_mm512_add_epi32(_mm512_loadu_si512(p+32*d+64*y),_mm512_set1_epi32(q->bias8));
    __m512 v=_mm512_cvtepi32_ps(_mm512_sub_epi32(base,_mm512_slli_epi32(y?b:a,1)));
    if(d==100){
      __m512 err=_mm512_loadu_ps(p+32*(d+4)+64*y);
      v=_mm512_sub_ps(_mm512_mul_ps(_mm512_sqrt_ps(v),_mm512_set1_ps(1.0f/127.0f)),err);
      v=_mm512_max_ps(_mm512_sub_ps(v,_mm512_set1_ps(q->err8)),_mm512_setzero_ps());
      v=_mm512_mul_ps(v,v);
    }
    _mm512_storeu_ps(s+16*y,v);
  }
}
#pragma GCC pop_options
static void filter8(PdxLab *a,PdxQuery *q,HnswElement el,ItemPointer ids,const uint8 *p,int *slots,int len,float *s){
  int m=q->mode,d=a->d;
  if(m==HOT8){
    int j=a->hot[lookup_t(a,el->blkno,el->offno)];
    if(j<0)m=ONE8;
    else{
      if(a->profile)a->pops++;
      p=(const uint8*)a->tiles8+(Size)j*32*(d+8);
    }
  }
  if(m==ONE8||m==ROW8){
    for(int j=0;j<len;j++){
      int i=slots[j];
      const uint8 *x=m==ONE8?a->uints+(Size)lookup(a,ids+i)*(d+8):p+(Size)i*(d+8);
      s[i]=row8_score(x,q,d);
    }
  }else tile8_score(p,q,d,s);
}

static void build_layout(PdxLab *a,int mode){
  int d=a->d,k=ncoord(mode,d),kind=column_type(mode);
  Size hdr=mode==ONPAGE?0:32*sizeof(ItemPointerData);
  Size bytes=hdr+(Size)32*k*4;
  char *p;
  if(mode==BASE)return;
  if(mode>=TRAIN8){setup8(a,mode);return;}
  if(mode==SHARED||mode==PACK||mode==IDS||mode==SHARED64||mode==SHAREDFULL)bytes=hdr;
  if(mode==NORM32||mode==NORM8)bytes+=128;
  if(mode==PQBOUND)bytes=hdr+128+256;
  a->stride[mode]=bytes;
  if((mode==SHARED||mode==PACK)&&!a->shared){
    a->shared=bigdata((Size)a->n*32*4);
    for(int j=0;j<a->n;j++)memcpy(a->shared+(Size)j*32,a->pc+(Size)j*64,128);
  }
  if(mode==IDS||mode==SHARED||mode==PACK||mode==SHARED64||mode==SHAREDFULL){a->cache[mode]=(char*)a->ids;return;}
  if(mode==ONPAGE&&a->cache[PDX]){/* separate dense tiles, no extra IDs */ }
  p=bigdata((Size)a->n*bytes);
  for(int j=0;j<a->n;j++){
    char *rec=p+(Size)j*bytes;
    ItemPointerData *ids=a->ids+(Size)j*32;
    float *out=(float*)(rec+hdr);
    if(hdr)memcpy(rec,ids,hdr);
    memset(out,0,bytes-hdr);
    for(int i=0;i<32&&ItemPointerIsValid(ids+i);i++){
      int u=lookup(a,ids+i);
      float *pc=a->pc+(Size)u*64;
      float *x=a->raw+(Size)u*d;
      if(mode==PQBOUND){
        uint8 codes[4];float err;
        encode_pq(a,pc,codes,&err);
        for(int l=0;l<4;l++)((uint8*)out)[32*l+i]=codes[l];
        out[32+i]=err;out[64+i]=residual(x,pc,d,k);
      }else{
        for(int l=0;l<k;l++){
          float v=kind==1?x[a->rank[l]]:(kind==2?x[l]:pc[l]);
          if(mode==ROW||mode==ROWRAW||mode==ROW64||mode==ROWFULL)out[i*k+l]=v;
          else out[32*l+i]=v;
        }
        if(mode==NORM32||mode==NORM8)out[32*k+i]=residual(x,pc,d,k);
      }
    }
    if(!(j%2048))CHECK_FOR_INTERRUPTS();
  }
  a->cache[mode]=p;
}
PG_FUNCTION_INFO_V1(pdx_choose);
Datum pdx_choose(PG_FUNCTION_ARGS){
  int m=PG_GETARG_INT32(0); PdxLab *a=lab; Size bytes;
  if(!a||!XactReadOnly||m<0||m>=NL_MODES)elog(ERROR,"unknown mode or no boot");
  if(!a->cache[m])build_layout(a,m);
  a->active=m;a->profile=PG_GETARG_BOOL(1);
  a->q=a->expansions=a->unvisited=a->eligible=a->skip=a->pages=a->keptpages=a->pops=a->tested=0;a->digest=0;
  bytes=a->stride[m]*a->n;
  if(m==ONE8||m==HOT8)bytes+=(Size)a->n*(a->d+8);
  if(m==HOT8)bytes+=(Size)a->n*4+(Size)(a->n/20)*32*(a->d+8);
  if(m==SHARED64||m==SHAREDFULL)bytes+=(Size)a->n*ncoord(m,a->d)*4;
  if(m==SHARED||m==PACK)bytes+=(Size)a->n*128;
  if(m)bytes+=(Size)a->blocks*POSMAX*4;
  PG_RETURN_INT64((int64)bytes);
}
PG_FUNCTION_INFO_V1(pdx_stats);
Datum pdx_stats(PG_FUNCTION_ARGS){
  PdxLab *a=lab;
  if(!a)elog(ERROR,"cannot inspect lab state");
  PG_RETURN_TEXT_P(cstring_to_text(psprintf("%ld,%ld,%ld,%ld,%ld,%ld,%ld,%lu,%ld,%ld",
    (long)a->q,(long)a->expansions,(long)a->unvisited,(long)a->eligible,(long)a->skip,
    (long)a->pages,(long)a->keptpages,(unsigned long)a->digest,(long)a->pops,(long)a->tested)));
}
static void prep_query(PdxLab *a,PdxQuery *q,Datum query){
  int m=a->active,k=ncoord(m,a->d);
  float *x=((Vector*)DatumGetPointer(query))->x;
  q->mode=m;q->k=k;
  if(a->profile){a->stamp++;a->q++;}
  if(m==BASE||m==IDS||m==TRAIN8)return;
  if(m>TRAIN8){q->bias8=encode8(x,q->q8,&q->err8,a->d,true);return;}
  if(column_type(m)==1){for(int j=0;j<k;j++)q->v[j]=x[a->rank[j]];}
  else if(column_type(m)==2)memcpy(q->v,x,k*4);
  else project(a->u,x,q->v,k,a->d);
  if(m==PQBOUND||m==NORM32||m==NORM8)q->resnorm=residual(x,q->v,a->d,k);
  if(m==PQBOUND)pq_table(a,q);
}
static void pack_once(PdxLab *a,const PdxQuery *q,ItemPointerData *ids,int n,float *scores){
  float tmp[32*32]={0};
  for(int i=0;i<n;i++){
    const float *vec=a->shared+(Size)lookup(a,ids+i)*32;
    for(int z=0;z<32;z++)tmp[z*32+i]=vec[z];
  }
  tile_kernel(tmp,q->v,32,scores);
}
/* At entry all candidates have been added to pgvector's visited set.
 * Lower-bound filtering uses the threshold at group entry, never SQL LIMIT.
 * Retained TIDs are compacted in the original order. */
static inline void apply_lab(PdxLab *a, PdxQuery *q, HnswElement el, ItemPointerData *ids,
    const float *data,int n,int *slots,HnswUnvisited *unvisited,int *un,double upper){
  int m=q->mode,len=*un,k=q->k;
  uint32 omit=0;
  if(a->profile){
    a->expansions++; a->unvisited+=len;
    a->digest=(a->digest*UINT64CONST(1099511628211)) ^ (((uint64)el->blkno<<16)|el->offno);
  }
  if(m==TRAIN8){a->heat[lookup_t(a,el->blkno,el->offno)]++;return;}
  if(m>IDS&&len>0&&upper>0&&isfinite(upper)){
    float s[32];
    double cutoff=upper*(1.0+0.0005)+1e-7;
    if(a->profile){a->eligible+=len;a->tested++;}
    if(m>TRAIN8)filter8(a,q,el,ids,(const uint8*)data,slots,len,s);
    else if(m==SHARED||m==ROW||m==ROWRAW||m==SHARED64||m==ROW64||m==SHAREDFULL||m==ROWFULL){
      for(int j=0;j<len;j++){
        int i=slots[j];
        const float *v;
        if(m==SHARED||m==SHARED64||m==SHAREDFULL){
          const float *mat=m==SHARED?a->shared:(m==SHARED64?a->pc:a->raw);
          v=mat+(Size)lookup(a,ids+i)*k;
        }else v=data+(Size)i*k;
        s[i]=VectorL2SquaredDistance(k,(float*)v,q->v);
      }
    }else if(m==PACK)pack_once(a,q,ids,n,s);
    else if(m==PQBOUND)pq_kernel(q,(const char*)data,s);
    else{
      tile_kernel(data,q->v,k,s);
      if(m==NORM32||m==NORM8)addnorm(s,data+k*32,q->resnorm);
    }
    if(m==TOP8){
      if(len>8){
        uint32 best=0;
        for(int z=0;z<8;z++){
          float val=INFINITY;int next=0;
          for(int j=0;j<len;j++)
            if(!(best&(1U<<j))&&s[slots[j]]<val){next=j;val=s[slots[j]];}
          best|=(1U<<next);
        }
        omit=~best;
      }
    }else{
      for(int j=0;j<len;j++)if((double)s[slots[j]]>cutoff)omit|=(1U<<j);
      if(m==NOSKIP){__asm__ volatile(""::"r"(omit):"memory");omit=0;}
    }
  }
  if(a->profile){
    for(int j=0;j<len;j++){
      BlockNumber b=ItemPointerGetBlockNumber(&unvisited[j].indextid);
      if(a->page_in[b]!=a->stamp){a->pages++;a->page_in[b]=a->stamp;}
      if((omit&(1U<<j))==0&&a->page_out[b]!=a->stamp){a->keptpages++;a->page_out[b]=a->stamp;}
    }
  }
  if(omit){
    int h=0;
    for(int j=0;j<len;j++)if(!(omit&(1U<<j)))unvisited[h++]=unvisited[j];
    *un=h;
    if(a->profile)a->skip+=len-h;
  }
}
