from pathlib import Path
s=Path('pgvector-1.0.0/src/hnswutils.c').read_text()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a))
    s=s.replace(a,b)
rep('/*\n * Load unvisited neighbors from disk', '#include "pdx_lab.h"\n\n/*\n * Load unvisited neighbors from disk')
i=s.index('static void\nHnswLoadUnvisitedFromDisk')
j=s.index('#ifdef HNSW_USE_READ_STREAM',i)
orig=s[i:j]
p=orig.replace('HnswSearchState * searchState)','HnswSearchState * searchState, PdxLab *p, PdxQuery *pq, double threshold)')
p=p.replace('ItemPointerData indextids[HNSW_MAX_M * 2];','''ItemPointerData indextids[HNSW_MAX_M * 2];
    int slots[32], nslots=0;
    const float *tile=NULL;
    bool cached=false;
    if(p&&pq->mode!=BASE){
        int id=lookup_t(p,element->blkno,element->offno);
        char *record=p->cache[pq->mode]+p->stride[pq->mode]*id;
        if(pq->mode!=ONPAGE){
            memcpy(indextids,record,32*sizeof(ItemPointerData));
            record+=32*sizeof(ItemPointerData);
            cached=true;
        }
        tile=(const float*)record;
    }''')
p=p.replace('if (HnswLoadNeighborTids','if (cached || HnswLoadNeighborTids')
p=p.replace('tidhash_insert(v->tids, *indextid, &found);','if(p)nslots=i+1;\n            tidhash_insert(v->tids, *indextid, &found);')
p=p.replace('unvisited[(*unvisitedLength)++].indextid = *indextid;','if(p)slots[*unvisitedLength]=i;\n                unvisited[(*unvisitedLength)++].indextid = *indextid;')
p+='    if(p)apply_lab(p,pq,element,indextids,tile,nslots,slots,unvisited,unvisitedLength,threshold);\n'
rep(orig,p)
rep('searchState->unvisited = palloc_array_checked(HnswUnvisited, lm);','''PdxLab *pdx=NULL;
    PdxQuery pq={0};
    if(lab && !inMemory && lc==0 && !inserting && !skipElement && !discarded && m==16 &&
        index->rd_id==lab->idx && XactReadOnly && DatumGetPointer(q->value)!=NULL){
        pdx=lab;
        prep_query(pdx,&pq,q->value);
    }
    searchState->unvisited = palloc_array_checked(HnswUnvisited, lm);''')
rep('v, index, m, lm, lc, searchState);','v, index, m, lm, lc, searchState, pdx, &pq, wlen>=ef?f->distance:-1);')
Path('lab/src/hnswutils.c').write_text(s)
