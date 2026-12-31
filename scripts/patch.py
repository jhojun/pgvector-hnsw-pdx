from pathlib import Path
s=Path('pgvector-1.0.0/src/hnswutils.c').read_text()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a))
    s=s.replace(a,b)
rep('/*\n * Load unvisited neighbors from disk', '#include "switch.h"\n\n/*\n * Load unvisited neighbors from disk')
i=s.index('static void\nHnswLoadUnvisitedFromDisk')
j=s.index('#ifdef HNSW_USE_READ_STREAM',i)
orig=s[i:j]
p=orig.replace('HnswSearchState * searchState)','HnswSearchState * searchState, PdxLab *p, PdxQuery *pq, double threshold)')
p=p.replace('ItemPointerData indextids[HNSW_MAX_M * 2];','''ItemPointerData indextids[HNSW_MAX_M * 2];
    int slots[64], parent=-1;
    if(p){
        parent=lookup_t(p,element->blkno,element->offno);
        memcpy(indextids,p->ids+(Size)parent*lm,lm*sizeof(ItemPointerData));
    }''')
p=p.replace('if (HnswLoadNeighborTids','if (p || HnswLoadNeighborTids')
p=p.replace('unvisited[(*unvisitedLength)++].indextid = *indextid;','if(p)slots[*unvisitedLength]=i;\n                unvisited[(*unvisitedLength)++].indextid = *indextid;')
p+='    if(p)screen(p,pq,parent,indextids,slots,unvisited,unvisitedLength,threshold);\n'
rep(orig,p)
rep('searchState->unvisited = palloc_array_checked(HnswUnvisited, lm);','''PdxLab *pdx=NULL;
    PdxQuery pq;
    if(lab && !inMemory && lc==0 && !inserting && !skipElement && !discarded && lm==lab->L &&
        index->rd_id==lab->idx && XactReadOnly && DatumGetPointer(q->value)!=NULL){
        pdx=lab;
        prep_query(pdx,&pq,q->value);
    }
    searchState->unvisited = palloc_array_checked(HnswUnvisited, lm);''')
rep('v, index, m, lm, lc, searchState);','v, index, m, lm, lc, searchState, pdx, &pq, wlen>=ef?f->distance:-1);')
Path('lab/src/hnswutils.c').write_text(s)
