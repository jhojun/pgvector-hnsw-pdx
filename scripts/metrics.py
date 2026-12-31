"""Shared arithmetic for historical measurements and fresh worker runs."""
from collections import defaultdict
from statistics import median


def worker_pairs(node,trials):
    blocks = defaultdict(dict)
    for row in trials:
        assert int(row['errors'])==0 and int(row['queries'])==256
        k = (node,row['dataset'],int(row['m']),int(row['c']),int(row['block']))
        policy = (row['method'],int(row['reverse']))
        assert policy not in blocks[k] and int(row['ns'])>0
        blocks[k][policy] = int(row['ns'])
    pairs = []
    for key,times in sorted(blocks.items()):
        assert len(times)==10
        a,b = (sum(times[m,r] for r in (0,1)) for m in ('static','switch'))
        pairs.append((*key,a,b))
    return pairs


def report_workers(rows):
    groups = defaultdict(dict)
    for node,ds,m,c,block,base,test in rows:
        group = groups[node,ds,int(m),int(c)]
        assert int(block) not in group
        group[int(block)] = 100*(int(base)/int(test)-1)
    assert all(set(s)==set(range(6)) for s in groups.values())
    changes = [median(d.values()) for d in groups.values()]
    wins = sum(d>0 for d in changes)
    print(f'Switch vs fixed PDX: {wins}/{len(changes)}, median {median(changes):+.2f}%')
    return wins,len(changes),median(changes)


def report_shards(rows):
    by_dataset = defaultdict(list)
    for k, block, row_ms, pdx_ms in rows:
        by_dataset[k].append(100*(float(row_ms)/float(pdx_ms)-1))
    assert all(len(v)==14 for v in by_dataset.values())
    changes = {k:median(v) for k,v in by_dataset.items()}
    print('PDX vs row, median server speed change (%):',
          {k:round(d,2) for k,d in changes.items()})
    return changes
