"""Recompute the portfolio metrics from compact historical block totals."""
import csv
from pathlib import Path
import sys
from metrics import report_shards, report_workers

RESULTS = Path(__file__).resolve().parent.parent/'results'


def read(path):
    with path.open() as src:
        header, *rows = csv.reader(src)
    if not rows or not all(len(r)==len(header) for r in rows):
        raise ValueError(path)
    return rows


def check(value, digits, target):
    if round(value,digits)!=target:
        raise ValueError(f'Expected {target}, calculated {value}')


def main():
    neighbors = read(RESULTS/'neighbors.csv')
    fashion = [(int(n),int(u)) for t,n,u in neighbors if t.startswith('fashion')]
    avg = sum(u for _,u in fashion)/sum(n for n,_ in fashion)
    print(f'Fashion-MNIST unvisited neighbors: {avg:.1f} / 32')
    check(avg,1,7.7)
    changes = report_shards(read(RESULTS/'shards.csv'))
    check(changes['fashion'],2,-15.67)
    wins,n,gain = report_workers(read(RESULTS/'workers.csv'))
    assert (wins,n)==(72,90)
    check(gain,2,0.66)
    times = read(RESULTS/'bigann.csv')

    def qps(method, sample='main'):
        a = [(int(n),int(ns)) for tag,m,_,n,ns in times if tag==sample and m==method]
        assert sum(n for n,_ in a)==(2800 if sample=='main' else 11200)
        return sum(n for n,_ in a)*1e9/sum(ns for _,ns in a)

    for m,expected in [('stock',428.9),('one',1029.7),('row',1186.0),('pdx',1206.2),('direct',1106.7)]:
        print(f'{m:8} {qps(m):7.1f} QPS')
        check(qps(m),1,expected)
    retained = 100*qps('direct')/qps('pdx')
    more = 100*(qps('direct','more')/qps('one','more')-1)
    layout = 100*(qps('pdx')/qps('row')-1)
    common,rank,row,pdx,extra = map(int,read(RESULTS/'memory.csv')[0])
    assert row==pdx
    direct,replica = common+extra, common+rank+pdx
    saving = 100*(1-direct/replica)
    print(f'PDX vs row {layout:+.2f}%, direct vs one (5,600 queries) {more:+.2f}%')
    print(f'PDX {replica/1e9:.2f} GB, direct {direct/1e9:.2f} GB')
    print(f'Memory saved {saving:.1f}%, throughput retained {retained:.1f}%')
    check(saving,1,89.8)
    check(retained,1,91.7)
    check(more,2,6.92)
    check(layout,2,1.70)
    accuracy = read(RESULTS/'accuracy.csv')
    comparisons = sum(int(v[4]) for v in accuracy)
    assert len(accuracy)==18 and comparisons==293955
    assert all(int(v[2])*(int(v[3])-1)==int(v[4]) and v[5:7]==['0','0'] for v in accuracy)
    print(f'Top-10 mismatches: 0 / {comparisons:,}')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Run without -O for validation')
    if len(sys.argv)==1:
        main()
    else:
        # Combine paired.csv files from independent worker replicas.
        report_workers([row for path in sys.argv[1:] for row in read(Path(path))])
