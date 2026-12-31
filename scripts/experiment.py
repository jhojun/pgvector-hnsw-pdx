"""Dispatch benchmark suites in the private run.sh workspace."""
import os
import sys
from pathlib import Path
from datasets import SMALL
from loader import sql


def main():
    assert Path(sql('show data_directory')).resolve()==Path('db').resolve()
    mode = sys.argv[1]
    if mode=='worker':
        from workers import run_worker
        run_worker(int(sys.argv[2]) if len(sys.argv)>2 else 1)
    elif mode=='shards':
        from shards import run_shards
        run_shards()
    else:
        import single
        group = {'smoke':['demo'],'single':['big',*SMALL],'big':['big']}[mode]
        if mode=='single' and os.getenv('PDX_DATASET'):
            name = os.environ['PDX_DATASET']
            if name not in group:
                raise ValueError('Unknown dataset')
            group = [name]
        print('Top-10 comparisons:', sum(single.run(k) for k in group))


if __name__=='__main__':
    main()
