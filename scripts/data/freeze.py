"""Materialize role lists and independent acceptance checks."""
import csv
import hashlib
import sys
from collections import Counter, defaultdict
from pathlib import Path
from index_frames import OUT
from partition import read


def main():
    rows=read(OUT/'manifest.csv')
    groups=read(OUT/'groups.csv')
    splits=OUT/'splits'
    splits.mkdir(exist_ok=True)
    for name,predicate in {
        'test':lambda r:r['split']=='test',
        'dev0':lambda r:r['fold']=='0',
        'dev1':lambda r:r['fold']=='1',
    }.items():
        with (splits/(name+'.csv')).open('w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['source','archive_member','member','group_id','class_id','sha256'])
            w.writerows([r[k] for k in ('source','archive_member','member','group_id','class_id','sha256')] for r in rows if predicate(r))
    verify()


def verify():
    rows=read(OUT/'manifest.csv')
    lists={name:read(OUT/'splits'/(name+'.csv')) for name in ('dev0','dev1','test')}
    seen=set()
    for name,items in lists.items():
        expected=[r for r in rows if ('dev'+r['fold'] if r['split']=='development' else 'test')==name]
        assert items==[{k:r[k] for k in items[0]} for r in expected]
        for key in ('group_id','sha256'):
            keys={(key,r[key]) for r in items}
            assert keys.isdisjoint(seen)
            seen.update(keys)
    smoke={p.stem.split('_')[0] for p in Path('datasets/smoke').rglob('*.jpg')}
    assert not smoke & {r['video_id'] for r in rows if r['split']=='test'}
    assert len(rows)==47559 and len({r['class_id'] for r in rows})==15
    assert all(r['detector_loss']=='0' for r in rows if r['box_status']!='valid')
    for c in read(OUT/'classes.csv'):
        for name,items in lists.items():
            assert len({r['group_id'] for r in items if r['class_id']==c['class_id']})==int(c[name+'_groups'])
    bench=read(OUT/'benchmark.csv')
    assert len(bench)==47161
    for k in ('0','1'):
        official=read('datasets/kvasir-source/official_splits/split_'+k+'.csv')
        assert [(r['filename'],r['label']) for r in bench if r['official_fold']==k]==[(r['filename'],r['label']) for r in official]
    print('OK',len(rows),'rows;', {k:len(v) for k,v in lists.items()},'group and SHA-256 intersections = 0')


if __name__=='__main__':
    verify() if '--verify' in sys.argv else main()
