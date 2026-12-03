"""Freeze one test set and two development validation folds."""
import csv
from collections import Counter, defaultdict
from pathlib import Path
import random
import numpy as np
from index_frames import OUT, write

SEED = 20261126
NAMES = dict(ampulla_of_vater='Большой дуоденальный сосочек',angiectasia='Ангиоэктазия',
    blood_fresh='Свежая кровь',blood_hematin='Гематин',erosion='Эрозия',erythema='Эритема',
    foreign_body='Инородное тело',ileocecal_valve='Илеоцекальный клапан',lymphangiectasia='Лимфангиэктазия',
    normal_clean_mucosa='Нормальная чистая слизистая',polyp='Полип',pylorus='Привратник',
    reduced_mucosal_view='Ограниченный обзор слизистой',ulcer='Язва',worms='Гельминты')
OFF = dict(Blood='blood_fresh',Normal='normal_clean_mucosa',Erythematous='erythema',
    **{'Foreign Bodies':'foreign_body','Ileo-cecal valve':'ileocecal_valve'})


def read(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def main():
    rows = read(OUT/'frame_index.csv') + read(OUT/'aiims_frames.csv')
    videos = sorted({r['video_id'] for r in rows})
    parent = {v:v for v in videos}

    def root(v):
        while parent[v]!=v:
            v=parent[v]
        return v

    def link(a,b):
        a,b=sorted((root(a),root(b)))
        parent[b]=a

    # Cross-class patient correspondence was not released by AIIMS.
    aiims=[v for v in videos if v.startswith('AIIMS-')]
    for v in aiims:
        link(aiims[0],v)
    sha={}
    for r in rows:
        link(sha.setdefault(r['sha256'],r['video_id']),r['video_id'])
    sig=np.array([int(r['phash'],16) for r in rows],dtype=np.uint64)
    ids=np.array([videos.index(r['video_id']) for r in rows])
    pairs=[]
    for i,r in enumerate(rows):
        distances=np.bitwise_count(sig[i+1:] ^ sig[i])
        for offset in np.flatnonzero((distances<=4)&(ids[i+1:]!=ids[i])):
            s=rows[i+1+offset]
            pairs.append(dict(left=r['member'],right=s['member'],left_video=r['video_id'],
                              right_video=s['video_id'],distance=int(distances[offset])))

    with (OUT/'near_pairs.csv').open('w') as f:
        w=csv.DictWriter(f,['left','right','left_video','right_video','distance'],lineterminator='\n')
        w.writeheader()
        w.writerows(pairs)
    from review import main as screen
    screen()
    reviewed = read(OUT/'near_screen.csv')
    decisions = read(Path('scripts/data/reviewed_pairs.csv'))
    expected = {(r['left'],r['right']) for r in decisions}
    assert expected == {(r['left'],r['right']) for r in reviewed if r['candidate']=='1'}
    for r in reviewed:
        if (r['left'],r['right']) in expected:
            link(r['left_video'],r['right_video'])
    smoke={root(p.stem.split('_')[0]) for p in Path('datasets/smoke').rglob('*.jpg')}
    groups=sorted({root(v) for v in videos})
    classes=list(NAMES)
    counts=np.zeros((len(groups),len(classes)),dtype=int)
    for r in rows:
        r['group_id']=root(r['video_id'])
        counts[groups.index(r['group_id']),classes.index(r['class_id'])]+=1
    # Choose the assignment with maximal supported class coverage, then balance frame counts.
    rng=np.random.default_rng(SEED)
    eligible=[i for i,g in enumerate(groups) if g not in smoke and not g.startswith('AIIMS')]
    # AIIMS provides the only worms group. Keep it available for training.
    best=None
    for _ in range(16000):
        part=rng.integers(0,2,len(groups))
        part[rng.choice(eligible,round(len(groups)*.2),replace=False)]=2
        totals=np.array([counts[part==k].sum(axis=0) for k in range(3)])
        fractions=totals/counts.sum(axis=0)
        support=totals>0
        score=(int(np.all(support[:2],axis=0).sum()),int(support.sum()),
               -float(np.abs(fractions-np.array([[.4],[.4],[.2]])).sum()))
        if best is None or score>best:
            best,assignment=score,part.copy()
    official={}
    bench=[]
    for k in range(2):
        for item in read(f'datasets/kvasir-source/official_splits/split_{k}.csv'):
            label=item['label']
            cls=OFF.get(label,label.lower().replace(' ','_'))
            key=(item['filename'],cls)
            assert key not in official
            official[key]=k
            bench.append(dict(**item,class_id=cls,official_fold=k,
                              direction_0_to_1=('train','test')[k],direction_1_to_0=('test','train')[k]))
    found=set()
    for r in rows:
        k=assignment[groups.index(r['group_id'])]
        r.update(split='test' if k==2 else 'development',fold='' if k==2 else int(k))
        key=r['filename'],r['class_id']
        r['official_fold']=official.get(key,'')
        if key in official:
            found.add(key)
    assert found==set(official),set(official)-found
    write('benchmark.csv',bench)
    write('manifest.csv',rows)
    write('groups.csv',[dict(video_id=v,group_id=root(v),partition=['dev0','dev1','test'][assignment[groups.index(root(v))]],
        smoke_group=int(root(v) in smoke)) for v in videos])
    metrics=[]
    for cls in classes:
        subset=[r for r in rows if r['class_id']==cls]
        entry=dict(class_id=cls,name_ru=NAMES[cls],role=('ориентир' if cls in ('ampulla_of_vater','ileocecal_valve','pylorus')
            else 'качество' if cls=='reduced_mucosal_view' else 'норма' if cls=='normal_clean_mucosa' else 'находка'),
            source_labels='|'.join(sorted({r['source_class'] for r in subset})),
            official_labels='|'.join(sorted({r['label'] for r in bench if r['class_id']==cls})),
            frames=len(subset),videos=len({r['video_id'] for r in subset}),groups=len({r['group_id'] for r in subset}))
        for k,part in enumerate(('dev0','dev1','test')):
            entry[part+'_groups']=len({r['group_id'] for r in subset if assignment[groups.index(r['group_id'])]==k})
        entry['evaluation']=('описательно' if not all(entry[p+'_groups'] for p in ('dev0','dev1','test')) else 'групповая CV и test')
        metrics.append(entry)
    write('classes.csv',metrics)
    tally=Counter((r['class_id'],r['group_id'],r['split'],r['fold']) for r in rows)
    boxed=Counter((r['class_id'],r['group_id'],r['split'],r['fold']) for r in rows if int(r['detector_loss']))
    write('class_groups.csv',[dict(zip(('class_id','group_id','split','fold'),k),frames=n,frames_with_valid_boxes=boxed[k]) for k,n in sorted(tally.items())])
    print(len(rows),len(groups),len(pairs),best)


if __name__=='__main__':
    main()
