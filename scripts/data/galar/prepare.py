"""Compare publisher splits and build a group-locked Galar image selection."""
import hashlib
import io
import os
import json
import subprocess
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path('datasets/galar')
OUT=Path(os.environ.get('GALAR_OUTPUT', ROOT/'prepared'))
PATHOLOGY=['ulcer','polyp','active bleeding','blood','erythema','erosion','angiectasia','IBD','foreign body','esophagitis','varices','hematin','celiac','cancer','lymphangioectasis']
TECH=['good view','reduced view','no view','bubbles','dirt']
LANDMARKS=['z-line','pylorus','ampulla of vater','ileocecal valve']
REGIONS=['mouth','esophagus','stomach','small intestine','colon']
LABELS=PATHOLOGY+TECH+LANDMARKS+REGIONS
TARGET={label:label.lower().replace(' ','_').replace('-','_') for label in LABELS}
TARGET.update({'hematin':'blood_hematin','lymphangioectasis':'lymphangiectasia','blood':'galar_blood',
               'active bleeding':'galar_active_bleeding','reduced view':'galar_reduced_view'})
AUTH_VALID='splits_publication/section/split_0/val.csv'


def verify_input(name,release_file):
    ref=next(f for f in json.loads((ROOT/'release.json').read_text())['files'] if f['name']==release_file)
    dest=ROOT/name
    with dest.open('rb') as stream:
        assert hashlib.file_digest(stream,'md5').hexdigest()==ref['supplied_md5'],name


def small_source(name,release_file):
    dest=ROOT/name
    if not dest.exists():
        ref=next(f for f in json.loads((ROOT/'release.json').read_text())['files'] if f['name']==release_file)
        tmp=dest.with_suffix(dest.suffix+'.download')
        subprocess.run(['curl','-fsSL','--retry','3',ref['download_url'],'-o',str(tmp)],check=True)
        with tmp.open('rb') as stream:
            assert hashlib.file_digest(stream,'md5').hexdigest()==ref['supplied_md5'],name
        tmp.replace(dest)
    verify_input(name,release_file)


def author_groups():
    results=[]
    authors={}
    with zipfile.ZipFile(ROOT/'splits.zip') as z:
        for name in sorted(n for n in z.namelist() if n.endswith('.csv')):
            ids=set()
            n=0
            for chunk in pd.read_csv(z.open(name),usecols=['path'],chunksize=200000):
                ids.update(map(int,chunk.path.str.partition('/')[0].unique()))
                n+=len(chunk)
            authors[name]=ids
            results.append(dict(member=name,rows=n,study_ids=' '.join(map(str,sorted(ids))),
                                external_ids=' '.join(map(str,sorted(i for i in ids if i>60)))))
    for row in results:
        key=row['member']
        overlap=authors[key] & authors[key.replace('/val.csv','/train.csv')] if key.endswith('/val.csv') else set()
        row['shared_with_train']=' '.join(map(str,sorted(overlap)))
    assert authors['splits_publication/section/test.csv']==set(range(61,81))
    assert authors[AUTH_VALID]|authors[AUTH_VALID.replace('/val.csv','/train.csv')]==set(range(1,61))
    pd.DataFrame(results).to_csv(OUT/'author_splits.csv',index=False)
    return authors[AUTH_VALID]


def spaced(indices,limit):
    if len(indices)<=limit:
        return indices
    return indices[np.linspace(0,len(indices)-1,limit,dtype=int)]


def select_train(d, expanded=False, extra_angiectasia=False):
    selected={}
    hard=set()
    pathology=d[PATHOLOGY].eq(1).any(axis=1).to_numpy()
    frames=d.frame.to_numpy()
    stride=int(np.median(np.diff(frames)))
    for label in PATHOLOGY+LANDMARKS+TECH:
        if label not in d:
            continue
        pos=np.flatnonzero(d[label].eq(1))
        if not len(pos):
            continue
        episodes=np.split(pos,np.where((np.diff(pos)>1)|(np.diff(frames[pos])>stride))[0]+1)
        for j in spaced(np.arange(len(episodes)),36):
            ep=episodes[j]
            middle=int(ep[len(ep)//2])
            sample = [middle]
            if expanded and (label in {'ulcer','polyp','erosion','erythema','lymphangioectasis'} or
                             (extra_angiectasia and label=='angiectasia')):
                sample = spaced(ep, min(7, 1 + (len(ep)-1)//5))
            for i in sample:
                selected.setdefault(i,set()).add(label)
            if label in PATHOLOGY:
                hard.update(i for i in (ep[0]-1,ep[-1]+1) if 0<=i<len(d) and not pathology[i])
    for i in spaced(np.array(sorted(hard),dtype=int),96):
        selected.setdefault(i,set()).add('hard_negative_adjacent')
    if all(label in d for label in TECH):
        bad=np.flatnonzero(~pathology & d[['no view','dirt','bubbles']].eq(1).any(axis=1).to_numpy())
        for i in spaced(bad,32):
            selected.setdefault(i,set()).add('hard_negative_quality')
    for i in spaced(np.flatnonzero(~pathology),96):
        selected.setdefault(i,set()).add('ordinary_no_listed_pathology')
    return selected


def main():
    OUT.mkdir(exist_ok=True)
    for name,release in [('labels.zip','20251215_Labels_Updated.zip'),('metadata.7z','Galar_labels_and_metadata.7z'),('splits.zip','Galar_splits.zip')]:
        small_source(name,release)
    val=author_groups()
    expected=pd.read_csv(ROOT/'counts-by-study.csv',index_col=0)
    meta=pd.read_csv(io.BytesIO(subprocess.check_output(['tar','xOf',str(ROOT/'metadata.7z'),'metadata.csv']))).set_index('File Name')
    studies=[]
    availability=[]
    selected=[]
    with zipfile.ZipFile(ROOT/'labels.zip') as z:
        for sid in range(1,81):
            split='external_03' if sid>=61 else 'validation' if sid in val else 'train'
            d=pd.read_csv(z.open(f'{sid}.csv'))
            assert d.frame.is_unique and d.frame.is_monotonic_increasing
            studies.append(dict(study_id=sid,split=split,center='Dippoldiswalde' if sid>=61 else 'Dresden',
                system=meta.at[sid,'Capsule System'],label_rows=len(d),source_member=f'{sid}.csv'))
            for label in LABELS:
                vals=d[label].dropna() if label in d else pd.Series(dtype=float)
                assert set(vals.unique()) <= {0,1}
                n=int(vals.sum())
                reference=expected.at[f'{sid}.csv',label]
                assert pd.isna(reference) if label not in d else n==reference
                availability.append(dict(study_id=sid,split=split,source_label=label,mapped_id=TARGET[label],
                     annotated=len(vals),unknown=len(d)-len(vals),positive_frames=n))
            if sid<= (60 if OUT.name=='main' else 10):
                weights={}
                if split=='train':
                    chosen=select_train(d, expanded=OUT.name=='main', extra_angiectasia=sid>10)
                elif OUT.name=='main':
                    chosen={}
                    rng=np.random.default_rng(20261127+sid)
                    positive=d[PATHOLOGY].to_numpy() @ (1 << np.arange(len(PATHOLOGY)))
                    strata=pd.DataFrame({'time':d.frame//max(1,(d.frame.max()+1)//32),'pattern':positive})
                    for (_,pattern),group in strata.groupby(['time','pattern']):
                        k=min(len(group), 16 if pattern else 24)
                        for i in rng.choice(group.index,k,replace=False):
                            chosen[i]={'validation_time_pathology_stratum'}
                            weights[i]=len(group)/k
                else:
                    chosen=dict.fromkeys(range(len(d)),{'all_validation'})
                indices=sorted(chosen)
                subset=d.iloc[indices].reindex(columns=['frame','section']+LABELS).copy()
                subset.insert(0,'study_id',sid)
                subset.insert(1,'split',split)
                subset['reason']=['|'.join(sorted(chosen[i])) for i in indices]
                if OUT.name=='main':
                    subset['evaluation_weight']=[weights.get(i,np.nan) for i in indices]
                subset['member']=[f'{sid}/frame_{frame:06d}.PNG' for frame in subset.frame]
                selected.append(subset)
    pd.DataFrame(studies).to_csv(OUT/'studies.csv',index=False)
    pd.DataFrame(studies).query("split=='external_03'").to_csv(OUT/'external_03.csv',index=False)
    pd.DataFrame(availability).to_csv(OUT/'study_labels.csv',index=False)
    pd.concat(selected).to_csv(OUT/'selection.csv',index=False)
    codebook=[dict(source_label=l,target_id=TARGET[l],role='finding' if l in PATHOLOGY else 'quality' if l in TECH else 'landmark' if l in LANDMARKS else 'region',
              rule={'blood':'Кровь в кадре. Свежесть не подтверждена','active bleeding':'Отдельная авторская метка активности',
                    'good view':'Перекрыто менее 50%. Нормальность не установлена','reduced view':'Перекрыто более 50%',
                    'no view':'Перекрыто более 95%','IBD':'Авторская покадровая метка ВЗК'}.get(l,'Покадровая авторская метка')) for l in LABELS]
    for absent in ['blood_fresh','normal_clean_mucosa','worms','reduced_mucosal_view']:
        codebook.append(dict(source_label='',target_id=absent,role='unsupported',rule='Прямое соответствие не подтверждено'))
    pd.DataFrame(codebook).to_csv(OUT/'label_map.csv',index=False)


if __name__=='__main__':
    main()
