"""Materialize selected PNGs, cross-check source annotations, and summarize usable studies."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import subprocess
import tempfile
import tarfile
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from prepare import LABELS, OUT, ROOT, TARGET, verify_input

ARCHIVE='Galar_Frames_1_to_10.7z'


def supply(selection, archive=ARCHIVE):
    verify_input(archive,archive)
    image_root=OUT/'images'
    members={m for m in selection.member if not (image_root/m).is_file()}
    if not members:
        return
    tool=os.environ.get('GALARP7ZIP')
    if tool:
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8') as listing:
            listing.write('\n'.join(sorted(members))+'\n')
            listing.flush()
            subprocess.run([tool,'x','-y','-bso0','-bsp0',f'-o{image_root}',
                            str(ROOT/archive),'@'+listing.name],check=True)
        missing=[m for m in members if not (image_root/m).is_file()]
        if missing:
            raise RuntimeError(f'Incomplete extraction, missing {len(missing)} PNGs')
        return
    with subprocess.Popen(['tar','-cf','-','--format','ustar','@'+str(ROOT/archive)],stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|',bufsize=1024**2) as tar:
            for entry in tar:
                if entry.name not in members:
                    continue
                dest=image_root/entry.name
                dest.parent.mkdir(parents=True,exist_ok=True)
                tmp=dest.with_suffix('.partial')
                tmp.write_bytes(tar.extractfile(entry).read())
                tmp.replace(dest)
                members.remove(entry.name)
        if proc.wait()!=0 or members:
            raise RuntimeError(f'Incomplete extraction, missing {len(members)} PNGs')


def perceptual(img):
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    resized=cv2.resize(gray,(32,32),interpolation=cv2.INTER_AREA)
    low=cv2.dct(resized.astype('float32'))[:8,:8]
    return np.packbits(low>np.median(low)).tobytes().hex()


def check_inventory(selection):
    inventory=pd.read_csv(OUT/'archive_inventory.csv',dtype={'crc32':str})
    assert not inventory.duplicated(['study_id','frame']).any()
    with zipfile.ZipFile(ROOT/'labels.zip') as z:
        for sid,group in inventory.groupby('study_id'):
            frames=pd.read_csv(z.open(f'{sid}.csv'),usecols=['frame']).frame
            assert set(group.frame)==set(frames),(sid,len(group),len(frames))
    assert set(selection.study_id) <= set(inventory.study_id)
    collisions=inventory.groupby(['size','crc32']).study_id.nunique().gt(1)
    assert not collisions.any(),'Cross-study size/CRC collision: reconcile before release'
    return selection.merge(inventory[['member','size','crc32']],on='member',validate='one_to_one',how='left')


def main():
    planned=pd.read_csv(OUT/'selection.csv')
    selected=check_inventory(planned)
    assert selected['size'].notna().all()
    if OUT.name=='main':
        assert all((OUT/'images'/m).is_file() for m in selected.member)
    else:
        supply(selected)
    def inspect(row):
        path=OUT/'images'/row.member
        data=path.read_bytes()
        assert len(data)==row.size and f'{zlib.crc32(data):08x}'==row.crc32
        img=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
        h,w=img.shape[:2]
        return dict(path=str(path),sha256=hashlib.sha256(data).hexdigest(),
                    pixel_sha256=hashlib.sha256(img.tobytes()).hexdigest(),
                    phash=perceptual(img),width=w,height=h)

    with ThreadPoolExecutor(4) as pool:
        records=[]
        inputs=selected[['member','size','crc32']]
        for start in range(0,len(inputs),4096):
            batch=inputs.iloc[start:start+4096].itertuples(index=False)
            records.extend(pool.map(inspect,batch))
    manifest=pd.concat([selected,pd.DataFrame(records)],axis=1)
    manifest.insert(0,'source','Galar v2')
    manifest.insert(1,'group_id',manifest.study_id.map(lambda sid:f'galar:study:{sid:02d}'))
    manifest['source_label_member']=manifest.study_id.astype(str)+'.csv'
    assert manifest.groupby('pixel_sha256').study_id.nunique().max()==1,'Cross-study re-encoding detected'
    v1=pd.read_csv('datasets/derived/manifest.csv',usecols=['sha256','phash','member','group_id']).drop_duplicates('sha256')
    assert set(v1.sha256).isdisjoint(manifest.sha256)
    pairs=[]
    if OUT.name!='main':
        # Record close visual neighbors for review. Exact encoded and decoded hashing is separate.
        signed=np.array([int(s,16) for s in v1.phash],dtype=np.uint64)
        own=np.array([int(s,16) for s in manifest.phash],dtype=np.uint64)
        study=manifest.study_id.to_numpy()
        pairs=[]
        for i,r in enumerate(manifest.itertuples()):
            dist=np.bitwise_count(signed ^ own[i])
            for idx in np.flatnonzero(dist<=4):
                pairs.append((r.member,'v1',v1.iloc[idx].member,int(dist[idx])))
            dist=np.bitwise_count(own[i+1:] ^ own[i])
            for idx in np.flatnonzero((dist<=4)&(study[i+1:]!=study[i])):
                pairs.append((r.member,'galar',manifest.member.iat[i+1+idx],int(dist[idx])))
        pd.DataFrame(pairs,columns=['left','right_source','right','distance']).to_csv(OUT/'near_candidates.csv',index=False)
    manifest.to_csv(OUT/'manifest.csv',index=False)
    support=pd.read_csv(OUT/'study_labels.csv')
    rows=[]
    for label in LABELS+['blood_fresh','normal_clean_mucosa','worms','reduced_mucosal_view']:
        pos=support[(support.source_label==label)&(support.positive_frames>0)]
        ready=manifest[manifest[label].eq(1)] if label in LABELS else manifest.iloc[:0]
        train=ready[ready.split=='train']
        val=ready[ready.split=='validation']
        reserve=pos[pos.split=='external_03']
        annotated=support[(support.source_label==label)&(support.annotated>0)]
        rows.append(dict(label=label,target_id=TARGET.get(label,label),
             mapping='source_label' if label in LABELS else 'unsupported',
             annotated_development=annotated[annotated.split!='external_03'].study_id.nunique(),
             annotated_external_03=annotated[annotated.split=='external_03'].study_id.nunique(),
             release_development=pos[pos.split!='external_03'].study_id.nunique(),
             added_train=train.study_id.nunique(),added_validation=val.study_id.nunique(),
             added_development=ready.study_id.nunique(),positive_images=len(ready),
             train_positive_frames=len(train),validation_positive_frames=len(val),
             validation_annotated_frames=int(manifest.loc[manifest.split=='validation',label].notna().sum()) if label in LABELS else 0,
             external_03=reserve.study_id.nunique(),external_positive_ids=' '.join(map(str,reserve.study_id)),
             ready_positive_ids=' '.join(map(str,sorted(ready.study_id.unique())))))
    pd.DataFrame(rows).to_csv(OUT/'positive_studies.csv',index=False)
    print(manifest.groupby('split').study_id.agg(['size','nunique']))
    print('pHash candidates:',len(pairs))


if __name__=='__main__':
    main()
