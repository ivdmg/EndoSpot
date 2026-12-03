"""Audit Galar development and render original, model input, and neighbor examples."""
import json
from pathlib import Path
import re
import sys
import zipfile
import zlib

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'ml'))
from main import tensor

ROOT=Path('datasets/galar')
DATA=ROOT/'main'
OUT=Path('reports/recovery')
SHEETS=OUT/'galar-sheets'
SEED=20261128


def contact_sheet(path,samples,local):
    canvas=Image.new('RGB',(1030,len(samples)*283),'#171b21')
    draw=ImageDraw.Draw(canvas)
    for j,(row,context) in enumerate(samples):
        y=j*283
        image_path=local[row.study_id,row.frame]
        with Image.open(image_path) as im:
            native=im.convert('RGB')
            native.thumbnail((260,224),Image.Resampling.LANCZOS)
            canvas.paste(native,(6,y+39))
        inp=tensor(image_path,224)
        canvas.paste(Image.fromarray(inp.mul(255).round().byte().permute(1,2,0).numpy()),(274,y+39))
        draw.text((6,y+6),f'{row.split}  study {row.study_id}  frame {row.frame}  {row.width}x{row.height}',fill='white')
        draw.text((6,y+22),'Original (preview)',fill='white')
        draw.text((274,y+22),'Exact YOLO input 224',fill='white')
        draw.text((510,y+22),'CSV neighbors (frame; source label)',fill='white')
        for k,entry in enumerate(context):
            x=510+k*101
            if entry['local_path']:
                with Image.open(entry['local_path']) as im:
                    view=im.convert('RGB')
                    view.thumbnail((94,94))
                    canvas.paste(view,(x,y+42))
            else:
                draw.text((x,y+76),'No local PNG',fill='#a7b2bd')
            draw.text((x,y+142),f"{entry['frame']} | {entry['value']}",fill='white')
        draw.text((510,y+182),'Review with clinical expert before relabeling.',fill='#f6c485')
    canvas.save(path,quality=91)


def main():
    SHEETS.mkdir(parents=True,exist_ok=True)
    m=pd.read_csv(DATA/'manifest.csv',dtype={'crc32':str})
    registry=pd.read_csv(DATA/'studies.csv')
    assert set(m.study_id)==set(range(1,61))
    assert m.study_id.map(registry.set_index('study_id').split).equals(m.split)
    planned=pd.read_csv(DATA/'selection.csv',usecols=['study_id','frame','member'])
    pd.testing.assert_frame_equal(m[list(planned.columns)],planned)
    idx=pd.read_csv(DATA/'archive_inventory.csv',dtype={'crc32':str})
    idx=idx[idx.study_id<=60]
    joined=m.merge(idx,on=['study_id','frame','member','size','crc32'],validate='one_to_one')
    assert len(joined)==len(m)==25737
    for r in joined.itertuples():
        match=re.fullmatch(r'(\d+)/frame_(\d+)\.PNG',r.member)
        assert match and tuple(map(int,match.groups()))==(r.study_id,r.frame)
        assert Path(r.path)==DATA/'images'/r.member
        payload=Path(r.path).read_bytes()
        assert len(payload)==r.size and f'{zlib.crc32(payload):08x}'==r.crc32
    local={(r.study_id,r.frame):r.path for r in m.itertuples()}
    pilot=pd.read_csv(ROOT/'prepared/manifest.csv')
    for r in pilot.itertuples():
        if r.study_id<=60 and Path(r.path).is_file():
            local.setdefault((r.study_id,r.frame),r.path)
    labels=pd.read_csv(DATA/'label_map.csv',keep_default_na=False)
    classes=dict(zip(labels.target_id,labels.source_label))
    timeline={}
    stats=[]
    episodes=[]
    transitions=[]
    shift=[]
    with zipfile.ZipFile(ROOT/'labels.zip') as z:
        for sid,group in m.groupby('study_id'):
            d=pd.read_csv(z.open(f'{sid}.csv'))
            frame=d.frame.to_numpy()
            deltas=np.diff(frame)
            step=int(pd.Series(deltas).mode().iloc[0])
            assert d.frame.is_unique and d.frame.is_monotonic_increasing
            assert set(frame)==set(idx.loc[idx.study_id==sid,'frame'])
            ix=pd.Index(frame).get_indexer(group.frame)
            assert (ix>=0).all()
            timeline[sid]=(d,step)
            stats.append(dict(study_id=sid,split=group.split.iloc[0],csv_rows=len(d),nominal_frame_step=step,
                              min_delta=int(deltas.min()),max_delta=int(deltas.max()),gaps=int(sum(deltas!=step)),
                              index_equals_frame=int(d['index'].eq(d.frame).sum()),
                              index_times_5_equals_frame=int(d['index'].mul(5).eq(d.frame).sum())))
            for name,column in classes.items():
                if column not in d:
                    if column:
                        assert group[column].isna().all()
                    continue
                v=d[column].to_numpy()
                np.testing.assert_array_equal(group[column],v[ix])
                contiguous=(deltas==step)
                changes=contiguous & (v[1:]!=v[:-1]) & np.isfinite(v[1:]) & np.isfinite(v[:-1])
                for direction in (-2,-1,0,1,2):
                    alternative=ix+direction
                    use=(alternative>=0)&(alternative<len(d))
                    left=v[ix[use]]
                    right=v[alternative[use]]
                    known=np.isfinite(left)&np.isfinite(right)
                    shift.append(dict(study_id=sid,class_id=name,offset_csv_rows=direction,
                                      compared=int(known.sum()),different=int(np.sum(left[known]!=right[known]))))
                pos=np.flatnonzero(v==1)
                if not len(pos):
                    continue
                runs=np.split(pos,np.flatnonzero((np.diff(pos)!=1)|(np.diff(frame[pos])!=step))+1)
                selected=set(ix[v[ix]==1])
                for eid,run in enumerate(runs,1):
                    hits=selected.intersection(run)
                    episodes.append(dict(study_id=sid,split=group.split.iloc[0],class_id=name,episode=eid,
                      first_frame=frame[run[0]],last_frame=frame[run[-1]],positive_csv_rows=len(run),
                      selected_positive_png=len(hits),selected_boundary_png=len(hits.intersection((run[0],run[-1])))))
                for change in np.flatnonzero(changes):
                    transitions.append((sid,name,int(frame[change]),int(frame[change+1]),int(v[change]),int(v[change+1]),
                         (sid,int(frame[change])) in local,(sid,int(frame[change+1])) in local))
    pd.DataFrame(stats).to_csv(OUT/'galar-timeline.csv',index=False)
    pd.DataFrame(shift).to_csv(OUT/'galar-offset-check.csv',index=False)
    pd.DataFrame(transitions,columns=['study_id','class_id','left_frame','right_frame','left_value','right_value',
                 'left_png_local','right_png_local']).to_csv(OUT/'galar-transitions.csv',index=False)
    episodes=pd.DataFrame(episodes)
    episodes.to_csv(OUT/'galar-episodes.csv',index=False)
    sample_index=[]
    neighbors=[]
    support=[]
    rng=np.random.default_rng(SEED)
    for name,column in classes.items():
        for role in ('train','validation'):
            raw=episodes[(episodes.class_id==name)&(episodes.split==role)]
            included=raw[raw.selected_positive_png>0]
            pool=m[m.split==role]
            if column:
                positive=pool[pool[column].eq(1)]
                negative=pool[pool[column].eq(0)]
                unknown=pool[pool[column].isna()]
            else:
                positive=negative=pool.iloc[:0]
                unknown=pool
            assert included.selected_positive_png.sum()==len(positive)
            support.append(dict(class_id=name,split=role,positive_png=len(positive),negative_png=len(negative),
              unknown_png=len(unknown),source_positive_studies=raw.study_id.nunique(),
              selected_positive_studies=included.study_id.nunique(),source_episodes=len(raw),
              selected_episodes=len(included),single_frame_source_episodes=int(raw.positive_csv_rows.eq(1).sum()),
              selected_boundary_png=int(included.selected_boundary_png.sum())))
            samples=[]
            for target,candidates in [('positive',positive),('explicit_zero',negative),('unknown',unknown)]:
                if candidates.empty or (target=='unknown' and not positive.empty):
                    continue
                # Positive selection is uniform by study first, then by frame.
                studies=sorted(candidates.study_id.unique())
                k=min(3 if target=='positive' else 1,len(studies))
                for sid in rng.choice(studies,size=k,replace=False):
                    subset=candidates[candidates.study_id==sid]
                    row=subset.iloc[rng.integers(len(subset))]
                    d,step=timeline[sid]
                    at=int(d.frame.searchsorted(row.frame))
                    context=[]
                    for i in range(max(0,at-2),min(len(d),at+3)):
                        rr=d.iloc[i]
                        frame=int(rr.frame)
                        value=rr.get(column,np.nan)
                        item=dict(class_id=name,split=role,center_study=int(sid),center_frame=int(row.frame),
                           csv_row_offset=i-at,frame=frame,frame_delta=frame-int(row.frame),
                           value='unknown' if pd.isna(value) else int(value),local_path=local.get((sid,frame),''),
                           source_csv=f'{sid}.csv',source_index=int(rr['index']),
                           source_positive_labels='|'.join(c for c in classes.values() if c and rr.get(c)==1))
                        context.append(item)
                        neighbors.append(item)
                    sample_index.append(dict(class_id=name,split=role,sample_type=target,study_id=sid,
                         frame=row.frame,path=row.path,archive_id=int(joined.loc[row.name,'archive_id']),
                         archive_member=row.member,source_csv=f'{sid}.csv',
                         image_review='expert_review_required' if target=='positive' else 'source_label_only'))
                    samples.append((row,context))
            if samples:
                contact_sheet(SHEETS/f'{name}-{role}.jpg',samples,local)
    pd.DataFrame(support).to_csv(OUT/'galar-episode-support.csv',index=False)
    pd.DataFrame(sample_index).to_csv(OUT/'galar-examples.csv',index=False)
    pd.DataFrame(neighbors).to_csv(OUT/'galar-example-neighbors.csv',index=False)
    print('OK',len(m),'PNG matched CRC and labels;',len(sample_index),'examples;',len(transitions),'transitions')


def detailed_sheets():
    examples=pd.read_csv(OUT/'galar-examples.csv')
    choices=[(12,29850),(7,30960),(18,1390),(51,25750),(12,1615),(52,4774)]
    sheet=Image.new('RGB',(1272,548*len(choices)),'#171b21')
    draw=ImageDraw.Draw(sheet)
    for i,(sid,frame) in enumerate(choices):
        row=examples[(examples.study_id==sid)&(examples.frame==frame)].iloc[0]
        y=i*548
        draw.text((8,y+6),f'{row.class_id} | study {sid}, frame {frame} | expert review required',fill='white')
        draw.text((8,y+22),'Native source (1:1)',fill='white')
        draw.text((527,y+22),'Input 224 (1:1)',fill='white')
        draw.text((756,y+22),'Same input enlarged by nearest neighbor',fill='white')
        with Image.open(row.path) as image:
            sheet.paste(image.convert('RGB'),(8,y+34))
        model=tensor(row.path,224)
        image=Image.fromarray(model.mul(255).round().byte().permute(1,2,0).numpy())
        sheet.paste(image,(527,y+34))
        sheet.paste(image.resize((512,512),Image.Resampling.NEAREST),(756,y+34))
    sheet.save(SHEETS/'native-vs-224.png')

    manifest=pd.concat([pd.read_csv(DATA/'manifest.csv'),pd.read_csv(ROOT/'prepared/manifest.csv')])
    local={(r.study_id,r.frame):r.path for r in manifest.itertuples() if Path(r.path).is_file()}
    transitions=pd.read_csv(OUT/'galar-transitions.csv')
    transitions=transitions[transitions.left_png_local & transitions.right_png_local].copy()
    pixel_hash=manifest.drop_duplicates(['study_id','frame']).set_index(['study_id','frame']).pixel_sha256
    transitions['identical_pixels']=[
        pixel_hash.at[r.study_id,r.left_frame]==pixel_hash.at[r.study_id,r.right_frame]
        for r in transitions.itertuples()
    ]
    transitions.to_csv(OUT/'galar-local-transitions.csv',index=False)
    roles=pd.read_csv(DATA/'studies.csv').set_index('study_id').split
    transitions['split']=transitions.study_id.map(roles)
    transitions=transitions[transitions.class_id.isin(
        ['angiectasia','erythema','erosion','lymphangiectasia','polyp','ulcer'])]
    examples=[]
    for _,group in transitions.groupby(['class_id','split']):
        examples.append(group.sample(n=1,random_state=SEED).iloc[0])
    sheet=Image.new('RGB',(940,265*len(examples)),'#171b21')
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(examples):
        y=i*265
        draw.text((8,y+6),f'{row.class_id} | {row.split} | study {row.study_id}',fill='white')
        for j,side in enumerate(('left','right')):
            frame=row[f'{side}_frame']
            value=row[f'{side}_value']
            x=8+j*462
            path=local[row.study_id,frame]
            with Image.open(path) as im:
                preview=im.convert('RGB')
                preview.thumbnail((224,224))
            sheet.paste(preview,(x,y+30))
            model=tensor(path,224)
            sheet.paste(Image.fromarray(model.mul(255).round().byte().permute(1,2,0).numpy()),(x+228,y+30))
            draw.text((x,y+17),f'{frame} | CSV={value} | Original preview / YOLO 224',fill='white')
    sheet.save(SHEETS/'paired-transitions.png')
    pd.DataFrame(examples).to_csv(OUT/'galar-transition-examples.csv',index=False)


def training_exposure():
    sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'ml/v2'))
    from joint import Development
    data=Development()
    batches=np.loadtxt('reports/v3/best-batches.csv',delimiter=',',dtype=int,ndmin=2)
    draws=batches[:,5:].ravel()
    assert len(draws)==8*len(batches)
    assert all(data.rows[i][4]=='train' for i in draws)
    from collections import Counter
    galar=Counter(str(data.rows[i][0]) for i in draws if data.rows[i][1]=='Galar v2')
    manifest=pd.read_csv(DATA/'manifest.csv')
    train=manifest[manifest.split=='train']
    assert galar.keys()<=set(train.path) and sum(galar.values())==batches[:,2].sum()
    mapping=pd.read_csv(DATA/'label_map.csv',keep_default_na=False)
    episodes=pd.read_csv(OUT/'galar-episodes.csv')
    rows=[]
    for label in mapping.itertuples():
        if not label.source_label:
            continue
        positive=train[train[label.source_label].eq(1)].copy()
        positive['draws']=positive.path.map(galar).fillna(0).astype(int)
        available=episodes[(episodes.split=='train')&(episodes.class_id==label.target_id)&
                           (episodes.selected_positive_png>0)]
        seen=positive[positive.draws>0]
        per_study={key:np.sort(group.frame.to_numpy()) for key,group in seen.groupby('study_id')}
        n=0
        for ep in available.itertuples():
            frames=per_study.get(ep.study_id,np.empty(0))
            n+=int(np.searchsorted(frames,ep.last_frame,side='right') >
                   np.searchsorted(frames,ep.first_frame,side='left'))
        rows.append(dict(class_id=label.target_id,train_pool_png=len(positive),train_pool_episodes=len(available),
                         train_pool_studies=positive.study_id.nunique(),positive_draws=int(seen.draws.sum()),
                         unique_positive_png=len(seen),seen_episodes=n,seen_studies=seen.study_id.nunique()))
    pd.DataFrame(rows).to_csv(OUT/'galar-v3-episode-exposure.csv',index=False)
    print(len(batches),'logged batches;',sum(galar.values()),'Galar draws;',len(galar),'unique Galar train PNG')


if __name__=='__main__':
    if '--detail-only' not in sys.argv:
        main()
    detailed_sheets()
    training_exposure()
