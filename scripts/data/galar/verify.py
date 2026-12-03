"""Check the frozen outputs, the supplied PNG bytes, and study-level denominators."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import sys
from pathlib import Path
import zipfile
import zlib

import cv2
import numpy as np

import pandas as pd

from prepare import OUT, ROOT, LABELS, verify_input


def main():
    for base,checks in [(ROOT,OUT/'source_indexes.sha256'),(OUT,OUT/'SHA256SUMS')]:
        for line in checks.read_text().splitlines():
            digest,name=line.split('  ',1)
            with (base/name).open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
    verify_input('labels.zip','20251215_Labels_Updated.zip')
    if '--source-md5' in sys.argv:
        for local,release in [('metadata.7z','Galar_labels_and_metadata.7z'),('splits.zip','Galar_splits.zip'),
                              ('Galar_Frames_1_to_10.7z','Galar_Frames_1_to_10.7z')]:
            verify_input(local,release)
    groups=pd.read_csv(OUT/'studies.csv').set_index('study_id')
    reserve=pd.read_csv(OUT/'external_03.csv')
    assert set(reserve.study_id)==set(range(61,81)) and reserve.label_rows.sum()==234555
    assert groups.index.is_unique and len(groups)==80
    m=pd.read_csv(OUT/'manifest.csv')
    assert not m.duplicated(['study_id','frame']).any()
    assert m.study_id.map(groups.split).equals(m.split)
    assert not set(m.study_id)&set(reserve.study_id)
    if OUT.name=='main':
        assert set(m.study_id)==set(range(1,61))
        availability=pd.read_csv(OUT/'release_availability.csv')
        archive_ids=set(availability.loc[availability.study_id<=60,'archive_id'])
        release=json.loads((ROOT/'release.json').read_text())
        for item in release['files']:
            if item['id'] in archive_ids:
                receipt=OUT/f"archive-{item['id']}.verified"
                assert receipt.read_text().strip() in {item['supplied_md5'],'selected_png_size_crc32'},receipt
        planned=pd.read_csv(OUT/'selection.csv',usecols=['study_id','frame','split'])
        pd.testing.assert_frame_equal(m[list(planned.columns)],planned)
        pilot=ROOT/'prepared'
        for name in ('studies.csv','external_03.csv'):
            assert (OUT/name).read_bytes()==(pilot/name).read_bytes()
        assert m.groupby('pixel_sha256').study_id.nunique().max()==1
    support=pd.read_csv(OUT/'positive_studies.csv')
    for row in support.itertuples():
        pos=m[m[row.label].eq(1)] if row.label in m else m.iloc[:0]
        assert pos.study_id.nunique()==row.added_development
        assert len(pos)==row.positive_images
        for role in ('train','validation'):
            assigned=pos[pos.split==role]
            assert len(assigned)==getattr(row,role+'_positive_frames')
            assert assigned.study_id.nunique()==getattr(row,'added_'+role)
    with zipfile.ZipFile(ROOT/'labels.zip') as z:
        for sid,selection in m.groupby('study_id'):
            labels=pd.read_csv(z.open(f'{sid}.csv')).set_index('frame')
            sample=selection.set_index('frame')
            for label in LABELS:
                if label in labels:
                    pd.testing.assert_series_equal(sample[label],labels.loc[sample.index,label],check_dtype=False)
                else:
                    assert sample[label].isna().all()
            if groups.at[sid,'split']=='validation' and OUT.name!='main':
                assert set(sample.index)==set(labels.index)
            if groups.at[sid,'split']=='validation' and OUT.name=='main':
                assert abs(sample.evaluation_weight.sum()-len(labels)) < 1e-6
    def verify_png(row):
        data=Path(row.path).read_bytes()
        assert hashlib.sha256(data).hexdigest()==row.sha256,row.path
        if OUT.name=='main':
            assert len(data)==row.size and f'{zlib.crc32(data):08x}'==row.crc32,row.path
            image=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
            assert image is not None and image.shape[:2]==(row.height,row.width),row.path
            assert hashlib.sha256(image.tobytes()).hexdigest()==row.pixel_sha256,row.path

    with ThreadPoolExecutor(max_workers=4) as workers:
        for _ in workers.map(verify_png,m.itertuples()):
            pass
    if OUT.name=='main':
        for role in ('train','validation'):
            split_manifest=OUT/f'{role}_manifest.csv'
            if split_manifest.exists():
                pd.testing.assert_frame_equal(
                    pd.read_csv(split_manifest),m[m.split==role].reset_index(drop=True))
        print(f'Files: {len(m)} decoded PNG; SHA-256, size, CRC32, dimensions and pixel SHA-256 matched.')
    print(f'OK: {len(m)} PNG, {m.study_id.nunique()} development studies, '
          f'{len(reserve)} reserved, zero shared study IDs.')


if __name__=='__main__':
    main()
