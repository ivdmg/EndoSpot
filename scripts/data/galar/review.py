"""Compare the tissue region for cross-group full-frame pHash candidates."""
import tarfile
import zipfile

import cv2
import numpy as np
import pandas as pd

from images import perceptual
from prepare import OUT


def main():
    pairs=pd.read_csv(OUT/'near_candidates.csv')
    refs=set(pairs.loc[pairs.right_source=='v1','right'])
    pixels={}
    for group in pd.read_csv('datasets/derived/manifest.csv').query('member in @refs').groupby(['path','archive_member'],dropna=False):
        (path,member),rows=group
        wanted=set(rows.member)
        with zipfile.ZipFile(path) as archive:
            if pd.isna(member):
                for name in wanted:
                    pixels[name]=archive.read(name)
            else:
                with archive.open(member) as stream, tarfile.open(fileobj=stream,mode='r|gz') as tar:
                    for entry in tar:
                        if entry.name in wanted:
                            pixels[entry.name]=tar.extractfile(entry).read()
    tiles=[]
    results=[]
    for index,p in enumerate(pairs.itertuples()):
        left=cv2.imread(str(OUT/'images'/p.left))
        right=(cv2.imdecode(np.frombuffer(pixels[p.right],np.uint8),1) if p.right_source=='v1'
               else cv2.imread(str(OUT/'images'/p.right)))
        roi=[]
        for image in [left,right]:
            h,w=image.shape[:2]
            roi.append(cv2.resize(image[h//5:-h//5,w//5:-w//5],(80,80),interpolation=cv2.INTER_AREA))
        distance=(int(perceptual(roi[0]),16)^int(perceptual(roi[1]),16)).bit_count()
        delta=np.abs(roi[0].astype(float)-roi[1]).mean()
        candidate=distance<=12 or delta<=5
        results.append((p.left,p.right_source,p.right,p.distance,distance,round(delta,3),candidate))
        if candidate:
            pair=np.hstack([cv2.resize(im,(96,96)) for im in [left,right]])
            cv2.putText(pair,str(index),(2,14),0,.45,(255,255,255),1)
            tiles.append(pair)
    pd.DataFrame(results,columns=['left','right_source','right','full_hamming','center_hamming','center_mae','review']).to_csv(OUT/'duplicate_review.csv',index=False)
    for start in range(0,len(tiles),50):
        sheet=tiles[start:start+50]
        while len(sheet)%5:
            sheet.append(np.zeros_like(sheet[0]))
        cv2.imwrite(str(OUT/f'candidates_{start//50:02d}.jpg'),np.vstack([np.hstack(sheet[i:i+5]) for i in range(0,len(sheet),5)]))
    print('full-frame candidates',len(results),'for visual review',len(tiles))


if __name__=='__main__':
    main()
