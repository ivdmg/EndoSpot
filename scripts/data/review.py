"""Second visual fingerprint ignores the capsule's shared black border."""
import csv
import json
import random
import tarfile
import zipfile
import cv2
import numpy as np
from index_frames import OUT, RAW, phash, write


def main():
    pairs=list(csv.DictReader((OUT/'near_pairs.csv').open()))
    rows=list(csv.DictReader((OUT/'frame_index.csv').open()))
    examples=random.Random(20261126).sample([r for r in rows if r['box_status']=='valid'],12)
    needed={p[k] for p in pairs for k in ('left','right')} | {r['member'] for r in examples}
    images={}
    with zipfile.ZipFile(RAW) as z:
        for arc in sorted(z.namelist()):
            with z.open(arc) as stream, tarfile.open(fileobj=stream,mode='r|gz') as t:
                for item in t:
                    if item.name in needed:
                        images[item.name]=cv2.imdecode(np.frombuffer(t.extractfile(item).read(),np.uint8),1)
    with zipfile.ZipFile(OUT/'sources/CapsuleVision.zip') as z:
        for member in needed-images.keys():
            images[member]=cv2.imdecode(np.frombuffer(z.read(member),np.uint8),1)
    tiles=[]
    for r in examples:
        im=images[r['member']].copy()
        for x,y,xx,yy in json.loads(r['boxes_xyxy']):
            cv2.rectangle(im,(x,y),(xx,yy),(0,255,0),2)
        tile=cv2.resize(im,(200,200))
        cv2.putText(tile,r['class_id'],(3,193),0,.4,(255,255,255),1)
        tiles.append(tile)
    cv2.imwrite(str(OUT/'boxes.jpg'),np.vstack([np.hstack(tiles[i:i+4]) for i in range(0,12,4)]))
    sig={}
    for member,img in images.items():
        h,w=img.shape[:2]
        sig[member]=int(phash(img[h//5:-h//5,w//5:-w//5]),16)
    candidates=[]
    for i,p in enumerate(pairs):
        a,b=p['left'],p['right']
        p['center_distance']=(sig[a]^sig[b]).bit_count()
        p['candidate']=int(p['center_distance']<=12 or int(p['distance'])==0)
        if p['candidate']:
            tiles=[cv2.resize(images[n],(82,82)) for n in (a,b)]
            tile=np.hstack(tiles)
            cv2.putText(tile,str(i),(2,15),0,.45,(255,255,255),1)
            candidates.append(tile)
    write('near_screen.csv',pairs)
    if candidates:
        while len(candidates)%5:
            candidates.append(np.zeros_like(candidates[0]))
        cv2.imwrite(str(OUT/'pairs.jpg'),np.vstack([np.hstack(candidates[i:i+5]) for i in range(0,len(candidates),5)]))


if __name__=='__main__':
    main()
