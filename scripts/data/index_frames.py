"""Decode original frames and join only metadata matching both filename and label."""
import csv
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

OUT = Path('datasets/derived')
SRC = OUT / 'sources'
RAW = Path('datasets/raw/kvasir.zip')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write(name, rows):
    rows = list(rows)
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def phash(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small.astype('float32'))[:8, :8]
    return np.packbits(low > np.median(low)).tobytes().hex()


def main():
    meta = defaultdict(list)
    for m in csv.DictReader((SRC / 'metadata.csv').open(), delimiter=';'):
        meta[m['filename'], m['finding_class'].lower().replace(' - ', ' ').replace(' ', '_')].append(m)
    rows = []
    with zipfile.ZipFile(RAW) as outer:
        for archive in sorted(outer.namelist()):
            cls = Path(archive).name.split('.')[0]
            with outer.open(archive) as stream, tarfile.open(fileobj=stream, mode='r|gz') as tar:
                for item in tar:
                    if not item.isfile():
                        continue
                    data = tar.extractfile(item).read()
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    h, w = img.shape[:2]
                    filename = Path(item.name).name
                    vid, frame = Path(filename).stem.rsplit('_', 1)
                    boxes = []
                    status = 'missing'
                    for m in meta[filename, cls]:
                        assert vid == m['video_id'] and int(frame) == int(m['frame_number'])
                        if any(m[k] for k in ('x1','x2','x3','x4','y1','y2','y3','y4')):
                            pts = [(int(m[f'x{i}']),int(m[f'y{i}'])) for i in range(1,5)]
                            xs, ys = zip(*pts)
                            box = [min(xs),min(ys),max(xs),max(ys)]
                            if (0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h
                                and len(set(pts)) == 4 and len(set(xs)) == len(set(ys)) == 2):
                                boxes.append(box)
                            else:
                                status = 'invalid'
                    rows.append(dict(source='Kvasir-Capsule',path=str(RAW),archive_member=archive,
                        member=item.name,filename=filename,video_id=vid,patient_id='',frame_number=int(frame),
                        source_class=Path(item.name).parent.name,class_id=cls,width=w,height=h,
                        sha256=digest(data),phash=phash(img),has_box=int(bool(boxes)),box_source='metadata.csv' if boxes else '',
                        boxes_xyxy=json.dumps(boxes,separators=(',',':')),box_status='valid' if boxes and status!='invalid' else status,
                        detector_loss=int(bool(boxes) and status!='invalid')))
    write('frame_index.csv', rows)


if __name__ == '__main__':
    main()
