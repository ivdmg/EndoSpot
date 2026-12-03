"""Audit the published archives, retaining only the AIIMS subset in the main catalog."""
from index_frames import OUT, SRC, write, phash, digest
from pathlib import Path
import csv
import zipfile
import cv2
import numpy as np


def main():
    base = list(csv.DictReader((OUT/'frame_index.csv').open()))
    known = {r['filename'] for r in base}
    hashes = {r['sha256'] for r in base}
    ph = np.array([int(r['phash'],16) for r in base], dtype=np.uint64)
    external, audit = [], []
    for name in ('CapsuleVision','WCEBleedGen'):
        path = SRC / (name+'.zip')
        with zipfile.ZipFile(path) as z:
            for member in sorted(z.namelist()):
                p = Path(member)
                if name == 'WCEBleedGen':
                    if p.parent.name.lower() != 'images' or not p.suffix:
                        continue
                    origin, label = name, p.parts[1]
                else:
                    if p.suffix.lower() != '.jpg':
                        continue
                    label, origin = p.parts[2:4]
                data = z.read(member)
                sha = digest(data)
                img = cv2.imdecode(np.frombuffer(data,np.uint8), cv2.IMREAD_COLOR)
                h,w = img.shape[:2]
                sig = phash(img)
                keep = origin == 'AIIMS'
                # Known Kvasir derivatives are resolved directly by source and filename.
                nearest = '' if origin=='KVASIR' and p.name in known else int(np.bitwise_count(ph ^ np.uint64(int(sig,16))).min())
                audit.append(dict(archive=name,member=member,origin=origin,label=label,sha256=sha,
                    phash=sig,kvasir_filename=int(p.name in known),kvasir_exact=int(sha in hashes),
                    kvasir_min_hamming=nearest,included=int(keep)))
                if keep:
                    video,frame=p.stem.split('_')
                    external.append(dict(source='CapsuleVision-AIIMS',path=str(path),archive_member='',member=member,
                        filename=p.name,video_id='AIIMS-'+video,patient_id='',frame_number=int(frame),
                        source_class=label,class_id=label.lower(),width=w,height=h,sha256=sha,phash=sig,
                        has_box=0,box_source='',boxes_xyxy='[]',box_status='missing',detector_loss=0))
    write('external_index.csv',audit)
    write('aiims_frames.csv',external)


if __name__=='__main__':
    main()
