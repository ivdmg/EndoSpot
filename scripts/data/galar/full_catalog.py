"""Check all original archive indices against the 80 label files and find cross-study byte signatures."""
import csv
import json
import os
import re
import struct
import subprocess
import tempfile
import zipfile
import zlib

import numpy as np
import pandas as pd
from fetch import ROOT

from prepare import OUT


def fetch_part(item,start,end,path):
    if path.exists() and path.stat().st_size==end-start+1:
        return path.read_bytes()
    url=item['download_url']+f'?galar_index={start}-{end}'
    status=subprocess.check_output(['curl','--retry','3','-fsSL','--max-time','120','-r',f'{start}-{end}',
        '-w','%{http_code}',url,'-o',str(path)])
    data=path.read_bytes()
    assert status==b'206' and len(data)==end-start+1
    return data


def pack_position(encoded):
    assert encoded[:2]==b'\x17\x06'
    tag=encoded[2]
    n=0
    while n<8 and tag & (0x80>>n):
        n+=1
    return int.from_bytes(encoded[3:3+n],'little') | ((tag & ((1<<(7-n))-1))<<(8*n) if n<8 else 0)


def entries(item, writer):
    head_dir=ROOT/'headers'
    head_dir.mkdir(exist_ok=True)
    prefix=head_dir/str(item['id'])
    first=fetch_part(item,0,31,prefix.with_suffix('.start'))
    offset,length,crc=struct.unpack('<QQI',first[12:])
    assert zlib.crc32(first[12:])==int.from_bytes(first[8:12],'little')
    end=item['size']-1
    desc=fetch_part(item,offset+32,offset+31+length,prefix.with_suffix('.descriptor'))
    assert zlib.crc32(desc)==crc
    start=32+pack_position(desc)
    tail=fetch_part(item,start,end,prefix.with_suffix('.encoded'))
    with tempfile.NamedTemporaryFile(dir=head_dir,suffix='.7z') as f:
        f.write(first)
        f.seek(start)
        f.write(tail)
        f.flush()
        cmd=[os.environ.get('GALARP7ZIP','7zz'),'l','-slt','-ba',f.name]
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,text=True) as proc:
            member=None
            for line in proc.stdout:
                if line.startswith('Path = '):
                    path=line[7:].strip()
                    member=re.search(r'(?:^|/)(\d+)/frame_(\d+)\.png$',path,re.I)
                elif member and line.startswith('Size = '):
                    size=int(line[7:])
                elif member and line.startswith('CRC = '):
                    sid=int(member[1])
                    frame=int(member[2])
                    crc=int(line[6:],16)
                    if sid<=10 or sid>=61 or OUT.name=='main':
                        writer.writerow([item['id'],sid,frame,path,size,f'{crc:08x}'])
                    yield sid,frame,size,crc
                    member=None
            if proc.wait()!=0:
                raise RuntimeError(cmd)


def main():
    inventory=[]
    archives={}
    with (OUT/'archive_inventory.csv.tmp').open('w') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['archive_id','study_id','frame','member','size','crc32'])
        for item in json.loads((ROOT/'release.json').read_text())['files']:
            if item['name'].startswith('Galar_Frames_'):
                block=np.fromiter(entries(item, writer),dtype=[('study_id','u2'),('frame','u4'),('size','u4'),('crc','u4')])
                assert len(block)
                for sid in np.unique(block['study_id']):
                    assert int(sid) not in archives
                    archives[int(sid)]=item
                inventory.append(pd.DataFrame(block))
    (OUT/'archive_inventory.csv.tmp').replace(OUT/'archive_inventory.csv')
    d=pd.concat(inventory,ignore_index=True)
    assert not d.duplicated(['study_id','frame']).any()
    conflicts=d[d.duplicated(['size','crc'],keep=False)]
    conflicts=conflicts.groupby(['size','crc']).filter(lambda group:group.study_id.nunique()>1)
    conflicts.to_csv(OUT/'cross_study_crc_candidates.csv',index=False)
    rows=[]
    with zipfile.ZipFile(ROOT/'labels.zip') as z:
        for sid in range(1,81):
            labels=pd.read_csv(z.open(f'{sid}.csv'),usecols=['frame']).frame.to_numpy()
            available=d.loc[d.study_id==sid,'frame'].to_numpy()
            rows.append(dict(study_id=sid,archive_id=archives[sid]["id"],archive=archives[sid]["name"],
                archive_md5=archives[sid]["supplied_md5"],labels=len(labels),indexed_png=len(available),
                missing_png=len(np.setdiff1d(labels,available)),extra_png=len(np.setdiff1d(available,labels))))
    pd.DataFrame(rows).to_csv(OUT/'release_availability.csv',index=False)
    print('indexed',len(d),'cross-record signature candidates',len(conflicts))


if __name__=='__main__':
    main()
