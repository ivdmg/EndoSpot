"""Extract original PNGs from selected solid 7z streams with bounded staging."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
import time
import zlib

os.environ.setdefault('GALAR_OUTPUT','datasets/galar/main')
import pandas as pd
from prepare import ROOT, OUT
import images

LIMIT = 105_000_000_000
CHUNK = 64 * 1024**2
WORKERS = 12
TOOL = os.environ.get('GALARP7ZIP','7zz')


def budget(additional):
    used = int(subprocess.check_output(['du','-sk','.']).split()[0])*1024
    if used+additional > LIMIT or shutil.disk_usage('.').free < additional:
        raise RuntimeError(f'Disk budget: {used} occupied + {additional} projected bytes')


def blocks(archive, selected):
    members = {}
    sizes = {}
    with subprocess.Popen([TOOL,'l','-slt','-ba',str(archive)],stdout=subprocess.PIPE,text=True) as proc:
        record = {}
        for line in proc.stdout:
            if ' = ' in line:
                key,value = line.rstrip('\n').split(' = ',1)
                record[key] = value
            elif record:
                if record.get('Block'):
                    index = int(record['Block'])
                    if record['Packed Size']:
                        sizes[index] = int(record['Packed Size'])
                    if record['Path'] in selected:
                        members.setdefault(index,[]).append(record['Path'])
                record.clear()
        assert proc.wait()==0
    assert {m for files in members.values() for m in files}==selected
    offset=32
    for index,size in sorted(sizes.items()):
        if index in members:
            yield offset,size,members[index]
        offset+=size


def download(item, stage, offset, length, temporary):
    existing=ROOT/item['name']
    partial=existing.with_suffix('.partial')
    log=existing.with_suffix('.ranges')
    done={int(i) for i in log.read_text().split()} if log.exists() and partial.is_file() else set()
    if existing.is_file():
        done=set(range(0,item['size'],CHUNK))
    journal=Path(temporary)/'confirmed.txt'
    confirmed={int(line) for line in journal.read_text().splitlines() if line.isdecimal()} if journal.exists() else set()
    journal_lock=Lock()
    def transfer(begin):
        stop=min(begin+CHUNK,offset+length)
        first=max(offset,begin)
        if begin in done:
            with (existing if existing.exists() else partial).open('rb') as source:
                source.seek(first)
                data=source.read(stop-first)
        else:
            with tempfile.NamedTemporaryFile(dir=temporary) as file:
                for attempt in range(8):
                    url=item['download_url']+f'?range={first}-{stop-1}&retry={time.time_ns()}'
                    result=subprocess.run(['curl','-fsSL','--connect-timeout','20','--max-time','420',
                        '-r',f'{first}-{stop-1}','-w','%{http_code}',url,'-o',file.name],stdout=subprocess.PIPE)
                    if result.returncode==0 and result.stdout==b'206' and Path(file.name).stat().st_size==stop-first:
                        data=Path(file.name).read_bytes()
                        break
                    time.sleep(min(2**attempt,20))
                else:
                    raise RuntimeError(f'Range failed: {first}-{stop-1}')
        assert len(data)==stop-first
        with stage.open('r+b', buffering=0) as out:
            out.seek(first)
            assert out.write(data)==len(data)
            os.fsync(out.fileno())
        with journal_lock, journal.open('a') as progress:
            print(begin,file=progress,flush=True)
            os.fsync(progress.fileno())
    with ThreadPoolExecutor(WORKERS) as pool:
        list(pool.map(transfer,(i for i in range(offset//CHUNK*CHUNK,offset+length,CHUNK) if i not in confirmed)))


def check_files(rows):
    for row in rows.itertuples():
        data=(OUT/'images'/row.member).read_bytes()
        assert len(data)==row.size and f'{zlib.crc32(data):08x}'==row.crc32,row.member


def main():
    with (ROOT/'range-extract.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()


def run():
    for name in ('studies.csv','external_03.csv'):
        assert (OUT/name).read_bytes()==(ROOT/'prepared'/name).read_bytes()
    for line in (ROOT/'prepared/source_indexes.sha256').read_text().splitlines():
        expected,name=line.split('  ',1)
        with (ROOT/name).open('rb') as stream:
            assert hashlib.file_digest(stream,'sha256').hexdigest()==expected,name
    selection=pd.read_csv(OUT/'selection.csv')
    indexed=images.check_inventory(selection)
    archives=pd.read_csv(OUT/'release_availability.csv').set_index('study_id')
    indexed['archive_id']=indexed.study_id.map(archives.archive_id)
    release=json.loads((ROOT/'release.json').read_text())
    for archive_id,rows in indexed.groupby('archive_id',sort=False):
        item=next(f for f in release['files'] if f['id']==archive_id)
        missing=set()
        for row in rows.itertuples():
            path=OUT/'images'/row.member
            if not path.is_file() or path.stat().st_size!=row.size:
                missing.add(row.member)
                continue
            if f'{zlib.crc32(path.read_bytes()):08x}'!=row.crc32:
                missing.add(row.member)
        if missing:
            header=ROOT/'headers'/f'{archive_id}.start'
            tail=(ROOT/'headers'/f'{archive_id}.encoded').read_bytes()
            with tempfile.TemporaryDirectory(dir=ROOT) as scratch:
                stage=Path(scratch)/'ranges.7z'
                with stage.open('wb') as f:
                    f.write(header.read_bytes())
                    f.seek(item['size']-len(tail))
                    f.write(tail)
                layout=list(blocks(stage,missing))
            for offset,length,members in layout:
                target=rows[rows.member.isin(members)]
                scratch=ROOT/f'range-{archive_id}-{offset}-{length}'
                scratch.mkdir(exist_ok=True)
                stage=scratch/'ranges.7z'
                journal=scratch/'confirmed.txt'
                if journal.exists() and not stage.exists():
                    raise RuntimeError(f'Missing staging file for {journal}')
                chunks=range(offset//CHUNK*CHUNK,offset+length,CHUNK)
                confirmed={int(line) for line in journal.read_text().splitlines() if line.isdecimal()} if journal.exists() else set()
                remaining=sum(min(i+CHUNK,offset+length)-max(i,offset) for i in chunks if i not in confirmed)
                budget(remaining+int(target['size'].sum())+WORKERS*CHUNK+2_000_000_000)
                print(f'{archive_id}: offset {offset}, {remaining}/{length} bytes to stage, {len(members)} PNG',flush=True)
                if not stage.exists():
                    with stage.open('wb') as f:
                        f.write(header.read_bytes())
                        f.seek(item['size']-len(tail))
                        f.write(tail)
                download(item,stage,offset,length,scratch)
                listing=scratch/'members.txt'
                listing.write_text('\n'.join(members)+'\n')
                subprocess.run([TOOL,'x','-y','-bso0','-bsp0',f'-o{OUT}/images',str(stage),'@'+str(listing)],check=True)
                check_files(target)
                shutil.rmtree(scratch)
        check_files(rows)
        receipt=OUT/f'archive-{archive_id}.verified'
        if not receipt.exists():
            receipt.write_text('selected_png_size_crc32\n')
        print(f'{archive_id}: {len(rows)} verified PNG',flush=True)
        if archive_id==44725302:
            archive=ROOT/item['name']
            for file in (archive.with_suffix('.partial'),archive.with_suffix('.ranges')):
                file.unlink(missing_ok=True)
    images.main()
    (OUT/'source_indexes.sha256').write_bytes((ROOT/'prepared/source_indexes.sha256').read_bytes())
    with (OUT/'SHA256SUMS').open('w') as checks:
        for file in sorted(OUT.iterdir()):
            if file.is_file() and not file.name.startswith('.') and file.name not in {'SHA256SUMS','verification.txt'}:
                with file.open('rb') as stream:
                    print(hashlib.file_digest(stream,'sha256').hexdigest(),file.name,sep='  ',file=checks)
    result=subprocess.check_output([sys.executable,'scripts/data/galar/verify.py'],text=True)
    (OUT/'verification.txt').write_text(result)
    print(result, end='')
    used=int(subprocess.check_output(['du','-sk','.']).split()[0])*1024
    assert used<=LIMIT
    card=Path('tasks/06-model-quality.md')
    status=(f'**Расширение 01 · 🟢 Проверено.** {result.strip()} '
            f'Размер проекта {used/1e9:.2f} ГБ. '
            '[Манифест](../datasets/galar/main/manifest.csv) · '
            '[Поклассовая поддержка](../datasets/galar/main/positive_studies.csv) · '
            '[SHA-256](../datasets/galar/main/SHA256SUMS) · '
            '[Результат проверки](../datasets/galar/main/verification.txt). '
            'Команда проверки — `GALAR_OUTPUT=datasets/galar/main .venv/bin/python scripts/data/galar/verify.py`.')
    lines=card.read_text().splitlines()
    card.write_text('\n'.join(status if line.startswith('**Расширение 01 ·') else line for line in lines)+'\n')


if __name__=='__main__':
    main()
