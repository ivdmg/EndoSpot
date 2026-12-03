"""Download one release block in checked HTTP ranges; verify the publisher's MD5."""
import concurrent.futures
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path('datasets/galar')


def fetch(file_id):
    item = next(f for f in json.loads((ROOT/'release.json').read_text())['files'] if f['id']==file_id)
    dest=ROOT/item['name']
    if dest.exists():
        with dest.open('rb') as f:
            assert hashlib.file_digest(f,'md5').hexdigest()==item['supplied_md5']
        return
    partial=dest.with_suffix('.partial')
    step=64*1024**2
    completed=partial.with_suffix('.ranges')
    done=set(completed.read_text().splitlines()) if completed.exists() and partial.exists() else set()
    allocated=partial.stat().st_blocks*512 if partial.exists() else 0
    remaining=max(0,item['size']-allocated)
    occupied=int(subprocess.check_output(['du','-sk','.']).split()[0])*1024
    projected=remaining+12*step
    if occupied+projected > 105_000_000_000 or shutil.disk_usage('.').free < projected:
        raise RuntimeError(f'Project budget: {occupied} occupied + {projected} projected bytes')
    with partial.open('ab') as f:
        f.truncate(item['size'])
    def transfer(start):
        stop=min(start+step,item['size'])-1
        with tempfile.NamedTemporaryFile(dir=ROOT) as tmp:
            for attempt in range(8):
                url=item['download_url']+f'?bytes={start}-{stop}&request={time.time_ns()}'
                req=subprocess.run(['curl','-fsSL','--connect-timeout','20','--max-time','360','-r',
                    f'{start}-{stop}','-w','%{http_code}',url,'-o',tmp.name],stdout=subprocess.PIPE)
                if req.returncode==0 and req.stdout==b'206' and os.stat(tmp.name).st_size==stop-start+1:
                    break
                time.sleep(min(2**attempt,20))
            else:
                raise RuntimeError(f'Failed range {start}-{stop}')
            with partial.open('r+b') as out:
                out.seek(start)
                while data:=tmp.read(4*1024**2):
                    out.write(data)
        return start
    with concurrent.futures.ThreadPoolExecutor(12) as pool, completed.open('a') as log:
        futures=[pool.submit(transfer,s) for s in range(0,item['size'],step) if str(s) not in done]
        errors=[]
        for future in concurrent.futures.as_completed(futures):
            if future.exception():
                errors.append(str(future.exception()))
            else:
                print(future.result(),file=log,flush=True)
        if errors:
            raise RuntimeError(errors)
    with partial.open('rb') as f:
        actual=hashlib.file_digest(f,'md5').hexdigest()
    if actual!=item['supplied_md5']:
        completed.unlink()
        raise ValueError(f'{dest}: MD5 {actual}')
    partial.rename(dest)
    completed.unlink()
    print(dest,actual)


if __name__=='__main__':
    fetch(int(sys.argv[1]))
