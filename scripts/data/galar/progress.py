"""Record local extraction and verification progress without a model polling the job."""
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
import time
import zlib

ROOT = Path('datasets/galar')
OUT = ROOT/'main'
STATUS = ROOT/'progress.json'


def alive(pid):
    try:
        os.kill(pid,0)
        return True
    except ProcessLookupError:
        return False


def main(pid, supervisor_log):
    with (OUT/'selection.csv').open() as stream:
        selection = {row['member']:row['split'] for row in csv.DictReader(stream)}
    with (OUT/'archive_inventory.csv').open() as stream:
        members = {row['member']:(int(row['size']),row['crc32'])
                   for row in csv.DictReader(stream) if row['member'] in selection}
    assert members.keys()==selection.keys()
    with (ROOT/'release.json').open() as stream:
        archives = {str(row['id']):row['name'] for row in json.load(stream)['files']}
    checked = {}
    while True:
        log = supervisor_log.read_text(errors='replace')
        live_logs = re.findall(r'^Worker \d+, live log (.+)$',log,re.M)
        if live_logs:
            try:
                log += '\n'+Path(live_logs[-1]).read_text(errors='replace')
            except FileNotFoundError:
                pass
        offsets = re.findall(r'^(\d+): offset (\d+), .*?(\d+) PNG$',log,re.M)
        finished = re.findall(r'^(\d+): \d+ verified PNG$',log,re.M)
        errors = [line.strip() for line in log.splitlines()
                  if line.startswith(('curl:','RuntimeError:', 'AssertionError', 'ValueError:', 'OSError:'))]
        extracted = verified = 0
        for name,(expected_size,crc) in members.items():
            path = OUT/'images'/name
            try:
                info = path.stat()
            except FileNotFoundError:
                continue
            if info.st_size!=expected_size:
                continue
            extracted += 1
            stamp = (info.st_mtime_ns,info.st_size)
            if name not in checked or checked[name][0]!=stamp:
                try:
                    data = path.read_bytes()
                except FileNotFoundError:
                    continue
                checked[name]=(stamp,len(data)==expected_size and f'{zlib.crc32(data):08x}'==crc)
            verified += checked[name][1]
        running = alive(pid)
        acceptance = OUT/'verification.txt'
        result = acceptance.read_text().strip() if acceptance.exists() else None
        block,offset,png = offsets[-1] if offsets else (None,None,None)
        phase = 'verified' if result and result.startswith('OK:') and verified==len(selection) else 'running' if running else 'stopped'
        snapshot = dict(updated_at=datetime.now().astimezone().isoformat(timespec='seconds'),
            state=phase, supervisor_pid=pid, archive=archives.get(block), stream_offset=int(offset) if offset else None,
            stream_png=int(png) if png else None, planned_png=len(selection), extracted_png=extracted,
            size_crc_verified_png=verified, fully_verified_archives=[archives[k] for k in dict.fromkeys(finished)],
            last_error=errors[-1] if errors else None, acceptance=result)
        temporary = STATUS.with_suffix('.tmp')
        temporary.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2)+'\n')
        temporary.replace(STATUS)
        if not running:
            break
        time.sleep(30)


if __name__=='__main__':
    main(int(sys.argv[1]),Path(sys.argv[2]))
