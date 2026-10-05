"""Build this study's data/ from the prepared LifeSnaps archive (public-data/prepared/lifesnaps): the participants
with at least MIN_DAYS calendar days that carry both an answered mood check-in and sensor data, their daily and
hourly sensor files, the mood check-ins, and a manifest. No model is called; nothing is derived from outcomes
except the participant filter (a count of answered days).

    <python> -X utf8 harness/build_data.py
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
SOURCE = STUDY.parents[1] / 'public-data' / 'prepared' / 'lifesnaps'
DATA = STUDY / 'data'
MIN_DAYS = 40


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((SOURCE / 'manifest.json').read_text(encoding='utf-8-sig'))
    keep = {p: info for p, info in manifest['participants'].items() if (info.get('same_calendar_date_overlap_only') or 0) >= MIN_DAYS}
    if DATA.exists():
        shutil.rmtree(DATA)
    (DATA / 'outcomes').mkdir(parents=True)
    rows = [json.loads(l) for l in (SOURCE / 'outcomes' / 'ema.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    with (DATA / 'outcomes' / 'ema.jsonl').open('w', encoding='utf-8') as out:
        for r in rows:
            if r.get('participant') in keep:
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
    for p in keep:
        (DATA / p).mkdir()
        for name in ('sensors-daily.jsonl', 'sensors-hourly.jsonl'):
            if (SOURCE / p / name).exists():
                shutil.copy2(SOURCE / p / name, DATA / p / name)
    out = {'dataset': 'LifeSnaps', 'source': str(SOURCE.relative_to(STUDY.parents[1])), 'source_manifest_sha256': sha(SOURCE / 'manifest.json'),
           'source_record': manifest.get('record_id'), 'license': manifest.get('license'), 'built': datetime.now(timezone.utc).isoformat(),
           'filter': f'participants with at least {MIN_DAYS} calendar days carrying both an answered mood check-in and a daily sensor row',
           'participants': keep, 'ema_rows_kept': sum(1 for r in rows if r.get('participant') in keep)}
    (DATA / 'manifest.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'{len(keep)} participants kept of {len(manifest["participants"])}; {out["ema_rows_kept"]} check-in rows')


if __name__ == '__main__':
    main()
