"""Build public wearable data packs, without model calls or SENTIP dependencies.

Archives remain immutable; no pickle execution, MongoDB server, or ZIP extraction.
Prepared measurements and outcomes are physically separate. This is staging, not
a change to the existing SENTIP learner or its observation allow-list.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, date
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import zipfile

VERSION = 'public-wearables-v1'
ROOT = Path(__file__).resolve().parents[1] / 'public-data'
LIFE_PREFIX = 'rais_anonymized/'
STAI_REVERSE = {1, 2, 5, 8, 10, 11, 15, 16, 19, 20}
PANAS_POSITIVE = {1, 3, 5, 9, 10, 12, 14, 16, 17, 19}
LIFE_SENSORS = ('nightly_temperature nremhr rmssd spo2 full_sleep_breathing_rate '
    'daily_temperature_variation calories distance bpm lightly_active_minutes '
    'moderately_active_minutes very_active_minutes sedentary_minutes scl_avg '
    'resting_hr sleep_duration minutesToFallAsleep minutesAsleep minutesAwake '
    'minutesAfterWakeup sleep_efficiency sleep_deep_ratio sleep_wake_ratio '
    'sleep_light_ratio sleep_rem_ratio steps minutes_in_default_zone_1 '
    'minutes_below_default_zone_1 minutes_in_default_zone_2 minutes_in_default_zone_3 '
    'temperature').split()

def number(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    temporary.replace(path)

def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    temporary.replace(path)

def csv_rows(archive, name):
    with archive.open(name) as f:
        return list(csv.DictReader(io.TextIOWrapper(f, encoding='utf-8-sig', newline='')))

def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [safe_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)

def archive_manifest(path, expected_md5=None):
    with path.open('rb') as f:
        sha = hashlib.file_digest(f, 'sha256').hexdigest()
    if expected_md5:
        with path.open('rb') as f:
            actual = hashlib.file_digest(f, 'md5').hexdigest()
        if actual != expected_md5:
            raise ValueError(f'{path.name}: official MD5 mismatch')
    with zipfile.ZipFile(path) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'CRC failure in {bad}')
        return {'filename': path.name, 'bytes': path.stat().st_size, 'sha256': sha,
                'official_md5_verified': expected_md5, 'zip_crc_ok': True,
                'members': [{'name': i.filename, 'bytes': i.file_size, 'crc32': f'{i.CRC:08x}'}
                            for i in z.infolist() if not i.is_dir()]}

def join_unique(values):
    """Never silently average conflicts or turn absent measurements into zero."""
    known = {v for v in values if v is not None}
    return (next(iter(known)) if len(known) == 1 else None), len(known) > 1

def stai_scores(data):
    raw = [number(data.get(f'STAI[SQ{i:03d}]')) for i in range(1, 21)]
    if any(v is None or v not in (1, 2, 3, 4, 5) for v in raw):
        return None
    # Reproduce the author's explicit 5->4 rescaling and round-half-up, while
    # separately correcting item polarity. Neither version restores validation
    # lost by administering a five-point instead of four-point response scale.
    converted = [math.floor(1 + (v - 1) * .75 + .5) for v in raw]
    return {'raw_five_point_total_reverse_keyed': sum(6-v if i in STAI_REVERSE else v for i,v in enumerate(raw,1)),
            'author_rescaled_unreversed_total': sum(converted),
            'rescaled_reverse_keyed_total': sum(5-v if i in STAI_REVERSE else v for i,v in enumerate(converted,1)),
            'status': 'research reconstruction; nonstandard administered scale; not a validated clinical score'}

def prepare_pmdata(root):
    source = root/'downloads'/'pmdata.zip'
    manifest = archive_manifest(source)
    out = root/'prepared'/'pmdata'
    outcomes, participants, quality = [], {}, Counter()
    with zipfile.ZipFile(source) as z:
        members = set(z.namelist())
        ids = sorted({n.split('/')[0] for n in members if n.endswith('/pmsys/wellness.csv')})
        for pid in ids:
            daily, hourly = defaultdict(dict), defaultdict(dict)
            minute_export = []
            for metric in ('steps', 'calories', 'distance', 'heart_rate'):
                name = f'{pid}/fitbit/{metric}.json'
                if name not in members:
                    continue
                records = json.loads(z.read(name))
                stamps = defaultdict(list)
                for r in records:
                    timestamp = r.get('dateTime', '')
                    try:
                        datetime.fromisoformat(timestamp)
                    except (ValueError, TypeError):
                        quality[f'{metric}_invalid_timestamp'] += 1
                        continue
                    value = r.get('value')
                    if metric == 'heart_rate':
                        value = value.get('bpm') if isinstance(value, dict) else None
                    value = number(value)
                    if value is not None and (value < 0 or metric == 'heart_rate' and value == 0):
                        quality[f'{metric}_invalid_value'] += 1
                        value = None
                    stamps[timestamp].append(value)
                del records
                buckets, minute_days = defaultdict(list), {}
                for timestamp, values in sorted(stamps.items()):
                    value, conflict = join_unique(values)
                    quality[f'{metric}_extra_timestamp_rows'] += len(values)-1
                    quality[f'{metric}_conflicting_timestamps'] += conflict
                    day, hour = timestamp[:10], int(timestamp[11:13])
                    if value is not None:
                        buckets[(day, hour)].append(value)
                    if metric == 'steps':
                        arr = minute_days.setdefault(day, [None]*1440)
                        minute = hour*60 + int(timestamp[14:16])
                        if arr[minute] is not None:
                            raise ValueError('Multiple distinct step timestamps within one minute')
                        arr[minute] = value
                day_values = defaultdict(list)
                for (day, hour), values in sorted(buckets.items()):
                    prefix = metric + ('_bpm' if metric == 'heart_rate' else '_cm' if metric == 'distance' else '')
                    hourly[(day,hour)][prefix+'_mean' if metric == 'heart_rate' else prefix+'_sum'] = statistics.mean(values) if metric == 'heart_rate' else sum(values)
                    hourly[(day,hour)][prefix+'_n_records'] = len(values)
                    if metric == 'heart_rate':
                        hourly[(day,hour)].update(heart_rate_bpm_min=min(values),heart_rate_bpm_max=max(values))
                    day_values[day].extend(values)
                for day, values in day_values.items():
                    prefix = metric + ('_bpm' if metric == 'heart_rate' else '_cm' if metric == 'distance' else '')
                    daily[day][prefix+'_mean' if metric == 'heart_rate' else prefix+'_sum'] = statistics.mean(values) if metric == 'heart_rate' else sum(values)
                    daily[day][prefix+'_n_records'] = len(values)
                if metric == 'steps':
                    minute_export = [{'participant':pid,'date':d,'values':a,'unit':'steps/minute',
                                      'missing':'null is missing; recorded zero is zero'} for d,a in sorted(minute_days.items())]
            for metric in ('sedentary_minutes','lightly_active_minutes','moderately_active_minutes','very_active_minutes','resting_heart_rate'):
                name = f'{pid}/fitbit/{metric}.json'
                if name not in members:
                    continue
                values = defaultdict(list)
                for r in json.loads(z.read(name)):
                    v = r.get('value')
                    if metric == 'resting_heart_rate':
                        v = v.get('value') if isinstance(v,dict) else None
                    v = number(v)
                    if v is not None and v < 0:
                        v = None
                    values[r['dateTime'][:10]].append(v)
                for day, items in values.items():
                    daily[day][metric], conflict = join_unique(items)
                    quality[metric+'_conflicting_days'] += conflict
            sleep_rows = []
            name = f'{pid}/fitbit/sleep.json'
            if name in members:
                for index,r in enumerate(json.loads(z.read(name))):
                    sleep_rows.append({'participant':pid,'source_index':index,'date':r.get('dateOfSleep'),
                        **{k:r.get(k) for k in ('startTime','endTime','duration','minutesAsleep','minutesAwake','timeInBed','efficiency','type')},
                        'stages': {k:{x:v.get(x) for x in ('count','minutes')} for k,v in r.get('levels',{}).get('summary',{}).items()}})
            wellness = csv_rows(z,f'{pid}/pmsys/wellness.csv')
            dates = []
            for index,r in enumerate(wellness):
                timestamp = r['effective_time_frame']
                try:
                    d = datetime.fromisoformat(timestamp.replace('Z','+00:00')).date().isoformat()
                except ValueError:
                    quality['wellness_invalid_timestamp'] += 1
                    continue
                dates.append(d)
                stress, mood = number(r['stress']), number(r['mood'])
                outcomes.append({'id':f'pmdata:{pid}:wellness:{index}','participant':pid,'timestamp':timestamp,
                    'date_utc':d,'raw':r,'stress_intensity':6-stress if stress in (1,2,3,4,5) else None,
                    'mood_valence':mood if mood in (1,2,3,4,5) else None,
                    'stress_transform':'6 - original stress; higher means more stressed',
                    'time_alignment':'survey UTC; Fitbit wall time has no offset; not yet aligned to same-day cutoff'})
            write_rows(out/pid/'sensors-daily.jsonl',({'participant':pid,'date':d,'measurements':v} for d,v in sorted(daily.items())))
            write_rows(out/pid/'sensors-hourly.jsonl',({'participant':pid,'date':d,'hour':h,'measurements':v} for (d,h),v in sorted(hourly.items())))
            write_rows(out/pid/'steps-minute.jsonl',minute_export)
            write_rows(out/pid/'sleep-events.jsonl',sleep_rows)
            overlap = sorted(set(dates)&set(daily))
            participants[pid]={'sensor_days':len(daily),'wellness_reports':len(wellness),'wellness_days':len(set(dates)),
                'same_calendar_date_overlap_only':len(overlap),'first_sensor_date':min(daily) if daily else None,
                'last_sensor_date':max(daily) if daily else None,'sleep_events':len(sleep_rows)}
            print('PMData prepared',pid,flush=True)
    write_rows(out/'outcomes'/'wellness.jsonl',outcomes)
    manifest.update(dataset='PMData',version=VERSION,participants=participants,quality=dict(quality),
        source_url='https://datasets.simula.no/pmdata/',license='Current official page CC BY 4.0; 2020 paper CC BY-NC 4.0. Preserve both notices; present use is noncommercial research.',
        normalized_observations='No self-reports in sensor files; no imputation; null conflicts; counts accompany partial sums.',
        timestamp_status='Fitbit naive wall time, wellness Z timestamps. Same-date counts are inventory, not leakage-safe prediction cases.',
        pilot_candidates=sorted(participants,key=lambda p:(-participants[p]['same_calendar_date_overlap_only'],p))[:3])
    write_json(out/'manifest.json',manifest)
    return manifest

def prepare_lifesnaps(root):
    from bson import decode_file_iter
    source=root/'downloads'/'rais_anonymized.zip'
    manifest=archive_manifest(source,'726afe263ab4b900a721eac19b2ca13a')
    out=root/'prepared'/'lifesnaps'
    participants=defaultdict(dict)
    with zipfile.ZipFile(source) as z:
        quality={}
        for granularity in ('daily','hourly'):
            name=LIFE_PREFIX+f'csv_rais_anonymized/{granularity}_fitbit_sema_df_unprocessed.csv'
            rows=csv_rows(z,name);groups=defaultdict(list)
            for r in rows:
                groups[(r['id'],r['date'],int(float(r['hour'])) if granularity=='hourly' else None)].append(r)
            by_user=defaultdict(list);conflicts=Counter();extra=0
            for (pid,day,hour),items in sorted(groups.items()):
                measurements={};conflicting=[]
                for key in LIFE_SENSORS:
                    if key not in items[0]:continue
                    measurements[key],conflict=join_unique([number(r[key]) for r in items])
                    if conflict:conflicting.append(key);conflicts[key]+=1
                extra+=len(items)-1
                by_user[pid].append({'participant':pid,'date':day,**({'hour':hour} if hour is not None else {}),
                    'measurements':measurements,'quality':{'source_rows':len(items),'conflicting_fields_null':conflicting}})
            for pid,items in by_user.items():
                write_rows(out/pid/f'sensors-{granularity}.jsonl',items)
                participants[pid][granularity+'_rows']=len(items)
                if granularity=='daily':
                    days=[r['date'] for r in items if any(v is not None for v in r['measurements'].values())]
                    participants[pid].update(sensor_days=len(days),first_sensor_date=min(days) if days else None,last_sensor_date=max(days) if days else None)
            quality[granularity]={'source_rows':len(rows),'unique_keys':len(groups),'extra_rows':extra,'conflicting_fields':dict(conflicts)}
        with z.open(LIFE_PREFIX+'mongo_rais_anonymized/sema.bson') as f:
            sema=list(decode_file_iter(f))
        with z.open(LIFE_PREFIX+'mongo_rais_anonymized/surveys.bson') as f:
            surveys=list(decode_file_iter(f))
        ema=[];moods=Counter();sema_survey_types=Counter()
        ema_days=defaultdict(set)
        for r in sema:
            data=r['data'];pid=str(r['user_id']);kind=data.get('SURVEY_NAME');sema_survey_types[str(kind)]+=1
            if kind!='Context and Mood Survey':continue
            mood=data.get('MOOD');answered=isinstance(mood,str) and not mood.startswith('<')
            timestamp=data.get('STARTED_TS');moods[str(mood)]+=1
            if answered and timestamp:
                ema_days[pid].add(timestamp[:10])
            ema.append({'id':str(r['_id']),'participant':pid,'timestamp':timestamp,
                'completed_timestamp':data.get('COMPLETED_TS'),'mood_raw':mood,'mood_answered':answered,
                'place_raw':data.get('PLACE'),'trigger':data.get('TRIGGER'),
                'mood_category':{'JOY':'HAPPY','SADNESS':'SAD'}.get(mood,mood) if answered else None})
        write_rows(out/'outcomes'/'ema.jsonl',ema)
        # Keep the original BSON in the archive; JSON export is for ordinary safe
        # readers and preserves raw items, dates, response validity, and identity.
        write_rows(out/'outcomes'/'surveys-raw.jsonl',(safe_json(r) for r in surveys))
        stai_lookup=defaultdict(list);rescored=[];panas=[]
        for r in surveys:
            pid=str(r['user_id']);d=r['data'];kind=r['type']
            if kind not in ('stai','panas'):continue
            try:
                timestamp=datetime.strptime(d['submitdate'],'%d/%m/%Y %H:%M').isoformat()
            except (TypeError,ValueError):timestamp=None
            base={'id':str(r['_id']),'participant':pid,'timestamp':timestamp,'source_submitdate':d.get('submitdate')}
            if kind=='stai':
                scores=stai_scores(d);rescored.append({**base,'scores':scores})
                if scores and timestamp:stai_lookup[(pid,timestamp[:10])].append(scores)
            else:
                vals={i:number(d.get(f'P1[SQ{i:03d}]')) for i in range(1,21)}
                valid=all(v in (1,2,3,4,5) for v in vals.values())
                panas.append({**base,'complete_valid_items':valid,
                    'positive_affect':sum(v for i,v in vals.items() if i in PANAS_POSITIVE) if valid else None,
                    'negative_affect':sum(v for i,v in vals.items() if i not in PANAS_POSITIVE) if valid else None})
        write_rows(out/'outcomes'/'stai-reconstructed-not-primary.jsonl',rescored)
        write_rows(out/'outcomes'/'panas-rescored.jsonl',panas)
        published=csv_rows(z,LIFE_PREFIX+'scored_surveys/stai.csv');scoring_audit=Counter(published_rows=len(published))
        for r in published:
            candidates=stai_lookup.get((r['user_id'],r['submitdate']),[])
            if len(candidates)!=1:
                scoring_audit['unmatched_or_ambiguous']+=1;continue
            s=candidates[0];v=number(r['stai_stress']);scoring_audit['matched_unique_raw_response']+=1
            scoring_audit['equals_unreversed_sum']+=v==s['author_rescaled_unreversed_total']
            scoring_audit['differs_from_reverse_keyed_sum']+=v!=s['rescaled_reverse_keyed_total']
        for pid in sorted(set(participants)|set(ema_days)):
            responses=[r for r in ema if r['participant']==pid and r['mood_answered']]
            participants[pid]['answered_mood_reports']=len(responses)
            participants[pid]['answered_mood_days']=len(ema_days[pid])
            daily_path=out/pid/'sensors-daily.jsonl'
            sensor_days=set()
            if daily_path.exists():
                for line in daily_path.read_text(encoding='utf-8').splitlines():
                    row=json.loads(line)
                    if any(v is not None for v in row['measurements'].values()):sensor_days.add(row['date'])
            participants[pid]['same_calendar_date_overlap_only']=len(sensor_days&ema_days[pid])
            participants[pid]['complete_panas_reports']=sum(r['participant']==pid and r['complete_valid_items'] and r['timestamp'] is not None for r in panas)
            participants[pid]['complete_stai_reports']=sum(r['participant']==pid and r['scores'] is not None and r['timestamp'] is not None for r in rescored)
        manifest.update(dataset='LifeSnaps',version=VERSION,record_id=7229547,source_url='https://zenodo.org/records/7229547',
            requested_record_id=6826682,license='CC BY 4.0',participants=dict(participants),quality=quality,
            ema={'raw_documents':len(sema),'survey_types':dict(sema_survey_types),'mood_records':len(ema),
                 'answered_mood_records':sum(r['mood_answered'] for r in ema),'mood_values':dict(moods)},
            surveys={'raw_documents':len(surveys),'types':dict(Counter(r['type'] for r in surveys)),
                     'stai_scoring_audit':dict(scoring_audit)},
            timestamp_status='Release documentation says local time. Preserve timestamps. Published daily joins are not moment-level cutoffs.',
            targets='EMA categorical (not an ordinal stress scale); weekly PANAS separate; STAI reconstructed and quarantined.',
            excluded_predictors=['all EMA and survey fields','Fitbit stress_score and its three component scores','personality/demographics','step goals'],
            pilot_candidates=sorted(participants,key=lambda p:(-participants[p]['same_calendar_date_overlap_only'],p))[:3])
    write_json(out/'manifest.json',manifest)
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--dataset',choices=['pmdata','lifesnaps','all'],default='all')
    args=parser.parse_args();results={}
    for name,fn in [('pmdata',prepare_pmdata),('lifesnaps',prepare_lifesnaps)]:
        if args.dataset in (name,'all'):
            results[name]=fn(args.root)
            print(name,'complete',len(results[name]['participants']),'participants',flush=True)
    write_json(args.root/'prepared'/'latest-preparation.json',{
        'version':VERSION,'datasets_prepared_this_invocation':list(results),'model_calls':0})

if __name__=='__main__':main()
