"""Sequential, one-core local suite; logs and selected models survive interruption."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TARGETS = [('pmdata','stress'),('pmdata','mood'),('pmdata','readiness'),('lifesnaps','valence'),('lifesnaps','tiredness')]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    suite = {'started_utc':datetime.now(timezone.utc).isoformat(),'jobs':[]}
    for dataset,target in TARGETS:
        name = dataset+'-'+target
        cmd = [sys.executable,'-X','utf8',str(HERE/'run.py'),'--dataset',dataset,'--target',target,'--output',str(root/name)]
        print(json.dumps({'start':name}),flush=True)
        with (root/(name+'.log')).open('w',encoding='utf-8') as log:
            result = subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        suite['jobs'].append({'dataset':dataset,'target':target,'exit_code':result.returncode})
        (root/'suite.json').write_text(json.dumps(suite,indent=2),encoding='utf-8')
        print(json.dumps({'finished':name,'exit_code':result.returncode}),flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)
    suite['finished_utc'] = datetime.now(timezone.utc).isoformat()
    (root/'suite.json').write_text(json.dumps(suite,indent=2),encoding='utf-8')


if __name__ == '__main__':
    main()
