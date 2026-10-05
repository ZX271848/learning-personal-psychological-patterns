"""One isolated dataset/target process; freeze all six models before test scoring."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
COMMON = STUDIES/'pmdata-cohort/baselines'
sys.path.insert(0,str(COMMON))
import cart_regression as R
import cart_pairwise as P
from cart_conventional_features import ConventionalEncoder, conventional_features
import numpy as np
from threadpoolctl import threadpool_limits
from models import LAMBDAS, Scaler, RidgeModel, moments, pooled, multilevel_path, person_weights
from apfl import APFLModel, GRID, CHECKPOINTS, train_path

SOURCES = {
    'pmdata': 'pmdata-cohort/baselines/runs/cart-conventional-20261004-044712',
    'lifesnaps': 'lifesnaps-cohort/baselines/runs/cart-comparison-20261004-054700/regression'}
PAIR_SOURCES = {
    'pmdata': 'pmdata-cohort/baselines/runs/cart-pairwise-20261004-051055',
    'lifesnaps': 'lifesnaps-cohort/baselines/runs/cart-comparison-20261004-054700/pairwise'}


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def summarize(per):
    answered = [v for v in per.values() if v['declared_pairs']]
    w,t,l = [sum(v[k] for v in per.values()) for k in ('wins','ties','losses')]
    total = sum(v['possible_pairs'] for v in per.values())
    result = {'participants_total':len(per),'participants_answered':len(answered),
        'positive':sum(v['wins']>v['losses'] for v in answered),
        'negative':sum(v['wins']<v['losses'] for v in answered),
        'zero_answered':sum(v['wins']==v['losses'] for v in answered),
        'macro_in_claim_accuracy':float(np.mean([v['in_claim_accuracy'] for v in answered])) if answered else None,
        'pooled_in_claim_accuracy':(w+.5*t)/(w+t+l) if w+t+l else None,
        'pair_coverage':(w+t+l)/total if total else 0.,
        'macro_pair_coverage':float(np.mean([v['declared_pairs']/v['possible_pairs'] if v['possible_pairs'] else 0. for v in per.values()])),
        'mean_excess_over_all':float(np.mean([v['all_pair_excess'] for v in per.values()])),
        'pooled_wins_ties_losses':[w,t,l], 'possible_pairs':total}
    if all('mse' in v for v in per.values()):
        result.update(macro_mse=float(np.mean([v['mse'] for v in per.values()])),
                      macro_mae=float(np.mean([v['mae'] for v in per.values()])))
    return result


def score_day(rows, pred):
    result = R.evaluate(rows,pred)
    result['summary'] = summarize(result['per_participant'])
    return result


def score_pair(rows, indices, scores, margin):
    result = P.score_pairs(rows,*indices[:3],scores,margin)
    result['summary'] = summarize(result['per_participant'])
    return result


def label_hash(rows):
    return hashlib.sha256(json.dumps([(r['id'],r['participant'],r['date'],r['label']) for r in rows],ensure_ascii=False).encode()).hexdigest()


def matrix_hash(x):
    return hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()


def load_data(dataset,target):
    study = STUDIES/(dataset+'-cohort')
    source = STUDIES/SOURCES[dataset]/target
    pair_source = STUDIES/PAIR_SOURCES[dataset]/target
    old = load(source/'frozen-model.json')
    split = load(source/'split.json')
    assert split == load(pair_source/'split.json')
    assert old['encoder'] == load(pair_source/'frozen-model.json')['encoder']
    protocol = load(source/'protocol.json')
    changed = {}
    for relative,digest in protocol['source_hashes'].items():
        path = study/relative.replace('\\','/')
        actual = R.sha(path)
        if actual != digest:
            if relative.replace('\\','/').startswith('data/'):
                raise AssertionError(f'CART source data changed: {path}')
            changed[relative] = {'old':digest,'current':actual}
    if dataset == 'pmdata':
        cls, feature = ConventionalEncoder, conventional_features
        feature_file = COMMON/'cart_conventional_features.py'
        assert R.sha(feature_file) == protocol['conventional_encoder_sha256']
    else:
        sys.path.insert(0,str(study/'baselines'))
        from cart_features import LifeSnapsEncoder, features
        cls, feature = LifeSnapsEncoder, features
        feature_file = study/'baselines/cart_features.py'
        assert R.sha(feature_file) == protocol['feature_sha256']
    os.environ['PSY_TARGET'] = target
    sys.path.insert(0,str(study/'harness'))
    from psych_agent.tree_data import load_cases
    parts = {k:[] for k in ('train','validation','test')}
    for person,partitions in sorted(split.items()):
        cases = {r['id']:r for group in load_cases(study/'data',person).values() for r in group}
        seen = set()
        for key,entries in partitions.items():
            for entry in entries:
                row = cases[entry['id']]
                assert row['date'] == entry['date'] and row['participant'] == person
                assert row['id'] not in seen
                seen.add(row['id'])
                parts[key].append(row)
    encoder = cls()
    for key,value in old['encoder'].items():
        setattr(encoder,key,np.asarray(value) if key == 'global_medians' else value)
    x = {}
    for name in ('train','validation'):
        for row in parts[name]:
            row['features'] = feature(row['observation'])
        x[name] = encoder.transform(parts[name])
    # Independent refit audit on training rows; actual models use old frozen encoder.
    refit = cls().fit(parts['train'])
    np.testing.assert_allclose(refit.transform(parts['train']),x['train'],rtol=1e-12,atol=1e-10)
    assert encoder.snapshot() == old['encoder']
    provenance = {'source':str(source),'source_pairwise':str(pair_source),
        'source_sha256':{name:R.sha(source/name) for name in ('protocol.json','split.json','frozen-model.json','evaluation.json')},
        'feature_sha256':R.sha(feature_file),'changed_harness_hashes':changed,
        'train_label_sha256':label_hash(parts['train']),'validation_label_sha256':label_hash(parts['validation']),
        'train_matrix_sha256':matrix_hash(x['train']),'validation_matrix_sha256':matrix_hash(x['validation']),
        'participants':len(split),'feature_count':len(encoder.names),
        'checks':{'source_data_hashes_unchanged':True,'split_reused_exactly':True,
                  'encoder_reused_exactly':True,'train_encoder_refit_matches':True}}
    return parts,x,encoder,feature,split,provenance


class NullModel:
    def __init__(self,value): self.value = float(value)
    def predict(self,x,persons): return np.full(len(x),self.value)
    def snapshot(self): return {'type':'null','value':self.value}


def restore(data):
    if data['type'] == 'null': return NullModel(data['value'])
    return RidgeModel.restore(data) if data['type'] == 'ridge' else APFLModel.restore(data)


def pair_scores(model,forward,reverse,persons):
    # Least-squares labels are +/-1; neural probabilities are 0..1.
    scale = .5 if isinstance(model,RidgeModel) else 1.
    return scale*(model.predict(forward,persons)-model.predict(reverse,persons))


def prepare(parts,x,objective):
    if objective == 'regression':
        persons = [r['participant'] for r in parts['train']]
        matrix = x['train']
        y = np.array([r['label'] for r in parts['train']],dtype=float)
        scorer = None
    else:
        matrix,y,_,counts = P.training_pairs(parts['train'],x['train'])
        train_indices = P.pair_indices(parts['train'],True)
        persons = train_indices[2]*2
        scorer = P.pair_indices(parts['validation'])
    scaler = Scaler().fit(matrix,persons)
    matrix = scaler.transform(matrix)
    if objective == 'regression':
        validation = (scaler.transform(x['validation']),[r['participant'] for r in parts['validation']])
    else:
        a,b,people,_ = scorer
        validation = (scaler.transform(P.pair_features(x['validation'],a,b)),
                      scaler.transform(P.pair_features(x['validation'],b,a)),people)
    return matrix,y,persons,scaler,validation,scorer


def fit_family(parts,x,objective,family,out,encoder):
    start = time.perf_counter()
    matrix,y,persons,scaler,validation,indices = prepare(parts,x,objective)
    weights = person_weights(persons)
    constant = float(np.average(y,weights=weights)) if objective == 'regression' else .5
    best_model, best_record, best_key = None,None,None
    records = []
    def consider(model,config,regularization=0.,round_=0,lr=0.):
        nonlocal best_model,best_record,best_key
        null = isinstance(model,NullModel)
        if objective == 'regression':
            pred = model.predict(*validation)
            mse = float(np.average((np.array([r['label'] for r in parts['validation']])-pred)**2,
                                  weights=R.user_weights(parts['validation'])))
            choices = [(None,{'macro_mse':mse},-mse)]
        else:
            scores = pair_scores(model,*validation)
            choices = [(margin,score_pair(parts['validation'],indices,scores,margin)['summary'],None) for margin in ((0.,) if null else P.MARGINS)]
        for margin,metrics,value in choices:
            if value is None: value = metrics['mean_excess_over_all']
            key = (value,int(null),regularization,-round_,-lr,margin or 0.)
            record = {'configuration':config,'margin':margin,'validation':metrics}
            records.append(record)
            if best_key is None or key > best_key:
                best_key, best_model, best_record = key,model,record
    consider(NullModel(constant),{'null':True})
    if family in ('ridge','hierarchical_ridge'):
        names,mats,vecs = moments(matrix,y if objective == 'regression' else 2*y-1,persons)
        if family == 'ridge':
            for penalty in LAMBDAS:
                consider(pooled(mats,vecs,penalty),{'lambda_global':penalty},penalty)
        else:
            for local in LAMBDAS:
                for global_,model in multilevel_path(names,mats,vecs,local):
                    consider(model,{'lambda_global':global_,'lambda_personal':local},local+global_)
        print(json.dumps({'phase':'linear_fit_complete','family':family,'objective':objective,'seconds':round(time.perf_counter()-start,1)}),flush=True)
    else:
        for lr,decay in GRID:
            for round_,model in train_path(matrix,y,persons,objective,lr,decay):
                consider(model,{'learning_rate':lr,'weight_decay':decay,'round':round_,'hidden':16},decay,round_,lr)
            print(json.dumps({'phase':'apfl_configuration_complete','objective':objective,'lr':lr,'decay':decay,'seconds':round(time.perf_counter()-start,1)}),flush=True)
    out.mkdir(parents=True,exist_ok=False)
    frozen = {'objective':objective,'family':family,'selected':best_record,'candidates':records,
              'encoder':encoder.snapshot(),'scaler':scaler.snapshot(),'model':best_model.snapshot(),
              'frozen_utc':datetime.now(timezone.utc).isoformat(),'training_seconds':time.perf_counter()-start}
    R.write(out/'frozen-model.json',frozen)
    replay = restore(load(out/'frozen-model.json')['model'])
    if objective == 'regression':
        np.testing.assert_array_equal(best_model.predict(*validation),replay.predict(*validation))
    else:
        np.testing.assert_array_equal(pair_scores(best_model,*validation),pair_scores(replay,*validation))
    print(json.dumps({'phase':'frozen','family':family,'objective':objective,'selected':best_record}),flush=True)
    return out


def evaluate_frozen(out,parts,xt,provenance):
    frozen = load(out/'frozen-model.json')
    digest = R.sha(out/'frozen-model.json')
    model = restore(frozen['model'])
    scaler = Scaler()
    scaler.mean,scaler.scale = (np.array(frozen['scaler'][k]) for k in ('mean','scale'))
    rows = parts['test']
    if frozen['objective'] == 'regression':
        tx = scaler.transform(xt)
        persons = [r['participant'] for r in rows]
        pred = model.predict(tx,persons)
        np.testing.assert_allclose(pred,restore(load(out/'frozen-model.json')['model']).predict(tx,persons),rtol=0,atol=0)
        result = score_day(rows,pred)
        predictions = [{'id':r['id'],'participant':r['participant'],'label':r['label'],'prediction':float(p)} for r,p in zip(rows,pred)]
        # Independently compare all pairs using the common pair scorer.
        ix = P.pair_indices(rows)
        check = score_pair(rows,ix,pred[ix[0]]-pred[ix[1]],0.)
        for person in persons:
            for field in ('wins','ties','losses','declared_pairs'):
                assert result['per_participant'][person][field] == check['per_participant'][person][field]
        checks = {'serialized_model_replay_matches':True,'day_pair_scoring_matches':True}
    else:
        ix = P.pair_indices(rows)
        a,b,persons,_ = ix
        forward,reverse = (scaler.transform(P.pair_features(xt,l,r)) for l,r in ((a,b),(b,a)))
        scores = pair_scores(model,forward,reverse,persons)
        np.testing.assert_allclose(scores,-pair_scores(model,reverse,forward,persons),rtol=0,atol=0)
        np.testing.assert_allclose(scores,pair_scores(restore(load(out/'frozen-model.json')['model']),forward,reverse,persons),rtol=0,atol=0)
        margin = frozen['selected']['margin']
        result = score_pair(rows,ix,scores,margin)
        predictions = [{'participant':p,'a_id':rows[l]['id'],'b_id':rows[r]['id'],
            'label_a':rows[l]['label'],'label_b':rows[r]['label'],'signed_score':float(s),'decision':int(c)}
            for l,r,p,s,c in zip(a,b,persons,scores,P.decisions(scores,margin))]
        checks = {'serialized_model_replay_matches':True,'order_antisymmetry':True}
    R.write(out/'evaluation.json',{'selection':frozen['selected'],'frozen_sha256':digest,
        'test':result,'test_predictions':predictions,'checks':checks,'source':provenance['source']})
    print(json.dumps({'phase':'test_complete','model':out.name,'test':result['summary']}),flush=True)
    return {'method':frozen['family'],'objective':frozen['objective'],**result['summary']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset',choices=tuple(SOURCES),required=True)
    ap.add_argument('--target',required=True)
    ap.add_argument('--output',type=Path,required=True)
    args = ap.parse_args()
    cpu = R.one_cpu()
    out = args.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    started = time.perf_counter()
    parts,x,encoder,feature,split,provenance = load_data(args.dataset,args.target)
    protocol = {'created_utc':datetime.now(timezone.utc).isoformat(),'dataset':args.dataset,'target':args.target,
        'source':provenance,'cpu':cpu,'seed':1729,'protocol_sha256':R.sha(HERE/'PROTOCOL.md'),
        'code_sha256':{p.name:R.sha(p) for p in HERE.glob('*.py')},'numpy_version':np.__version__,
        'model_api_calls':0,'test_opened_after_all_six_models_frozen':True}
    R.write(out/'protocol.json',protocol)
    R.write(out/'split.json',split)
    (out/'PROTOCOL.md').write_bytes((HERE/'PROTOCOL.md').read_bytes())
    print(json.dumps({'phase':'data_ready','dataset':args.dataset,'target':args.target,'dimensions':{k:list(v.shape) for k,v in x.items()},'cpu':cpu}),flush=True)
    frozen_paths = []
    with threadpool_limits(limits=1):
        for objective in ('regression','pairwise'):
            for family in ('ridge','hierarchical_ridge','apfl'):
                frozen_paths.append(fit_family(parts,x,objective,family,out/(family+'-'+objective),encoder))
        # No test features or model predictions were computed before this point.
        for row in parts['test']:
            row['features'] = feature(row['observation'])
        xt = encoder.transform(parts['test'])
        old_predictions = load(Path(provenance['source'])/'evaluation.json')['test_predictions']
        assert [(r['id'],r['label']) for r in parts['test']] == [(r['id'],r['label']) for r in old_predictions]
        results = [evaluate_frozen(path,parts,xt,provenance) for path in frozen_paths]
    for name,digest in provenance['source_sha256'].items():
        assert R.sha(Path(provenance['source'])/name) == digest
    R.write(out/'results.json',{'dataset':args.dataset,'target':args.target,'results':results,
        'seconds':time.perf_counter()-started,'test_label_sha256':label_hash(parts['test']),
        'test_matrix_sha256':matrix_hash(xt),'checks':{'source_CART_unchanged':True,'test_labels_match_CART':True}})
    print(json.dumps({'phase':'target_complete','dataset':args.dataset,'target':args.target,'seconds':time.perf_counter()-started}),flush=True)


if __name__ == '__main__':
    main()
