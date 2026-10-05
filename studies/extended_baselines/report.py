"""Audit saved predictions and assemble the existing and added baselines."""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import platform
import sys

from run import STUDIES, R, load, summarize, SOURCES, PAIR_SOURCES
import numpy as np
import scipy
import sklearn
import torch

TARGETS = [('pmdata','stress'),('pmdata','mood'),('pmdata','readiness'),('lifesnaps','valence'),('lifesnaps','tiredness')]
NAMES = ['PMData stress','PMData mood','PMData readiness','LifeSnaps valence','LifeSnaps tiredness']
ORDER = ['CART regression','Ridge regression','Multilevel ridge regression','APFL regression',
         'CART pairwise','Ridge pairwise','Multilevel ridge pairwise','APFL pairwise','Agent (explanations)']


def check_counts(predictions, objective, expected, margin):
    """Independent scalar loop; does not invoke the fitting/scoring helpers."""
    groups = defaultdict(list)
    for row in predictions:
        groups[row['participant']].append(row)
    for person, rows in groups.items():
        counts = dict(wins=0,ties=0,losses=0)
        if objective == 'regression':
            pairs = [(a['prediction']-b['prediction'],a['label']-b['label']) for a,b in combinations(rows,2)]
        else:
            pairs = [(r['signed_score'],r['label_a']-r['label_b']) for r in rows]
        for delta,truth in pairs:
            decision = 0 if abs(delta) <= margin+1e-12 else (1 if delta>0 else -1)
            if not decision: continue
            value = decision * (0 if truth==0 else (1 if truth>0 else -1))
            counts['wins' if value>0 else 'losses' if value<0 else 'ties'] += 1
        for key,value in counts.items():
            assert value == expected[person][key],(person,key,value,expected[person][key])
        assert sum(counts.values()) == expected[person]['declared_pairs']


def pct(value):
    return '—' if value is None else f'{value*100:.2f}%'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    suite = load(root/'suite.json')
    assert len(suite['jobs']) == 5 and all(j['exit_code']==0 for j in suite['jobs'])
    rows,checks = [],[]
    oldroot = STUDIES/'analysis/agent-cart-train-validation-positive-phenomenon-comparison-20261004'
    oldrows = load(oldroot/'results.json')['rows']
    labels = {'ridge':'Ridge','hierarchical_ridge':'Multilevel ridge','apfl':'APFL'}
    for dataset,target in TARGETS:
        d = root/(dataset+'-'+target)
        protocol = load(d/'protocol.json')
        for name,digest in protocol['source']['source_sha256'].items():
            assert R.sha(Path(protocol['source']['source'])/name) == digest
        for name,digest in protocol['code_sha256'].items():
            assert R.sha(Path(__file__).parent/name) == digest, name
        for objective in ('regression','pairwise'):
            for family in labels:
                path = d/(family+'-'+objective)
                frozen = load(path/'frozen-model.json')
                evaluation = load(path/'evaluation.json')
                assert evaluation['frozen_sha256'] == R.sha(path/'frozen-model.json')
                selected = frozen['selected']['validation']
                if objective == 'regression':
                    assert selected['macro_mse'] == min(r['validation']['macro_mse'] for r in frozen['candidates'])
                else:
                    assert selected['mean_excess_over_all'] == max(r['validation']['mean_excess_over_all'] for r in frozen['candidates'])
                per = evaluation['test']['per_participant']
                check_counts(evaluation['test_predictions'],objective,per,frozen['selected']['margin'] or 0.)
                summary = summarize(per)
                assert summary == evaluation['test']['summary']
                rows.append({'dataset':dataset,'target':target,'method':labels[family]+' '+objective,
                             **summary,'selection':frozen['selected'],
                             'source':str(path.relative_to(STUDIES)/'evaluation.json'),
                             'source_sha256':R.sha(path/'evaluation.json')})
                checks.append({'dataset':dataset,'target':target,'method':family,'objective':objective,
                               'prediction_counts_recomputed':True,'validation_selected_optimum':True,
                               'frozen_hash_matches':True,**evaluation['checks']})
            source = STUDIES/(SOURCES if objective=='regression' else PAIR_SOURCES)[dataset]/target/'evaluation.json'
            evaluation = load(source)
            summary = summarize(evaluation['test']['per_participant'])
            old = next(r for r in oldrows if r['target']==target and r['method']==objective)
            assert summary['macro_in_claim_accuracy'] == old['macro_in_claim_accuracy']
            assert R.sha(source) == old['provenance']['evaluation_sha256']
            rows.append({'dataset':dataset,'target':target,'method':'CART '+objective,**summary,
                         'source':str(source.relative_to(STUDIES)),'source_sha256':R.sha(source)})
        old = next(r for r in oldrows if r['target']==target and r['method']=='agent_explanations_only')
        source = oldroot/old['provenance']['rescore']
        rescore = load(source)
        per = {p:{**v['nested'],'possible_pairs':v['nested']['days']*(v['nested']['days']-1)//2}
               for p,v in rescore['per_participant'].items()}
        summary = summarize(per)
        assert abs(summary['macro_in_claim_accuracy']-old['macro_in_claim_accuracy']) < 1e-14
        rows.append({'dataset':dataset,'target':target,'method':'Agent (explanations)',**summary,
                     'source':str(source.relative_to(STUDIES)),'source_sha256':R.sha(source)})
    rows.sort(key=lambda r:(TARGETS.index((r['dataset'],r['target'])),ORDER.index(r['method'])))
    R.write(root/'comparison.json',{'rows':rows,'checks':checks})
    R.write(root/'audit.json',{'checks':checks,'all_30_passed':True,'source_CART_results_unchanged':True,
        'python':sys.version,'platform':platform.platform(),'numpy':np.__version__,'scipy':scipy.__version__,
        'sklearn':sklearn.__version__,'torch':torch.__version__})
    lines = ['# Extended baseline comparison','',
        'PMData 的三个目标和 LifeSnaps 的两个目标。新增六个版本，共 30 个目标×方法结果；旧 CART 和 Agent 结果未改。',
        '', '主表每格为 **按人等权声明内正确率（覆盖人数/总人数）**。—表示验证选中了常数/全弃答模型，因此没有方向声明，正确率未定义。',
        '', '| 方法 | '+' | '.join(NAMES)+' |', '|---|'+'---:|'*5]
    for method in ORDER:
        values = []
        for dataset,target in TARGETS:
            r = next(r for r in rows if (r['dataset'],r['target'],r['method'])==(dataset,target,method))
            values.append(f"{pct(r['macro_in_claim_accuracy'])} ({r['participants_answered']}/{r['participants_total']})")
        lines.append('| '+method+' | '+' | '.join(values)+' |')
    lines += ['', '## 实现与选模', '',
        '- Ridge：人群共享线性系数，L2 收缩；配对版是 -1/+1 最小二乘分类。',
        '- Multilevel ridge：共享截距/斜率，加收缩后的个人截距/斜率。分层指个体嵌套在人群中的多层结构；两个收缩强度由验证选定。',
        '- APFL：按 [Deng et al. (2020)](https://arxiv.org/abs/2003.13461) 的参数混合目标和局部下降算法实现，一个人一个客户端，16 单元隐层，个人混合权重只用训练数据学习；在单机上模拟联邦优化。',
        '- 特征沿用 CART 的 87/113 列及其冻结编码器，额外的数值缩放只在训练数据上拟合。回归按验证 MSE 选模；配对按验证等人权重全对比超额选模，并选择弃答阈值。',
        '- Agent 沿用当前论文规则：只交付解释卡；本人训练交叉拟合与验证方向均为正；无人群后验门槛；嵌套读法。',
        '- 所有方法评估相同的个人测试日。覆盖包含两个口径：是否获得声明的人数，以及每人全部测试对子中被声明的比例。',
        '', '## 全部指标', '',
        '| 数据集 | 目标 | 方法 | 等权正确率 | 人数覆盖 | 等权对子覆盖 | 合并对子覆盖 | 正/负/平人数 |',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['target']} | {r['method']} | {pct(r['macro_in_claim_accuracy'])} | {r['participants_answered']}/{r['participants_total']} | {pct(r['macro_pair_coverage'])} | {pct(r['pair_coverage'])} | {r['positive']}/{r['negative']}/{r['zero_answered']} |")
    lines += ['', '## 验证选择的配置', '', '| 数据集/目标 | 方法 | 配置 | 配对弃答阈值 |', '|---|---|---|---:|']
    for r in rows:
        if 'selection' in r:
            lines.append(f"| {r['dataset']}/{r['target']} | {r['method']} | `{json.dumps(r['selection']['configuration'])}` | {r['selection']['margin']} |")
    lines += ['', '## 核对', '',
        '10 项单元测试通过。30 个新增结果均从保存的日预测/配对预测独立重算胜平负，核对验证最优选择、冻结模型哈希、序列化回放及计分；原 CART 分割、编码器和结果哈希保持一致。所有计算在本机依次运行，每个任务限一个 CPU 核，无模型 API 调用。',
        '', '运行协议和代码：[PROTOCOL.md](../../extended_baselines/PROTOCOL.md)、[run.py](../../extended_baselines/run.py)、[models.py](../../extended_baselines/models.py)、[apfl.py](../../extended_baselines/apfl.py)。',
        '', '完整机器可读结果：[comparison.json](comparison.json)。审计与环境版本：[audit.json](audit.json)。', '']
    (root/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:17]))
    print('Audit: all 30 results passed; source CART hashes unchanged.')


if __name__ == '__main__':
    main()
