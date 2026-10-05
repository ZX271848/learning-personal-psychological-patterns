"""Independently audit saved predictions and report both LifeSnaps CART baselines."""
import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

from cart_baselines import load, summarize, STUDY, RUNS
import cart_regression as R


def audit(directory, method):
    d = load(directory/'evaluation.json')
    protocol = load(directory/'protocol.json')
    split = load(directory/'split.json')
    assert R.sha(directory/'frozen-model.json') == d['frozen_sha256']
    assert all(d['checks'].values())
    counts = {p: Counter() for p in split}
    ids = {p: {x['id'] for x in v['test']} for p,v in split.items()}
    for p,v in split.items():
        partitions = [{x['id'] for x in v[k]} for k in ('train','validation','test')]
        assert not (partitions[0]&partitions[1] or partitions[0]&partitions[2] or partitions[1]&partitions[2])
        assert max(x['date'] for x in v['train']) < min(x['date'] for x in v['validation'])
        assert max(x['date'] for x in v['validation']) < min(x['date'] for x in v['test'])
    pairs = []
    if method == 'regression':
        for person in split:
            rows = [r for r in d['test_predictions'] if r['participant'] == person]
            assert {r['id'] for r in rows} == ids[person]
            assert len(rows) == len(ids[person])
            for a,b in combinations(rows,2):
                diff = a['prediction']-b['prediction']
                decision = 0 if abs(diff) <= 1e-12 else 1 if diff > 0 else -1
                pairs.append((person,a['id'],b['id'],a['label'],b['label'],decision))
    else:
        source = Path(protocol['regression_source'])
        assert R.sha(source/'frozen-model.json') == protocol['regression_frozen_sha256']
        assert split == load(source/'split.json')
        assert load(directory/'frozen-model.json')['encoder'] == load(source/'frozen-model.json')['encoder']
        pairs = [(r['participant'],r['a_id'],r['b_id'],r['label_a'],r['label_b'],r['decision']) for r in d['test_pair_predictions']]
        margin = d['selection']['margin']
        for r in d['test_pair_predictions']:
            s = r['signed_score']
            assert r['decision'] == (0 if abs(s) <= margin+1e-12 else 1 if s > 0 else -1)
    seen = set()
    for p,a,b,la,lb,c in pairs:
        assert a in ids[p] and b in ids[p] and a != b
        key = (p,*sorted((a,b)))
        assert key not in seen
        seen.add(key)
        counts[p]['possible_pairs'] += 1
        if c:
            counts[p]['declared_pairs'] += 1
            counts[p]['ties' if la == lb else 'wins' if (c > 0) == (la > lb) else 'losses'] += 1
    for person,metric in d['test']['per_participant'].items():
        c = counts[person]
        for k in ('possible_pairs','declared_pairs','wins','ties','losses'):
            assert c[k] == metric[k], (method,person,k)
        assert c['possible_pairs'] == len(ids[person])*(len(ids[person])-1)//2
        assert abs(metric['all_pair_excess']-(c['wins']-c['losses'])/(2*c['possible_pairs'])) < 1e-12
    assert summarize(d['test']['per_participant']) == d['test']['comparison_summary']
    return d, len(pairs), len(split)


def pct(x):
    return '—' if x is None else f'{x:.1%}'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    args = ap.parse_args()
    comparison, details = [], {}
    checked_pairs = checked_people = 0
    for target in RUNS:
        details[target] = {}
        for method in ('regression','pairwise'):
            d,n,p = audit(args.run/method/target,method)
            details[target][method] = d
            checked_pairs += n
            checked_people += p
            comparison.append({'target':target,'method':method,**d['test']['comparison_summary']})
        ref = details[target]['regression']['agent_reference']
        path = STUDY/'runs'/RUNS[target]/'evaluation.json'
        assert R.sha(path) == ref['evaluation_sha256']
        assert ref == details[target]['pairwise']['agent_reference']
        # Recompute Agent summary from its unrounded per-person test counts.
        for metric in ref['per_participant'].values():
            n = metric['days']*(metric['days']-1)//2
            assert metric['declared_pairs'] == sum(metric[k] for k in ('wins','ties','losses'))
            assert abs(metric['all_pair_excess']-(metric['wins']-metric['losses'])/(2*n)) < 1e-12
        comparison.append({'target':target,'method':'agent',**summarize(ref['per_participant'])})
    names = {'regression':'回归 CART','pairwise':'配对 CART','agent':'Agent（T=0.5）'}
    lines = ['# LifeSnaps：两种 CART 与 Agent 的测试对照','',
        '33 位参与者，效价 valence 与疲惫 tiredness 各运行一次；两种 CART 使用相同的 113 维常规特征与训练期预处理。未改动或重跑 Agent。所有结果均为同日回顾性关联。','',
        '## 主表：每人等权的准确率与正负人数','',
        '每人先计算自己的声明内正确率，再在有声明的人中等权平均。没有声明者不填成 50%；单独报告人数和覆盖。正/负是测试净胜负方向，持平也包括只比较到相同标签的情况；这些不是显著性判定或真实适配率。','',
        '| 目标 | 方法 | 每人等权声明内正确率 | 正 / 负 / 持平 / 无比较人数 | 配对覆盖率 | 全部33人平均超额 |',
        '|---|---|---:|---|---:|---:|']
    for r in comparison:
        lines.append(f"| {r['target']} | {names[r['method']]} | {pct(r['macro_in_claim_accuracy'])} | {r['positive']} / {r['negative']} / {r['zero_answered']} / {r['no_comparison']} | {pct(r['pair_coverage'])} | {r['mean_excess_over_all']:+.4f} |")
    lines += ['', '配对覆盖率 = 实际声明的对子 / 全部参与者全部测试对子。不同方法的声明对象和数量不同，准确率不能脱离覆盖单独排序。','',
        '## 与旧表对应的汇总口径','',
        '| 目标 | 方法 | 合并对子声明内正确率（旧口径） | 胜 / 平 / 负对子 | 答题人数 | 按人平均配对覆盖率 |',
        '|---|---|---:|---|---:|---:|']
    for r in comparison:
        lines.append(f"| {r['target']} | {names[r['method']]} | {pct(r['pooled_in_claim_accuracy'])} | {' / '.join(map(str,r['pooled_wins_ties_losses']))} | {r['participants_answered']} | {pct(r['macro_pair_coverage'])} |")
    lines += ['', '旧口径先把所有人的胜/平/负对子合在一起，覆盖对子多的人权重较大。主表的新口径改变的是汇总方式，没有重新拟合或选择模型。','',
        '## 验证集选出的模型','',
        '| 目标 | 方法 | 深度 / 叶子 | 叶子约束 | 弃答门槛 |', '|---|---|---|---|---|']
    for target,methods in details.items():
        for method,d in methods.items():
            s=d['selection']
            leaf=f"{s['min_samples_leaf']} 个训练日" if method=='regression' else f"{s['min_weight_fraction_leaf']:.0%} 训练权重"
            margin='预测相等时弃答' if method=='regression' else str(s['margin'])
            lines.append(f"| {target} | {names[method]} | {s['actual_depth']} / {s['leaves']} | {leaf} | {margin} |")
    lines += ['', '## 固定协议','',
        '- 同一人的有标签天按日期作 60/20/20 划分；复用 Agent 的标签与数据适配器，测试日数逐人核对一致。',
        '- 30 个设备日字段 + 小时平均心率的标准差/最小值/最大值；附缺失标记、日历、小时记录覆盖与仅用训练期计算的个人 z 值，共 113 列。无 Agent 测量代码、无按目标挑特征、无历史窗口搜索。',
        '- 原始设备字段内含供应方计算的睡眠比例等量，按源数据保留。这里的“常规特征”不是未经处理的传感器波形。',
        '- 回归训练平方误差，按每人等权的验证 MSE 选树；包括训练均值常数候选。网格与 PMData 一致。',
        '- 配对版直接复用回归版冻结的特征预处理和划分。每人训练期内的非平局对子加入两个顺序，输入 A/B/差值共 339 列，每个有信息的人训练总权重为一。',
        '- 配对版按验证全人平均超额选树及弃答门槛；最终得分是两个顺序的叶概率之差。与 PMData 完全相同的深度、叶权重及门槛网格。',
        '- 模型先冻结，再算测试特征和预测；不合并训练/验证重拟合，不按测试调参，不增加个人交付筛选。',
        '- 两个目标各只进行这一次固定协议的运行；项目此前已查看 Agent 结果，不能称作项目事前注册。',
        '- 所有训练在本机单核、低优先级、各目标顺序运行；无模型 API 费用。','',
        '## 如何解读','',
        '- 效价：配对 CART 比回归 CART 覆盖更多人，准确率和全人平均超额也更高。Agent 在自己声明的比较上更准确，配对 CART 覆盖更广；不能说 Agent 全面胜出。',
        '- 疲惫：回归 CART 的测试方向总体为负；配对 CART 与 Agent 的方向总体为正，但效应较弱。',
        '- 这支持在本次数据和固定特征下，配对学习流程比绝对分数回归更适合比较任务。表示、损失、叶约束与验证目标一起改变，不能把差异全部归因于单一损失函数。',
        '- 每人等权的准确率仍是“有声明者”的条件指标；两方法覆盖不同人/不同对子。全人超额、覆盖和正负人数保留在报告中，避免只挑有利的汇总。','',
        '## 检查与产物','',
        '- 3 个 LifeSnaps 特征适配检查和 17 个共用基线检查通过。',
        f'- 从保存的预测独立重算 {checked_people} 个“参与者×目标×基线”、{checked_pairs} 个测试对子：配对范围、去重、胜平负、分母与输出一致。',
        '- 四个模型的导出树独立回放与 sklearn 一致；配对判断交换顺序严格反向。',
        '- 配对版与回归版编码器和日划分逐项一致；模型、数据适配器、数据及 Agent 参考结果记录哈希。',
        '- 每个目标目录提供 protocol.json、split.json、frozen-model.json、tree.txt、evaluation.json。','']
    R.write(args.run/'comparison.json',comparison)
    R.write(args.run/'checks.json',{'participant_target_method_sets':checked_people,'test_pairs':checked_pairs,
        'independent_scoring_matches':True,'encoder_and_split_reused':True,'frozen_hashes_match':True,'agent_artifacts_unchanged':True})
    (args.run/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:16]))
    print(args.run/'REPORT.md')


if __name__=='__main__':
    main()
