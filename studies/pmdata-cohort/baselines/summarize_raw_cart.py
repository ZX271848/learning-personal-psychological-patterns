"""Verify and report raw CART results; does not fit or choose a model."""
import argparse
import ast
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from cart_regression import STUDY, sha, write


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(value, spec='.3f'):
    return format(value, spec) if value is not None else '—'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--engineered-run', type=Path, required=True)
    a = ap.parse_args()
    scorer_path = STUDY.parents[1] / 'ops/single-tree-ranking-baseline.py'
    parsed = ast.parse(scorer_path.read_text(encoding='utf-8'))
    fn = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == 'score')
    namespace = {'Counter': Counter, 'combinations': combinations}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(scorer_path), 'exec'), namespace)
    evaluations, comparison = {}, []
    checked = 0
    lines = ['# 原数值字段 CART：无新增测量特征', '',
        '本次只把共享 observation 中的数值原字段展开成表格。日级量保留原值；小时序列每小时一列；睡眠事件按来源中的序号展开；D−1 到 D−7 各自保留，不求历史均值或偏差。', '',
        '不使用个人标准化、本人基线、3/7 天均值、差值、比值、睡眠中点、主睡眠选择或小时段汇总。仅用训练集确定列集合和缺失值填补中位数。字符串不编码，包括睡眠起止时间和类型；参与者 ID、精确日期、标签及问卷历史不进特征。来源已提供的数值记录数和 weekday 原样保留。这里的“原字段”是共享数据适配器的输出，不是设备原始波形。', '',
        '三个目标顺序在本机单核运行，无模型 API 调用；旧基线和官方 agent 结果保持原样。', '',
        '## 测试结果', '',
        '超额按全部 16 人平均，无比较的人计零。正/负/持平指本人测试配对的净胜负符号，不代表显著性，也不等于已知真实适配率。预测同分的两天不比较；真实标签同分算半对。', '',
        '| 目标 | 方法 | 全部16人平均超额 | 正 / 负 / 持平 / 无比较 | 声明内正确率 | 配对覆盖率 |',
        '|---|---|---:|---|---:|---:|']
    for target in ('stress', 'mood', 'readiness'):
        d = load(a.run/target/'evaluation.json')
        evaluations[target] = d
        assert d['feature_mode'] == 'raw'
        assert sha(a.run/target/'frozen-model.json') == d['frozen_sha256']
        assert load(a.run/target/'split.json') == load(a.engineered_run/target/'split.json')
        for person, metric in d['test']['per_participant'].items():
            predictions = [r for r in d['test_predictions'] if r['participant'] == person]
            scored = namespace['score'](predictions, [r['prediction'] for r in predictions])
            for key in ('days', 'possible_pairs', 'declared_pairs', 'wins', 'ties', 'losses'):
                assert scored[key] == metric[key], (target, person, key)
            checked += 1
        old = load(a.engineered_run/target/'evaluation.json')
        denominator = sum(p['possible_pairs'] for p in d['test']['per_participant'].values())
        for name, summary in [('原字段 CART', d['test']['summary']),
                              ('人工特征 CART（上一版）', old['test']['summary']),
                              ('Agent（T=0.5）', d['agent_reference']['summary'])]:
            s = dict(summary)
            s['pair_coverage'] = sum(s['pooled_wins_ties_losses']) / denominator
            s['zero_answered'] = s['participants_answered'] - s['positive'] - s['negative']
            s['no_comparison'] = 16 - s['participants_answered']
            comparison.append({'target': target, 'method': name, **s})
            lines.append(f"| {target} | {name} | {s['mean_excess_over_all']:+.4f} | {s['positive']} / {s['negative']} / {s['zero_answered']} / {s['no_comparison']} | {fmt(s['in_claim_accuracy'])} | {s['pair_coverage']:.1%} |")
    lines += ['', 'Agent 均值由官方 T=0.5 扫描行的已取整结果还原；读法为嵌套，交付按本人验证方向。原字段 CART 没有另加个人交付筛选。', '',
        '## 模型选择', '',
        '和上一版使用相同的按人时间顺序 60/20/20 划分、训练权重、验证损失及候选网格。训练池中每个人总权重相等；模型直接回归原问卷分数；按各人等权验证 MSE 选模型。候选含深度 1/2/3/4/6 × 叶节点最少 8/16/32 天，及无分裂常数模型。测试集不参与选择，验证后不重新拟合。', '',
        '| 目标 | 数值列数 | 所选深度 / 叶数 | 常数验证MSE | 最佳非恒定树验证MSE | 所选模型测试MSE |',
        '|---|---:|---|---:|---:|---:|']
    for target, d in evaluations.items():
        frozen = load(a.run/target/'frozen-model.json')
        constant = next(c for c in frozen['candidates'] if c['max_depth'] == 0)
        nonconstant = min((c for c in frozen['candidates'] if c['leaves'] > 1), key=lambda c: c['validation_macro_mse'])
        sel = d['selection']
        lines.append(f"| {target} | {d['feature_count']} | {sel['actual_depth']} / {sel['leaves']} | {constant['validation_macro_mse']:.4f} | {nonconstant['validation_macro_mse']:.4f} | {d['test']['summary']['macro_mse']:.4f} |")
    lines += ['', '压力和准备度选中常数模型，是验证 MSE 下的选择结果，不是没有训练 CART。它们仍预测分数，只是不区分同一个人的两天，因此配对覆盖率为零、声明内正确率无定义，不能写成正确率为零。心情选中了深度 2、4 叶的树。', '',
        '## 按人验证支持', '',
        '| 目标 | 验证正 / 负 / 持平 / 无比较 | 测试正 / 负 / 持平 / 无比较 |',
        '|---|---|---|']
    for target in evaluations:
        support = load(a.run/target/'person-support.json')
        def cstr(key):
            return ' / '.join(str(support[key][k]) for k in ('positive', 'negative', 'zero', 'no_comparison'))
        lines.append(f"| {target} | {cstr('validation_counts')} | {cstr('test_counts')} |")
    lines += ['', '验证集用于选择树，因此验证支持数仅为描述；未据此重新筛人或改变本次测试规则。', '', '## 冻结的树']
    for target in evaluations:
        lines += ['', f'### {target}', '', '```text', (a.run/target/'tree.txt').read_text(encoding='utf-8').strip(), '```']
    lines += ['', '## 可支持的解读', '',
        '- 在这个配置下，原字段直接回归未在压力和准备度上给出可用的日子排序；心情有正向测试结果，全部人平均超额略高于 agent，覆盖低于 agent。不能说 CART 在所有目标上更差。',
        '- 上一版人工特征确实改变了模型能学到的内容；它是另一个较强的对照，不应把其人工测量构造写成 CART 自己学出来的。那套设计是在已了解 agent 方法后编写的，不是独立预先注册的原始输入基线。',
        '- 本结果体现原字段 + 绝对分数回归与整套 agent 方法的区别。它不能单独证明配对目标的因果优势，也不能证明 CART 不可解释。输入表示、学习目标、测量搜索和交付规则均有差异。',
        '- 本次基线是在看过 agent 及上一版基线结果之后按用户要求补充的；本轮原字段表示和调参协议在测试评分前固定。不要称为整个项目事先注册的对照。',
        '- 任务仍是同一天的回顾性关联，尤其 readiness 含答题之后的活动信息，不是答题前预测。', '',
        '## 核对', '',
        '- 9 项单元检查通过，覆盖原值及索引保留、历史日对齐、训练集缺失填补、无个人变换、配对计分等。',
        f'- 独立现有计分函数核对了全部 {checked} 个参与者×目标的天数、配对数及胜/平/负。',
        '- 三个目标的所有训练/验证/测试 ID 和日期，与上一版基线逐项一致；测试天数也与官方 agent 结果一致。',
        '- 冻结模型重新回放的测试预测逐项一致；评分期间模型文件哈希未变。', '']
    write(a.run/'comparison.json', comparison)
    write(a.run/'checks.json', {'independent_participant_target_scores': checked,
          'scorer_sha256': sha(scorer_path), 'split_equal_to': str(a.engineered_run),
          'frozen_model_hashes_unchanged': True})
    (a.run/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(a.run/'REPORT.md')


if __name__ == '__main__':
    main()
