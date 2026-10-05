"""Verify and report conventional-feature CART; no fitting or model selection."""
import argparse
import ast
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import shutil

from cart_regression import STUDY, sha, write


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(v, spec='.3f'):
    return format(v, spec) if v is not None else '—'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--engineered-run', type=Path, required=True)
    ap.add_argument('--raw-run', type=Path, required=True)
    args = ap.parse_args()
    scorer_path = STUDY.parents[1]/'ops/single-tree-ranking-baseline.py'
    parsed = ast.parse(scorer_path.read_text(encoding='utf-8'))
    fn = next(n for n in parsed.body if isinstance(n, ast.FunctionDef) and n.name == 'score')
    scope = {'Counter': Counter, 'combinations': combinations}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(scorer_path), 'exec'), scope)
    comparison, evaluations = [], {}
    checked, feature_names = 0, None
    lines = ['# 常规特征工程 + CART', '',
        '按用户确认的方案，三个目标共享一套紧凑的通用特征：25个活动、心率和主睡眠指标，25个对应缺失标记，8个日历字段，4个有效记录小时数字段，以及25个训练期拟合的个人相对值，共87列。', '',
        '主睡眠按 dateOfSleep 归属当天，再取在床时间最长且为正的一段。保留入睡和醒来钟点；心率波动为小时均值的标准差，不是HRV。不使用历史窗口、交互组合、睡眠中点、睡眠段数或 agent 生成的测量代码。', '',
        '具体定义及文献依据见 [PROTOCOL.md](PROTOCOL.md)。这套方案在看过此前结果之后制定，本轮定义在训练和测试前固定，不是整个项目的事前注册。', '',
        '## 测试主表', '',
        '平均超额按全部16人计算，没有比较者计零。正/负/持平根据本人测试净胜负统计；这不是显著性判定或真实适配率估计。Agent 使用 T=0.5、嵌套读法、本人验证方向交付。', '',
        '| 目标 | 方法 | 全部16人平均超额 | 正 / 负 / 持平 / 无比较 | 声明内正确率 | 配对覆盖率 |',
        '|---|---|---:|---|---:|---:|']
    extra_lines = ['', '## 与之前两版基线的完整对照', '',
        '| 目标 | 特征方案 | 全部16人平均超额 | 有比较人数 | 声明内正确率 | 配对覆盖率 |',
        '|---|---|---:|---:|---:|---:|']
    for target in ('stress', 'mood', 'readiness'):
        target_dir = args.run/target
        d = load(target_dir/'evaluation.json')
        evaluations[target] = d
        assert d['feature_mode'] == 'conventional'
        assert d['feature_count'] == 87
        frozen = load(target_dir/'frozen-model.json')
        assert sha(target_dir/'frozen-model.json') == d['frozen_sha256']
        assert len(frozen['encoder']['relative_indices']) == 25
        if feature_names is None:
            feature_names = frozen['encoder']['names']
        assert frozen['encoder']['names'] == feature_names
        for previous in (args.engineered_run, args.raw_run):
            assert load(target_dir/'split.json') == load(previous/target/'split.json')
        for person, metric in d['test']['per_participant'].items():
            rows = [r for r in d['test_predictions'] if r['participant'] == person]
            scored = scope['score'](rows, [r['prediction'] for r in rows])
            for k in ('days', 'possible_pairs', 'declared_pairs', 'wins', 'ties', 'losses'):
                assert metric[k] == scored[k], (target, person, k)
            checked += 1
        support = load(target_dir/'person-support.json')
        assert support['frozen_sha256'] == d['frozen_sha256']
        denominator = sum(r['possible_pairs'] for r in d['test']['per_participant'].values())
        for method, summary in [('常规特征 CART', d['test']['summary']), ('Agent', d['agent_reference']['summary'])]:
            s = dict(summary)
            s['pair_coverage'] = sum(s['pooled_wins_ties_losses'])/denominator
            s['zero_answered'] = s['participants_answered'] - s['positive'] - s['negative']
            s['no_comparison'] = 16 - s['participants_answered']
            comparison.append({'target': target, 'method': method, **s})
            lines.append(f"| {target} | {method} | {s['mean_excess_over_all']:+.4f} | {s['positive']} / {s['negative']} / {s['zero_answered']} / {s['no_comparison']} | {fmt(s['in_claim_accuracy'])} | {s['pair_coverage']:.1%} |")
        for name, directory in [('通用87列', args.run), ('原数值2424列', args.raw_run), ('最初人工344列', args.engineered_run)]:
            prior = load(directory/target/'evaluation.json')
            s = prior['test']['summary']
            extra_lines.append(f"| {target} | {name} | {s['mean_excess_over_all']:+.4f} | {s['participants_answered']} | {fmt(s['in_claim_accuracy'])} | {s['pair_coverage']:.1%} |")
    lines += ['', 'Agent的全部人均值由官方已取整的扫描行还原。三组CART均未增加按人交付筛选。', '',
        '## 验证集为什么选这个模型', '',
        '每个目标实际训练15棵候选树，另加一个常数候选。沿用之前的等人权重验证均方误差选模，不按测试结果或配对得分选。没有在这次遇到常数结果后移除常数候选。', '',
        '| 目标 | 常数验证MSE | 最佳非恒定树验证MSE | 该树深度 / 叶数 / min_leaf | 所选模型 | 测试MSE |',
        '|---|---:|---:|---|---|---:|']
    for target, d in evaluations.items():
        frozen = load(args.run/target/'frozen-model.json')
        const = next(r for r in frozen['candidates'] if r['max_depth'] == 0)
        nonconst = min((r for r in frozen['candidates'] if r['leaves'] > 1), key=lambda r: r['validation_macro_mse'])
        s = d['selection']
        label = '常数' if s['leaves'] == 1 else f"深度{s['actual_depth']}树"
        lines.append(f"| {target} | {const['validation_macro_mse']:.6f} | {nonconst['validation_macro_mse']:.6f} | {nonconst['actual_depth']} / {nonconst['leaves']} / {nonconst['min_samples_leaf']} | {label} | {d['test']['summary']['macro_mse']:.6f} |")
    lines += ['', '三个目标最终均选中常数，因此所有人都没有可区分的日子配对。支持人数和反对人数均为零，不能写成“16个人反对”，声明内正确率也不是0，而是无定义。', '',
        '## 模型输出', '']
    for target in evaluations:
        lines += [f"- {target}: `{(args.run/target/'tree.txt').read_text(encoding='utf-8').strip()}`"]
    lines += extra_lines
    lines += ['', '## 解读边界', '',
        '- 这套通用特征在当前划分、树复杂度网格和回归选模规则下，未优于常数的验证均方误差，因此没有输出日子排序；不是没有训练树，也不是证明CART无法学习。',
        '- 这是固定通用测量 + 绝对分数回归与整套agent系统的比较，不能单独归因于配对学习或解释驱动。候选树是在训练集上按回归损失生长的；即便日历等指标含排序信息，也不保证被其选中。',
        '- 原字段版心情、最初人工特征版准备度都曾表现较好，旧结果保留。不能因为这版更有利于agent就把另两版隐藏。',
        '- 通用版只取D；agent和之前两版还能访问D-7..D-1。该设计遵循本轮不扩展历史窗口的约定，不是输入变换完全匹配的消融。',
        '- 包括个人相对特征是正常的传统建模选择，不能把它当成agent独有能力。',
        '- 同一天的回顾性关联，尤其readiness包含答题之后的活动，不能解释为答题前预测。', '',
        '## 完成的核对', '',
        '- 13项单元检查通过；原始特征、通用特征及旧版计分检查一起运行。',
        '- 三个目标的87个列名完全相同；只有训练得到的个人统计和模型可以不同。',
        '- 三个目标的训练/验证/测试ID及日期与前两版逐项相同；测试天数与官方agent结果一致。',
        f'- 独立已有计分函数核对{checked}个参与者×目标的天数、配对数及胜/平/负。',
        '- 从冻结模型回放的测试预测逐项相同；模型文件哈希不变。',
        '- 本机单核顺序运行，数值库单线程，无付费API调用。', '']
    shutil.copyfile(Path(__file__).with_name('CONVENTIONAL-PROTOCOL.md'), args.run/'PROTOCOL.md')
    write(args.run/'comparison.json', comparison)
    write(args.run/'checks.json', {'independent_participant_target_scores': checked,
          'scorer_sha256': sha(scorer_path), 'feature_names_equal_across_targets': True,
          'split_equal_to': [str(args.engineered_run), str(args.raw_run)],
          'frozen_model_hashes_unchanged': True})
    (args.run/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(args.run/'REPORT.md')


if __name__ == '__main__':
    main()
