"""Independent checks and a three-way report for an already frozen pairwise CART."""
import argparse
from collections import Counter
import json
from pathlib import Path

from cart_regression import sha, write


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fmt(value, spec='.3f'):
    return format(value, spec) if value is not None else '—'


def categories(per):
    result = Counter({'positive': 0, 'negative': 0, 'zero': 0, 'no_comparison': 0})
    for row in per.values():
        if not row['declared_pairs']:
            result['no_comparison'] += 1
        else:
            result['positive' if row['all_pair_excess'] > 0 else 'negative' if row['all_pair_excess'] < 0 else 'zero'] += 1
    return dict(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    args = ap.parse_args()
    results, comparison = {}, []
    checked_people = checked_pairs = 0
    lines = ['# 常规特征＋配对CART', '',
        '三个目标复用常规回归版已冻结的87列特征预处理和日子划分。没有重拟合个人标准化，也没有新增agent测量。改变的是学习任务：用同一人的两天学习谁更好，并按验证配对超额选择树和弃答门槛。', '',
        '## 测试对照', '',
        '超额按全部16人平均。正/负/持平来自个人测试净胜负，未宣称显著性或真实适配率。标签平局算半对；不声明的对子在全对比分母中保留。Agent为官方T=0.5、嵌套读法、本人方向交付。', '',
        '| 目标 | 方法 | 全部16人平均超额 | 正 / 负 / 持平 / 无比较 | 声明内正确率 | 配对覆盖率 |',
        '|---|---|---:|---|---:|---:|']
    for target in ('stress', 'mood', 'readiness'):
        directory = args.run/target
        d = load(directory/'evaluation.json')
        results[target] = d
        protocol = load(directory/'protocol.json')
        source = Path(protocol['source_run'])
        frozen = load(directory/'frozen-model.json')
        assert sha(directory/'frozen-model.json') == d['frozen_sha256']
        assert sha(source/'frozen-model.json') == protocol['source_model_sha256']
        assert frozen['encoder'] == load(source/'frozen-model.json')['encoder']
        split = load(directory/'split.json')
        assert split == load(source/'split.json')
        assert all(d['checks'].values())
        counts = {p: Counter() for p in split}
        day_ids = {p: {x['id'] for x in s['test']} for p, s in split.items()}
        seen = set()
        for row in d['test_pair_predictions']:
            p, a, b = row['participant'], row['a_id'], row['b_id']
            assert a in day_ids[p] and b in day_ids[p] and a != b
            key = (p, *sorted((a, b)))
            assert key not in seen
            seen.add(key)
            counts[p]['possible_pairs'] += 1
            decision = row['decision']
            if decision:
                counts[p]['declared_pairs'] += 1
                if row['label_a'] == row['label_b']:
                    counts[p]['ties'] += 1
                elif (decision > 0) == (row['label_a'] > row['label_b']):
                    counts[p]['wins'] += 1
                else:
                    counts[p]['losses'] += 1
            checked_pairs += 1
        for person, metric in d['test']['per_participant'].items():
            c = counts[person]
            for k in ('possible_pairs', 'declared_pairs', 'wins', 'ties', 'losses'):
                assert c[k] == metric[k], (target, person, k)
            assert metric['all_pair_excess'] == (c['wins']-c['losses'])/(2*c['possible_pairs'])
            checked_people += 1
        support = {'target': target, 'validation_counts': categories(d['validation']['per_participant']),
                   'test_counts': categories(d['test']['per_participant']),
                   'note': 'Signs of observed net pair excess, not significance. No person-level delivery filter was used.'}
        write(directory/'person-support.json', support)
        denom = sum(m['possible_pairs'] for m in d['test']['per_participant'].values())
        for method, original in [('常规特征＋CART回归', d['regression_reference']['summary']),
                                 ('同样特征＋配对CART', d['test']['summary']),
                                 ('Agent', d['agent_reference']['summary'])]:
            s = dict(original)
            s['pair_coverage'] = sum(s['pooled_wins_ties_losses'])/denom
            s['zero_answered'] = s['participants_answered'] - s['positive'] - s['negative']
            s['no_comparison'] = 16 - s['participants_answered']
            comparison.append({'target': target, 'method': method, **s})
            lines.append(f"| {target} | {method} | {s['mean_excess_over_all']:+.4f} | {s['positive']} / {s['negative']} / {s['zero_answered']} / {s['no_comparison']} | {fmt(s['in_claim_accuracy'])} | {s['pair_coverage']:.1%} |")
    lines += ['', 'Agent全部人平均超额从官方取整后的T扫描行还原。配对CART按对弃答，没有额外按人验证方向筛选。', '',
        '## 验证选择的模型', '',
        '| 目标 | 树深度 / 叶数 | 最小叶权重占比 | 弃答margin | 验证全人平均超额 | 有非平局训练对的人数 | 原始非平局训练对数 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for target, d in results.items():
        s = d['selection']
        counts = d['training_unordered_non_tied_pairs']
        lines.append(f"| {target} | {s['actual_depth']} / {s['leaves']} | {s['min_weight_fraction_leaf']:.1%} | {s['margin']:.1f} | {s['validation']['mean_excess_over_all']:+.4f} | {sum(n > 0 for n in counts.values())} | {sum(counts.values())} |")
    lines += ['',
        '## 精确做法', '',
        '1. 沿用按人时间先后60/20/20的天划分。训练、验证、测试各自在本分区内配对，不跨人、不跨分区。',
        '2. 训练只用问卷答案不同的对子，A分数大于B为1（A状态更好），反之为0。每对加入A/B、B/A两个顺序，每个有方向证据的人总权重为1。训练平局省略，验证和测试保留全部平局。',
        '3. 输入为A的87列、B的87列、A减B的87列，共261列。缺失填补及个人基线直接复用回归版训练期的冻结参数。',
        '4. 训练15棵gini分类树：深度1/2/3/4/6，叶节点最小权重比例1%/2%/4%。由于对子复用天数，不照搬“8/16/32个日样本”作为对子叶节点门槛。',
        '5. 用 s(A,B)=p树(A比B好)−p树(B比A好) 强制交换顺序时判断反向。仅当 |s| 大于margin时声明方向，其余弃答。margin候选为0/0.1/0.2/0.4，另有全部弃答候选。这个数不是人群后验T，也不是经过校准的可信概率。',
        '6. 按验证集全部参与者的平均全对比超额选择树和margin。并列时依次优先叶子少、深度小、叶权重下限大、margin大。测试前冻结，不合并训练和验证重拟合。',
        '7. 测试报告个人内全对比超额、正确率、覆盖率及每个人的净胜负。没有给CART增加agent的人群裁判或个人交付筛选。', '',
        '## 解释文件', '']
    for target, d in results.items():
        frozen = load(args.run/target/'frozen-model.json')
        tree = frozen['tree']
        used = sorted({frozen['pair_feature_names'][i] for i in tree.get('feature', []) if i >= 0})
        lines.append(f"- [{target} 树]({target}/tree.txt)：使用 " + ('、'.join(f'`{name}`' for name in used) if used else '全部弃答') + '。')
    lines += ['',
        '树文件是原始分类器；最终每一对的判断还要综合交换顺序后的输出。配对分类器可解释为比较条件，不保证所有日子形成无环的全局排名，也不等同于因果机制。', '',
        '## 如何用于论文', '',
        '- 回归CART和配对CART共享同一套每日特征、个人参照、参与者和天划分，可直接比较“预测分数”与“学习比较关系”的完整学习流程。',
        '- 两者改变了配对输入表示、训练损失、叶节点支持限制及验证选模目标，不能把差异全部归为单一损失函数的因果效应。',
        '- 配对CART和agent都在比较同一个人的日子；前者固定测量表，后者还进行测量与情景探索。这是整套方法的对照，不是证明每个agent部件单独有效。',
        '- 配对数不是独立样本量，不能用数万个对子当作数万个独立观测来算显著性。这里只报告描述性测试结果。',
        '- 所有目标只按预先写入本轮protocol.json的验证规则选一次；没有在测试上调方向、门槛或特征。整个项目此前已有探索结果，不能称为项目事前注册。',
        '- 数据是同一天的回顾性关联；readiness尤其包含答题后活动。', '',
        '## 检查', '',
        '- 17项检查通过，新增覆盖配对边界、相反顺序、个人等权、真实平局、弃答分母和冻结树回放。',
        f'- 对{checked_people}个人×目标、{checked_pairs}个测试对子逐条独立复算胜/平/负及超额，无跨人、跨分区或重复配对。',
        '- 编码器与上一版冻结参数完全相同，日子划分完全相同；模型文件哈希未变。',
        '- 冻结树手动遍历的预测与sklearn一致；交换顺序严格反向。',
        '- 本机每次只跑一个目标、一个CPU核，数值库单线程，零模型API调用。', '']
    write(args.run/'comparison.json', comparison)
    write(args.run/'checks.json', {'participant_target_sets': checked_people, 'test_pairs': checked_pairs,
                                  'independent_pair_counts_match': True, 'frozen_hashes_unchanged': True})
    (args.run/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print(args.run/'REPORT.md')


if __name__ == '__main__':
    main()
