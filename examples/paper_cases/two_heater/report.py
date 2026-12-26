"""Generate a bilingual audit record from the outputs of the current replay."""


def render_trace(model, tests, selection_gain, limit):
    mode, fig, tags, graph = (model[k] for k in ('input_mode', 'source', 'reading', 'graph'))
    source = {
        'cache': '留存的多模态标签 / Cached tags',
        'supplied': '另行提供的标签文件 / Supplied tags',
        'reader': '本次调用的外部读图程序 / External reader invoked for this run',
    }[mode['tags']]
    geometry = ('本次从图像检测 / Detected on the supplied page'
                if mode['geometry'] == 'image' else '留存的焊盘坐标 / Cached geometry')
    rows = ['# 双加热器建模与校准 | TCLab model audit', '',
            '## 1. 读图与配对 / Component mapping', '',
            '| 输入 / Input | 依据 / Evidence |',
            '|---|---|',
            f'| 标签 / Labels | {source} |',
            f'| 几何 / Geometry | {geometry} |',
            '| 从左到右 / Left to right | ' + ', '.join(tags['top_row_left_to_right'])
            + ' / ' + ', '.join(tags['lower_row_left_to_right']) + ' |',
            '| 最近测点 / Nearest sensor | ' + ' · '.join(
                f"{q} → {graph['pairs'][q]}" for q in tags['top_row_left_to_right']) + ' |',
            '| 两排节距 / Row pitches | ' + ' / '.join(f'{n:.3f}' for n in fig['pitch_px']) + ' px |',
            f"| 假设节距 2.54 mm / Assumed pitch 2.54 mm | {graph['mm_per_pixel']:.3f} mm/px |",
            f"| 加热器中心距 / Heater spacing | {graph['spacing_mm']:.2f} mm |", '',
            '间距在预设的 25 mm 范围内，程序将相互换热列为候选路径。换热强度需要用测温数据估计。',
            'A spacing within 25 mm makes heat exchange a candidate. Its strength must be estimated from temperature records.', '',
            '## 2. 选择结构并校准 / Structure selection and calibration', '',
            '在前 420 行拟合，随后连续预测 179 行。误差单位为 °C。',
            'Fit rows 1–420 and predict rows 421–599 without a reset. All RMSE values are in °C.', '',
            '| 模型 / Model | T1 RMSE | T2 RMSE | 合并 / Pooled RMSE |',
            '|---|---:|---:|---:|']
    names = ['独立散热 / Independent', '相互换热 / Coupled']
    losses = []
    for name, candidate in zip(names, model['candidates']):
        val = candidate['validation']
        t1, t2 = val['rmse_C']
        losses.append(val['pooled_C'])
        rows.append(f"| {name} | {t1:.3f} | {t2:.3f} | {val['pooled_C']:.3f} |")
    gain = f'{100*(1-losses[1]/losses[0]):.1f}%'
    threshold = f'{100*selection_gain:g}%'
    rows.extend(['', f'采用换热模型的条件是合并误差降幅超过 {threshold}。本次降幅为 {gain}。',
                 f'Coupling requires a reduction greater than {threshold}. Measured reduction was {gain}.', '',
                 f"**选定结构 / Selected model**   {names[model['selected']]}", '',
                 '用全部 599 行重新拟合，随后固定参数。增益按每个加热指令百分点计。',
                 'Refit on all 599 rows and freeze parameters. Gains are per percentage point of heater input.', '',
                 '| 参数 / Parameter | 估计值 / Estimate | 单位 / Unit |',
                 '|---|---:|---|'])
    units = [('Q1 增益 / Gain 1', 'mW/%'), ('Q2 增益 / Gain 2', 'mW/%'),
             ('传感器滞后 / Sensor lag', 's'), ('换热系数 / Exchange coefficient', 'W/(m² K)')]
    for (name, unit), value in zip(units, model['locked_parameters']):
        rows.append(f'| {name} | {value:.3f} | {unit} |')
    rows.extend(['', '## 3. 独立记录检验 / Independent replays', '',
                 f'首行温度仅用于初始化。任一路 RMSE 超过该路计分段实测极差的 {limit:g}% 时，暂缓迁移。',
                 f'Only the first temperatures initialise the simulation. Withhold transfer if either RMSE exceeds {limit:g}% of the observed range on that channel over scored rows.', '',
                 '| 记录 / Record | 行数 / Scored | T1 RMSE (°C) | T1 % | T2 RMSE (°C) | T2 % |',
                 '|---|---:|---:|---:|---:|---:|'])

    def score_row(label, data):
        t1, t2 = data['rmse_C']
        r1, r2 = data['range_pct']
        return f"| {label} | {data['n']} | {t1:.2f} | {r1:.2f}% | {t2:.2f} | {r2:.2f}% |"

    records = [('APMonitor', 'hold'), ('Notre Dame', 'transfer')]
    for label, key in records:
        rows.append(score_row(label+' 名义 / Nominal',tests[key]['nominal']))
        rows.append(score_row(label+' 固定 / Frozen',tests[key]['locked']))
    rows.append('')
    for label, key in records:
        rows.append(f"- {label} · {tests[key]['decision']}")
    if 'retrospective' in tests:
        diag = tests['retrospective']
        rows.extend(['', '## 4. 跨实验室偏差诊断 / Transfer diagnostic', '',
                     '第二路加热指令一直为零，数据无法辨识第二路增益。仅用前 151 行重估第一路增益，固定其余参数。两组预测均在随后 750 行上计分。',
                     'Q2 stayed off, so its gain is unidentifiable. Refit only the first gain on rows 1–151. Score both predictions on rows 152–901.', '',
                     f"**第一路增益 / Refit gain 1**   {diag['changed_gain1_mW_pct']:.3f} mW/%", '',
                     '| 模型 / Model | 行数 / Scored | T1 RMSE (°C) | T1 % | T2 RMSE (°C) | T2 % |',
                     '|---|---:|---:|---:|---:|---:|',
                     score_row('固定 / Frozen',diag['same_tail_locked']),
                     score_row('重估 / Refit',diag['same_tail_updated']), '',
                     f"**事后检验 / Retrospective check**   {diag['decision']}", '',
                     '保留原始跨实验室检验结果。下一步需要第二路加热量独立变化、同步记录两路指令和两路温度的数据，再留出一次完整实验检验新模型。',
                     'The original transfer result stands. Seek a record with independent variation in Q2, both commands and synchronised temperature readings. Reserve another complete run for testing.'])
    rows.extend(['', '本记录仅检验已知指令下的温度预测。新控制策略仍需单独进行闭环评测。',
                 'This audit tests prediction under logged commands. New policies require separate closed-loop evaluation.'])
    return '\n'.join(rows)+'\n'
