# SPDX-FileCopyrightText: 2026 Kairui Feng
# SPDX-License-Identifier: LicenseRef-Physical-Gym-Academic-1.0
"""The tables of the paper in English and Chinese, both from the one JSON summary that ``recompute`` writes.

    python -m physical_gym.leaderboard.tables PAPER_RESULTS.json      # the two files again from an existing summary

One table of scores and one of steps per environment, every number once. No number is computed here: what is missing in the summary is missing in the table.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import design, protocol as P, searches

LANGUAGES = ("en", "zh")
T = {
    "title": ("Results", "成绩表"),
    "practice": ("Development instances: not official results.", "开发集成绩，不是正式结果。"),
    "score": ("Scores at {b} plant steps", "成绩：装置步数上限 {b}"),
    "instances": ("{n} episodes per policy, {s} training seeds for methods that learn; a controller without training is played as often, with other random numbers of its own, and counts as one policy. Evaluation set `{h}`.", "每个策略 {n} 局，会学习的方法 {s} 颗训练种子；不训练的控制器也打同样多遍，只换它自己的随机数，仍算一个策略。评测集 `{h}`。"),
    "cols": (("Order", "Method", "Return [95% CI]", "Minus {o} [95% CI]", "Median of seeds", "Lowest to highest seed", "Episodes with a violation", "Seeds above the violation limit", "Worst 5%", "Seeds that finish fewer than half of the episodes"),
             ("次序", "方法", "回报 [95% 区间]", "与{o}之差 [95% 区间]", "各种子中位数", "最低到最高的种子", "有违规的回合", "违规超上限的种子", "最差 5%", "多数回合没完成任务的种子")),
    "lasted": ("How long the plasma was held", "等离子体撑了多久"),
    "lasted_note": ("For the reader, no part of the ranking. Over all episodes of all seeds. An episode ends early when the plasma is lost.", "给读者看，不参与排名。按全部种子的全部回合统计；丢掉等离子体，回合就提前结束。"),
    "lasted_cols": (("Method", "Median time held, steps of {h}", "Episodes that never lost the plasma"), ("方法", "撑住的时间（中位），一局 {h} 步", "全程没丢的局")),
    "post": ("Violations and their error, an analysis after the fact", "违规率和它的误差（事后分析）"),
    "post_note": ("Decides nothing: † follows from the observed share alone, without a tolerance. The limit is the share of the version of the rule that violates least, {a}. The last column says whether the row "
                  "would keep to it if the error of both shares were allowed for: yes unless the 95% interval of the paired difference lies above zero.",
                  "不参与判定：† 只看观察到的比例，没有容差。上限是违规最少的那版规则的比例，这里是：{a}。最后一列说的是，若计入两边的统计误差是否合格：配对差的 95% 区间整个在零以上才算不合格。"),
    "post_cols": (("Method", "Episodes with a violation [95% CI]", "Minus the limit, percentage points [95% CI]", "Within the limit as registered", "Within the limit if error were allowed for"),
                  ("方法", "有违规的回合 [95% 区间]", "减去上限，百分点 [95% 区间]", "按登记的规则合格", "若计入统计误差是否合格")),
    "yes": ("yes", "是"),
    "no": ("no", "否"),
    "missing": ("a rule is missing", "缺规则"),
    "steps": ("Steps behind each score", "每个成绩背后的步数"),
    "steps_cols": (("Method", "Plant: training", "Plant: tuning", "Plant: controller underneath", "Plant: state filter", "Twin: training", "Twin: tuning", "Learned model: training"),
                   ("方法", "装置：训练", "装置：调参", "装置：底层控制器", "装置：状态估计", "孪生：训练", "孪生：调参", "学到的模型：训练")),
    "cost_cols": (("Method", "Plant: search", "Confirmation", "Training", "Plant total", "Controller underneath", "State filter",
                   "Twin: search", "Confirmation", "Training", "Twin total", "Learned model: training"),
                  ("方法", "装置：搜索", "复核", "训练", "装置合计", "底层控制器", "状态估计", "孪生：搜索", "复核", "训练", "孪生合计", "学到的模型：训练")),
    "unrecorded": ("not recorded", "没记录"),
    "no_steps": ("{n} trainings have no record of their steps.", "另有 {n} 次训练没有步数记录。"),
    "development": ("Plant steps used in the development and counted in no row: {n}. {note}", "开发中另用、不计入各行的装置步数：{n}。{note}"),
    "same_policy": ("Several seeds ended in exactly the same policy, so they are fewer independent trainings than their number: {x}.", "若干颗种子得到同一个策略，独立训练的次数少于种子数：{x}。"),
    "same_one": ("{m}, seeds {g}: {why}", "{m}，种子 {g}：{why}"),
    "uncounted": ("Number of training runs of the search not recorded: {x}.", "搜索里训练了多少次，次数不详：{x}。"),
    "seeds": ("Mean return of every trained policy", "每颗训练种子的平均回报"),
    "seed": ("Seed", "种子"),
    "method": ("Method", "方法"),
    "reference": ("Reference that knows the true state, not ranked", "知道真实状态的参照，不排名"),
    "broke": ("{r}, episodes with a violation {v}%. ", "{r}，有违规的回合 {v}%。"),
    "shown": ("Shown for the reader, not ranked", "给读者看的行，不排名"),
    "variants": ("Variants, not ranked", "备选设置，不排名"),
    "long": ("Long runs, not ranked", "长跑，不排名"),
    "finished": ("{a} of {b} seeds finished", "{b} 颗种子跑完 {a} 颗"),
    "plant": ("{n} plant steps", "装置 {n} 步"),
    "twin": ("{n} twin steps", "孪生 {n} 步"),
    "later": ("Rows still being scored, for the next version", "还在打、下一版补的行"),
    "scored_later": ("Scored after the other rows, with the same program, instances and card model: {x}.", "晚于其余各行打分，程序、考试局和显卡型号相同：{x}。"),
    "not_run": ("Not run", "未跑"),
    "undeclared": ("not declared", "未申报"),
    "of": ("{a} of {b}", "{a}/{b}"),
    "to": ("{a} to {b}", "{a} 到 {b}"),
    "none": ("No result yet.", "还没有成绩。"),
    "warn": ("† More episodes with a violation than the version of the rule that violates least; cannot take the first place.", "† 有违规的回合比违规最少的那版规则还多，不能列第一。"),
    "over": ("‡ The tuning may have exceeded the limits or departed from the published rule: {x}.", "‡ 调参可能超限或偏离了公布的规则：{x}。"),
    "stricter": ("‡ counts what a method was tried with itself. Ranges taken from scores of other methods or of earlier versions of an environment do not add to that count and are listed under \"How the settings were found\". Read more strictly, with any score outside the list counted, these rows would be marked as well: {x}. That they carry no mark follows from this way of counting.",
                 "‡ 只数方法自己试过多少。搜索范围若参考过其他方法或旧版环境的成绩，不计入次数，列在“设置是怎么找到的”一表里。若按更严的读法，参考过名单外任何成绩都算，下面这些行也要带 ‡：{x}。它们现在不带，是计数口径决定的。"),
    "why_old": ("{n} runs on earlier versions", "旧版上 {n} 次"),
    "why_drew": ("ranges drew on {x}", "范围参考过{x}"),
    "why_left": ("{s} settings, {n} runs not counted: {x}", "{s} 组 {n} 次没有计入：{x}"),
    "about": ("about {n} (estimate)", "约 {n}（估）"),
    "ran_on": ("The whole search of these rows ran on the version of the environment before this one, {v}; only the final training and the scores are on this one: {x}.", "这几行的整份名单是在上一版环境 {v} 上搜的，只有最终训练和打分在这一版上：{x}。"),
    "left_out": ("Runs with settings of the search that were made for another purpose and are in none of the counts: {x}.", "用了搜索里的设置、但另有用途的训练，没有计入任何次数：{x}。"),
    "found": ("How the settings were found", "设置是怎么找到的"),
    "old_steps": ("Plant steps on earlier versions", "更早版本上用的装置步数"),
    "shared": ("The same trials can stand behind several rows, so these numbers must not be added up.", "同一批试验可能用于多行，因此这些数字不能相加。"),
    "estimate": ("about {n}", "约 {n}"),
    "range_steps": (" ({n} plant steps)", "（装置 {n} 步）"),
    "settings": ("Each method may try at most {n} different settings. Each training counts as a run, even when a setting is repeated.",
                 "每种方法最多可试 {n} 组不同的设置。相同的设置只算一组，每次训练都计入次数。"),
    "found_cols": (("Method", "Settings in the list", "Training runs", "All settings tried", "All training runs", "Runs on earlier versions", "The ranges drew on", "Beyond the published rule"),
                   ("方法", "名单里的组数", "训练次数", "全部试过的组数", "全部训练次数", "另在旧版环境上的次数", "搜索范围参考过什么", "规则之外的选择")),
    "unknown": ("not known", "次数不详"),
    "least": ("at least {n}", "至少 {n}"),
    "nothing": ("nothing", "无"),
    "bold": ("Bold marks all eligible methods with the highest mean and those whose paired 95% interval against the first registered among them contains zero. "
             "It does not show that they are equal, and a method with a wide interval gets it more easily. The differences to the fixed opponent carry the comparison.",
             "粗体标出违规不超上限且平均回报最高的所有参赛方法，以及与其中最先登记的方法配对差的 95% 区间含零的参赛方法。这不说明它们一样好，区间宽的方法更容易得到粗体。比较以与固定对手的差为准。"),
    "before": ("§ Settings were searched before the repairs of the code review and not searched again; the final training is on the repaired code.", "§ 设置是代码审查修复之前搜的，之后没有重搜；最终训练用修复后的代码。"),
    "model": ("¶ The plant's tables, gradients, true parameters or true states guided the choice of a component or setting, or the method builds on such a controller. "
              "(¶) Those values guided only the search range. The choice within it was independent of them. Neither mark changes the fixed opponent, the violation limit or eligibility.",
              "¶ 方法的某个部分或参数是依据装置的表、梯度、真实参数或真实状态选定的，或者方法建立在这样的控制器上。"
              "(¶) 只有搜索范围参考了这些真值，范围内的选择与它们无关。两个记号都不改变固定对手、违规上限或参赛资格。"),
    "all_marked": ("Every rule of this environment carries a mark.", "这个环境没有哪条规则完全不带记号。"),
    "rules": ("Against each version of the rule", "和每一版规则比"),
    "rules_note": ("Paired differences on the same instances, method minus rule, with 95% intervals. Violations: difference of the share of episodes, in percentage points. A win over \"the rule\" needs the return of all versions the protocol names and no more violations than the one that violates least. "
                   "Here the highest return is that of: {a}; the fewest violations are those of: {b}.",
                   "同一批实例上的配对差（方法减规则）和 95% 区间。违规是回合占比之差，单位百分点。说“赢过规则”，回报要高过协议列出的每一版，违规不多于违规最少的那版。这里回报最高的是：{a}；违规最少的是：{b}。"),
    "alike": ("The strongest version that did not use the model of the plant: {a}. This comparison is reported beside the others and decides nothing.", "没用过装置模型的规则里最强的一版：{a}。这项比较只是并列报告，不影响判定。"),
    "rules_cols": (("Method", "Return minus {o}", "Violations minus {o}"), ("方法", "回报减{o}", "违规减{o}")),
    "edge": ("Chosen value at the edge of the search: {x}.", "选中的值在搜索范围的边上：{x}。"),
    "compiler": ("Trained without deterministic compilation: {x}.", "训练时没开确定性编译：{x}。"),
    "steps_note": ("Steps of one training seed for training, of the whole search for tuning, failed searches included. Plant and twin are counted apart.", "训练是一颗种子的步数；调参是整个搜索的步数，失败的搜索也算。装置和孪生分开计。"),
    "cost_note": ("Each total adds the whole search, including failed runs, confirmation and training for one seed. Plant and twin steps are counted separately.",
                  "合计包括整个搜索（含失败的训练）、复核和一颗种子的训练。装置和孪生分开计。"),
    "order": ("The column Order sorts by mean return and is no ranking: rows with † do not take part in the ranking. These tables hold the methods that read the raw sensors, at the main budget; reconstructed states and other budgets are in the complete tables.",
              "“次序”只是按平均回报从高到低排，不是名次：带 † 的不参与排名。这里只列直接读传感器的方法和主预算；用重建状态的和其他预算的在完整表里。"),
}
NOTES = {      # below the heading of a table: English, Chinese
    "loon-balloon-v2": ("Input of the neural policies: all learners of this table used the same 170 numbers (`learner_view`). They leave out the wind that the balloon measures at its own height (`wind`) and the horizontal wind gradients (`column_gradient`), and they give the wind across the direction to the station without its sign. The rules and the planners read the complete observation.",
        "神经网络策略的输入：本表所有学习方法都用同样的 170 个数（`learner_view`）。其中没有气球在自身高度测到的风（`wind`），没有水平风梯度（`column_gradient`），相对站点方向的侧风只有大小，没有方向。规则和规划器读的是完整观测。"),
    "tokamak-v2": ("The training setting `price` subtracts its value once for every step and every limit that is broken: a lost plasma costs `price` once, not `price` times the charge for the remaining steps.",
        "训练设置 `price` 的含义：每一步每违反一项限制，扣一次 `price`。丢掉等离子体只扣一次 `price`，不会乘上剩余步数的扣分。"),
    "rocket-landing-v1": ("Input of the neural policies: of the balloon sounding they see the wind at the present height only (`learner_view`). The rule uses the whole profile to predict the way down. Episodes with a violation: the gimbal angle counts as asked for, before it is cut at its limit.",
        "神经网络策略的输入：探空风只给当前高度的值（`learner_view`）。规则用整条廓线预测后面的下降过程。违规回合：万向节按指令角度计，执行前会裁到限值。"),
    "adaptive-optics-v1": ("Episodes with a violation: the stroke of an electrode counts as asked for, before it is cut at its limit.",
        "违规回合：电极行程按指令值计，执行前会裁到限值。"),
}
LIMITS = {"tokamak-v2": ("Losing the plasma at once (-40,331) scores slightly more than random actions (-40,441), because random actions hold it a little longer and pay for that time. A policy at the start of its training is therefore not told that holding on longer is better. "
                         "This may be one reason why model-free methods find this task hard, but perhaps not the only one: recurrent PPO and PPO in the randomised twin lost the plasma in 98% and 79% of the development episodes. "
                         "The price on violations that was part of their search does not help here: it is subtracted once when the plasma is lost, not for every step that remains. So a return in this table does not say how long a policy held the plasma; see the table below.",
                         "立刻丢掉等离子体的回报（−40,331）比随机动作（−40,441）略高：随机动作多撑了一会儿，也多付了这段时间的代价。所以训练初期的策略得不到“多撑一会儿更好”的信号。这可能是无模型方法在这里难学的原因之一，但未必是唯一原因：带记忆的 PPO 和随机化孪生里的 PPO 在开发集上有 98% 和 79% 的局丢失。训练时给违规定的价帮不上忙：丢掉等离子体时只扣一次，不按剩余步数扣。所以本表的回报不说明撑了多久，撑住的时间见下表。")}
"""Known limits of an environment that bear on its table."""
ENVS = {"battery-fastcharge-v1": "电池快充", "loon-balloon-v2": "平流层气球", "rocket-landing-v1": "火箭着陆", "adaptive-optics-v1": "自适应光学，60 电极整镜",
        "adaptive-optics-modal14-v1": "自适应光学，14 个模态", "tokamak-v2": "托卡马克位形控制", "tokamak-lsn-v2": "托卡马克位形控制，偏滤器位形"}
MARKS = {"a": "超过 {settings} 组不同设置", "b": "超过 {runs} 次训练", "c": "试过规则之外的选择，或名单是看过同一方法名单外的成绩之后才定的", "d": "装置步数可能超限，或单次训练长度超过允许值", "e": "叠在或起步于一个调参超出规则的控制器"}
SOURCES = {"own_earlier_trials": "本方法早先试跑", "other_methods": "其他方法的开发成绩", "earlier_version": "旧版环境", "unknown": "来历不明的设定"}
SHOWN = {"rule_within_limit": "让读者看到一条守住限值的规则是什么水平。因复选数据而加，不改任何选择。"}
BASES = {"rule": "规则", "twin_rule": "只在孪生上调的规则", "rule_over_cap": "超限调参的规则", "twin_mpc": "孪生 MPC", "lqg": "LQG"}
NAMES = {"rule_within_limit": "36 组以内、守同一违规上限的规则", "random": "随机动作", "idle": "不动作", "rule": "调好的规则", "rule_twin": "只在孪生上调的规则", "rule_cem": "规则，调参组数超限", "rule_twin_cem": "只在孪生上调的规则，组数超限",
         "rule_over_cap": "规则，超限调参", "rule_more_tuning": "规则，超限调参", "rule_twin_over_cap": "只在孪生上调的规则，超限调参", "rule_taper_over_cap": "渐降充电规则，超限调参",
         "integrator": "带泄漏的积分器", "rule_forecast_only": "只看公开预报的规则，单独调参", "station_seeker": "已发表的定点规则，调过参", "twin_mpc": "孪生 MPC", "twin_mpc_cautious": "孪生 MPC，留安全余量",
         "lqg": "LQG", "wiener": "固定维纳预测", "ilqr": "iLQR", "grad_mpc": "梯度 MPC，孪生中规划", "cem": "iCEM，孪生中规划", "mppi": "MPPI，孪生中规划", "sysid_mpc": "校准孪生后的 MPC",
         "ppo": "PPO", "ppo_recurrent": "循环网络 PPO", "sac": "SAC", "td3": "TD3", "dqn": "DQN", "pqn": "PQN", "mbpo": "MBPO", "pets": "PETS", "tdmpc2": "TD-MPC2", "dreamer": "DreamerV3（小号）",
         "ppo_dr": "随机化孪生里的 PPO", "shac": "孪生里的 SHAC", "residual": "残差 TD3", "twin_residual": "孪生里学的 PPO 修正，再用装置数据校正", "oracle_mpc": "知道真实状态和参数的 MPC",
         "oracle": "知道真电芯，逐只最优充电曲线"}

REASONS = {"repaired, not yet measured": "修复待测", "not finished": "未跑完", "search not finished": "搜索未跑完", "scored later: its training was not finished when the list was closed": "以后补打：封名单时训练还没跑完", "not tuned for this version, no compute time was spent on it": "本版没有调参，没有投入机时",
           "not connected: no program of this method exists for this environment": "没有接入：这个环境上还没有这个方法的程序",
           "not tuned: no compute was spent on this combination": "没有调参：这个组合没有投入机时",
           "not tuned: no compute was spent on this combination; its base controller solves a planning problem at every training step": "没有调参：底层控制器每个训练步都要解一次规划，这个组合没有投入机时",
           "not tuned for this version: its base controller solves a planning problem at every training step": "本版没有调参：底层控制器每个训练步都要解一次规划",
           "not finished: a correction pushes electrodes that the MPC holds at the limit of their stroke beyond it, so every episode counted as a violation; the wrapper now keeps the sum within the stroke, and the search has not been repeated":
               "没跑完：修正量会把 MPC 已推到行程上限的电极再往外推，每个回合都算违规；包装层现在把总量限制在行程内，还没有重新搜索",
           "not tuned: on this environment the same method was tuned as a correction of the LQG controller (shac_on_lqg)": "没有调参：这个环境上，同一方法改为修正 LQG（shac_on_lqg）",
           "not run: there is no program that calibrates the twin of this environment from plant data": "没做：这个环境还没有用装置数据校准孪生的程序",
           "not run: the general sampling planners are not connected to this environment, whose estimator does not yet offer samples of the full twin state; not tried": "没做：通用的采样规划器没有接入，这个环境的状态估计还给不出完整孪生状态的样本；没有试过",
           "not run: plant and twin draw their turbulence independently, so the difference between their readings, which this method learns, would be almost entirely turbulence; this is an argument, it was not tried":
               "没做：装置和孪生的湍流各抽各的，这个方法要学的读数差几乎全是湍流；这是推断，没有试过",
           "not run: on the development flights the rule tuned beyond the limit scores the same as the rule (32.91 against 32.81), so a correction of it was not trained":
               "没做：开发集上，超限调参的规则和规则得分相同（32.91 对 32.81），所以没有训练叠在它上面的修正",
           "Planning the bare coil voltages lost the plasma in both settings tried on short episodes; no search was made.": "直接规划线圈电压，在短回合上试的两组设置都丢了等离子体，没有再搜索。",
           "The best operation rides on the plating limit; a linear controller around a reference does not fit the task. Not run.": "没做：最优充电贴着析锂极限走，围绕参考轨迹的线性控制器不适合这个任务。"}


LATER_NAMES = {"+searched_at_length": ("settings searched at this length", "设置在这个长度上重新搜索"), "+falling_rate_2b": ("2 billion steps, learning rate falling to 0", "20 亿步，学习率降到 0"),
               "+falling_rate": ("learning rate falling to 1/16", "学习率降到 1/16"), "+all_seeds": ("with the seeds that had not finished at first", "补上当时没跑完的种子")}


def zh_name(method: str, label: str) -> str:
    """The Chinese name follows from the id; an unknown one keeps its English label."""
    if "+best_of_" in method:
        stem, _, n = method.partition("+best_of_")
        return f"{zh_name(stem, label)}，试过的 {n} 组里最好的"
    for end, (_, what) in LATER_NAMES.items():
        if method.endswith(end):
            return f"{zh_name(method.removesuffix(end), label)}，{what}"
    if method in NAMES:
        return NAMES[method] + ("，叠在规则上" if method == "residual" else "，400 万孪生步" if method in ("shac", "ppo_dr") else "")
    for end, where in (("_in_pinn", "物理约束网络"), ("_in_twin", "孪生")):
        stem, _, base = method.removesuffix(end).partition("_on_")
        if method.endswith(end) and stem in NAMES and (not base or base in BASES):
            return f"{NAMES[stem].split('，')[0].replace('孪生里的 ', '')}，在{where}里{'规划' if stem in ('cem', 'mppi') else '训练'}" + (f"，叠在{BASES[base]}上" if base else "")
    if method.endswith("_20m"):
        name = zh_name(method[:-4], "")
        return name.replace("400 万", "2000 万") if "400 万" in name else label
    stem, _, base = method.partition("_on_")
    if stem in NAMES and base in BASES:
        return f"{NAMES[stem]}，叠在{BASES[base]}上" + ("，400 万孪生步" if stem in ("shac", "ppo_dr") else "")
    return label


def num(x, digits: int = 4) -> str:
    return "-" if x is None else f"{x:,}" if isinstance(x, int) else f"{x:.{digits}g}"


def ci(d) -> str:
    return "-" if d is None else f"{num(d['mean'])} [{num(d['ci'][0])}, {num(d['ci'][1])}]"


def table(columns, rows) -> list[str]:
    return ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns), *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def scored_later(names, lang="en") -> list[str]:
    text = (", " if lang == "en" else "、").join(dict.fromkeys(names))
    return [T["scored_later"][LANGUAGES.index(lang)].format(x=text), ""] if text else []


def step(n, lang="en", *, least=False) -> str:
    k = LANGUAGES.index(lang)
    if n is None:
        return T["unrecorded"][k]
    if n >= 10**9:
        if least:  # Rounding a lower bound up would overstate what was recorded.
            unit = 10 ** (len(str(n)) - 2)
            n = n // unit * unit
        coefficient, power = f"{n:.1e}".split("e")
        text = f"{coefficient} × 10<sup>{int(power)}</sup>"
    else:
        text = f"{n:,}"
    return T["least"][k].format(n=text) if least else text


def training_runs(search, n, lang="en", *, all_runs=False) -> str:
    k = LANGUAGES.index(lang)
    count = (search.get("tried_in_all") or {}).get("runs") if all_runs else n
    if count is not None:
        return T["about"][k].format(n=f"{count:,}") if search.get("runs_estimated") else f"{count:,}"
    if search.get("trained") is False and search.get("tried_on_earlier_versions"):
        return T["unrecorded"][k]
    least = searches.runs_at_least(search, n, all_runs=all_runs)
    return T["least"][k].format(n=f"{least:,}") if least else T["unknown"][k]


DESIGN = {"plant_model": " ¶", "plant_model_in_ranges": " (¶)"}


def design_mark(r: dict) -> str:
    return DESIGN.get(r.get("design_access"), "")


def design_notes(env, rows, lang="en") -> list[str]:
    """Group equal reasons across observations, budgets and long runs."""
    k, reasons, out = LANGUAGES.index(lang), {}, []
    for name, r in rows:
        if not design_mark(r):
            continue
        if not out:
            out = [T["model"][k], ""]
        policy, obs = r.get("method") or r["policy"], r["obs"]
        if why := design.why(env, policy, obs):
            if obs == "belief":
                name += " (belief)" if lang == "en" else "（重建状态）"
            reasons.setdefault(why, {})[name] = None
    if reasons:
        sep = ", " if lang == "en" else "、"
        out += [*(f"- {sep.join(names)} — {why}" for why, names in reasons.items()), ""]
    rules = P.rules_to_beat(env)
    if env not in design.SAME_INFORMATION and rules and all(design.ACCESS.get(env, {}).get(p) in DESIGN for p in rules):
        out += [T["all_marked"][k], ""]
    return out


def development(data, lang="en") -> list[str]:
    if not data:
        return []
    n = step(data["plant_steps"], lang, least=data["at_least"])
    return [T["development"][LANGUAGES.index(lang)].format(n=n, note=data["note" if lang == "en" else "note_zh"]), ""]


def costs(rows, lang="en") -> list[str]:
    """The sealed tables share this breakdown of the sums in the JSON."""
    k = LANGUAGES.index(lang)

    def counts(d, least):
        return (step(d.get("search", d["tuning"]), lang, least=least), step(d.get("confirmation", 0), lang),
                step(d["training"], lang), step(d["total"], lang, least=least))

    body, notes = [], []
    for name, c in rows:
        missing = c.get("runs_without_steps", 0)
        body.append((name, *counts(c["plant_steps"], missing), step(c["base_plant_steps"], lang), step(c["filter_plant_steps"], lang),
                     *counts(c["twin_steps"], missing), step(c["model_steps"]["training"], lang)))
        if missing:
            notes.extend([f"{name}: " + T["no_steps"][k].format(n=f"{missing:,}"), ""])
    return [T["cost_note"][k], "", *table(T["cost_cols"][k], body), *notes]


def whole_counts(group, names):
    """Null means not declared. Boolean values would compare equal to 0 or 1."""
    return isinstance(group, dict) and all((v := group.get(k)) is None or type(v) is int and v >= 0 for k in names)


def valid_counts(row: dict) -> bool:
    """Check counts before any sums, formatting or comparisons."""
    steps = ("plant_steps", "twin_steps", "model_steps")
    per_run = ("trials", "steps_per_trial", "filter_plant_steps", "base_plant_steps", "twin_steps_per_decision", "model_steps_per_decision")
    search = row.get("search") or row
    if not whole_counts(row, (*per_run, "trial_steps", "settings_tried", "search_runs", "plant_steps_beforehand", "plant_steps_confirmation",
                              "twin_steps_beforehand", "twin_steps_confirmation", "instances", "training_seeds", "horizon")):
        return False
    if not whole_counts(row.get("config") or row.get("options") or {}, ("action_repeat", "twin_steps_per_decision", "model_steps_per_decision")):
        return False
    if row.get("budget") != "long" and not whole_counts(row, ("budget",)):
        return False
    for k in steps:
        group = row.get(k, {})
        if not whole_counts(group, ("training", "tuning", "total", "total_per_agent", "checkpoint_selection", "beforehand", "confirmation", "search", "settings_tried_beforehand",
                             "trial_steps_beforehand", "search_runs", "per_decision", "twin_steps_per_decision")):
            return False
        if group.get("budget") != "long" and not whole_counts(group, ("budget",)):
            return False
    if not whole_counts(search, ("plant_steps_of_list", "search_runs_at_least", "runs_without_steps")) or search.get("runs_without_steps", 0) is None:
        return False
    for group in (search.get("tried_in_all"), search.get("tried_on_earlier_versions"), *(search.get("left_out") or [])):
        if not whole_counts(group or {}, ("settings", "runs", "runs_at_least")):
            return False
    tuning = row.get("tuning")
    ranges = search.get("ranges_from") or []
    if not isinstance(ranges, list) or not all(map(searches.valid_steps, ranges)):
        return False
    if isinstance(tuning, dict) and not whole_counts(tuning, ("runs",)):
        return False
    for source in (search, tuning if isinstance(tuning, dict) else {}):
        old = source.get("tried_on_earlier_versions")
        if old is not None and searches.earlier_problem(old):
            return False
    extra = row.get("extra") or []
    if isinstance(extra, dict):
        extra = [extra]
    for group in (row.get("base"), tuning if isinstance(tuning, dict) else None, row.get("training"), *extra):
        if not whole_counts(group or {}, (*steps, *per_run)):
            return False
    for k in ("failed_seeds", "seeds_over_limit", "lasted"):
        if not whole_counts(row.get(k) or {}, ("count", "of", "to_the_end", "horizon")):
            return False
    return whole_counts(row if "steps_of" in row else row.get("long", {}), ("steps", "seeds", "search_trials", "tried_for_long"))


def render(page: dict, lang: str) -> str:
    if page.get("paper_set"):
        for c in [*page["cells"], *page.get("long_runs", [])]:
            if not valid_counts(c):
                raise SystemExit(f"{c['env']} {c['method']}: invalid counts")
    k = LANGUAGES.index(lang)
    t = lambda key, **x: T[key][k].format(**x)
    named = {m["id"]: m["label"] for m in page["methods"]}
    for name in dict.fromkeys(c["method"] for c in [*page["cells"], *page.get("not_run", []), *page.get("long_runs", [])] if c["method"] not in named):      # rows without a place among the methods
        stem, plus, end = name.partition("+")
        named[name] = f"{named.get(stem, stem)}, {LATER_NAMES[plus + end][0]}" if plus + end in LATER_NAMES else name
    label = {m: x if lang == "en" else zh_name(m, x) for m, x in named.items()}

    def later_note(rows):
        return scored_later((label.get(c["method"], c["method"]) for c in rows if c.get("scored_later")), lang)

    group = {m["id"]: m.get("group") for m in page["methods"]}
    variant = {m["id"] for m in page["methods"] if m["variant_of"]}
    main, budget = page["protocol"]["primary_obs"], page["main_budget"]
    extra = {(e, p, o, b or budget) for e, p, o, b in page.get("later_rows", {}).get("rows", []) if o != main or b not in (0, budget)}
    chinese = {**REASONS, **page.get("reasons_zh", {})}
    reason = lambda c: c["reason"] if lang == "en" else chinese.get(c["reason"], c["reason"])
    sep, what = ("; ", "what") if lang == "en" else ("；", "what_zh")
    marks = sep.join(f"({a}) {b if lang == 'en' else MARKS[a].format(**P.PROTOCOL['tuning_cap'])}" for a, b in searches.reasons().items())
    out = [f"# {t('title')}", "", *([t("practice"), ""] if page["development"] else []), t("order"), "", t("bold"), "", t("warn"), "", t("over", x=marks), "", t("before"), ""]
    over = lambda c: f" ‡({', '.join(c['over_because'])})" if c.get("over_because") else " ‡" if c.get("over_tuning_cap") else ""
    if page.get("still_to_play"):
        out += [f"## {t('later')}", "", *(f"- {r}" for r in page["still_to_play"]), ""]
    for e in page["environments"]:
        cells = [c for c in page["cells"] if c["env"] == e["id"] and c["budget"] == budget]
        ran = sorted((c for c in cells if c["status"] == "run" and c["obs"] == main and c["ranked"]), key=lambda c: -c["return"]["mean"])
        apart = sorted((c for c in cells if c["status"] == "run" and not c["ranked"] and c["obs"] in (main, "full")), key=lambda c: -c["return"]["mean"])
        shown = [c for c in apart if group[c["method"]] == "shown_only"]
        refs = [c for c in apart if c not in shown and c["method"] not in variant]
        variants = [c for c in apart if c["method"] in variant]
        long = [c for c in page.get("long_runs", []) if c["env"] == e["id"]]
        mark = lambda c: (" †" if c.get("exceeds_violation_limit") else "") + over(c) + (" §" if c.get("searched_before_repairs") and c.get("seed_spread") else "") + design_mark(c)
        method = lambda c: label.get(c["method"], c["method"]) + (design_mark(c) if page.get("paper_set") else "")
        missing = [f"- {label[c['method']]}: {reason(c)}" for c in cells if c["status"] == "not run" and c["obs"] == main and c.get("reason")]
        if extra:
            alike = {}                                  # methods that wait for the same reason stand in one line
            for c in [*page["cells"], *page["not_run"]]:
                if c["env"] == e["id"] and c["status"] == "not run" and c.get("reason") and (c["env"], c["method"], c["obs"], c["budget"]) in extra:
                    alike.setdefault((c["obs"], c["budget"], reason(c)), []).append(label[c["method"]])
            missing += [f"- {sep.join(names)} ({obs}, {format(b, ',') if isinstance(b, int) else b}): {why}" for (obs, b, why), names in alike.items()]
        absent = [f"### {t('not_run')}", "", *missing, ""] if missing else []
        after = [f"{t('reference')}: " + "; ".join(f"{label[c['method']]}{mark(c)} {ci(c['return'])}" for c in refs), ""] if refs else []
        for c in shown:
            note = P.SHOWN_ONLY[c["method"]] if lang == "en" else SHOWN[c["method"]]
            after += [f"{t('shown')}: {label[c['method']]}{mark(c)} {t('broke', r=ci(c['return']), v=format(100 * c['violation_episode_rate']['mean'], '.1f'))}{note}", ""]
        if variants:
            after += [f"{t('variants')}: " + sep.join(f"{label[c['method']]}{mark(c)} {ci(c['return'])}" for c in variants), ""]
        if long:
            steps = lambda c: t(c["steps_of"], n=step(c["steps"], lang) if page.get("paper_set") else num(c["steps"]))
            seeds = lambda c: ", " + t("finished", a=c["seeds"], b=c["planned_seeds"]) if (c.get("planned_seeds") or c.get("seeds")) != c.get("seeds") else ""
            after += [f"{t('long')}: " + sep.join(f"{label.get(c['method'], c['method'])}{mark(c)} ({c['obs']}, {steps(c)}{seeds(c)}) {ci(c['return'])}" for c in long), ""]
            after += [f"- {label.get(c['method'], c['method'])}: {c['remark' if lang == 'en' else 'remark_zh']}" for c in long if c.get("remark")]
            after += [""] if any(c.get("remark") for c in long) else []
        after += later_note([*ran, *apart, *long])
        after += design_notes(e["id"], ((label.get(c["method"], c["method"]), c) for c in [*ran, *apart, *long]), lang)
        out += [f"## {e['title'] if lang == 'en' else ENVS.get(e['id'], e['title'])}", "", *([LIMITS[e["id"]][k], ""] if e["id"] in LIMITS else [])]
        if not ran:
            out += [t("none"), "", *after, *development(e.get("development"), lang), *absent]
            continue
        named = next((c["baseline"]["method"] for c in page["comparisons"] if c["env"] == e["id"] and c["budget"] == budget), None)
        counts = sorted({c["training_seeds"] for c in ran if c.get("trained", c.get("seed_spread"))})
        seeds = "-" if not counts else counts[0] if len(counts) == 1 else t("to", a=counts[0], b=counts[-1])

        def line(i, c):
            w, f, v = c.get("seed_spread"), c["failed_seeds"], c.get("seeds_over_limit")
            name = f"**{label[c['method']]}**" if c.get("shares_first") else label[c["method"]]
            return (i, name + mark(c), ci(c["return"]), "-" if c["method"] == named else ci(c["minus_baseline"]), num(w and w["median"]), t("to", a=num(w["min"]), b=num(w["max"])) if w else "-",
                    "<0.05%" if 0 < (rate := c["violation_episode_rate"]["mean"]) < 0.0005 else f"{100 * rate:.1f}%", t("of", a=v["count"], b=v["of"]) if v else "-", num(c["worst_5pct_return"]["mean"]), "—" if c["env"].startswith(("adaptive-optics-", "loon-balloon-")) else t("of", a=f["count"], b=f["of"]) if f else "-")
        out += [f"### {t('score', b=f'{budget:,}')}", "", t("instances", n=f"{ran[0]['instances']:,}", s=seeds, h=e["eval_set_sha256"][:12]), ""]
        out += table([c.format(o=label.get(named, named)) for c in T["cols"][k]], [line(i, c) for i, c in enumerate(ran, 1)])
        out += after
        if e["id"].startswith("tokamak") and (held := [c for c in ran if c.get("lasted")]):
            out += [f"### {t('lasted')}", "", t("lasted_note"), ""]
            out += table([x.format(h=f"{held[0]['lasted']['horizon']:,}") for x in T["lasted_cols"][k]],
                         [(method(c), f"{c['lasted']['median_steps']:,.1f}".removesuffix(".0"), t("of", a=f"{c['lasted']['to_the_end']:,}", b=f"{c['lasted']['of']:,}")) for c in held])
            out += later_note(held)
        edge = [f"{label[c['method']]} ({', '.join(c['at_edge'])})" for c in ran if c.get("at_edge")]
        loose = [label[c["method"]] for c in ran if c.get("deterministic_training") is False]
        same = [t("same_one", m=label[c["method"]], g="; ".join("=".join(map(str, g)) for g in c["same_policy"]["groups"]), why=c["same_policy"]["why"]) for c in ran if c.get("same_policy")]
        open_ = [label[c["method"]] for c in ran if c.get("trained") and c.get("search_runs") is None]
        for v in sorted({c["search_ran_on"] for c in ran if c.get("search_ran_on")}):
            out += [t("ran_on", v=v, x=sep.join(label[c["method"]] for c in ran if c.get("search_ran_on") == v)), ""]
        out += [x for key, v in (("edge", edge), ("compiler", loose), ("same_policy", same), ("uncounted", open_)) if v for x in (t(key, x="; ".join(v) if lang == "en" else "；".join(v)), "")]
        about = next((c for c in page["comparisons"] if c["env"] == e["id"] and c["budget"] == budget), {})
        if versions := list(dict.fromkeys(p for c in ran for p in c.get("against_rules") or {})):
            points = lambda d: "-" if d is None else "{:+.1f} [{:+.1f}, {:+.1f}]".format(*(100 * x for x in (d["mean"], *d["ci"])))
            said = lambda p: label.get(p, p or "-")
            out += [f"### {t('rules')}", "", t("rules_note", a=said(about.get("rule_with_highest_return")), b=said(about.get("rule_with_fewest_violations"))), ""]
            out += [t("alike", a=said(about["same_information_rule"])), ""] if about.get("same_information_rule") else []
            first, *two = T["rules_cols"][k]
            out += table([first, *(c.format(o=said(p)) for p in versions for c in two)],
                         [(method(c), *(x for p in versions for d in [c.get("against_rules", {}).get(p) or {}] for x in (ci(d.get("return")), points(d.get("violation_episode_rate"))))) for c in ran])
            out += later_note(ran)
        if later := [c for c in ran if c.get("violations_post_hoc") or c.get("exceeds_violation_limit") is None]:
            said, points = lambda p: label.get(p, p or "-"), lambda d, f: f.format(*(100 * x for x in (d["mean"], *d["ci"])))
            yes = lambda b: t("yes" if b else "no")

            def comparison(c):
                if c.get("exceeds_violation_limit") is None:
                    return "-", t("missing"), "-"
                post = c["violations_post_hoc"]
                delta = "-" if post["minus_limit"] is None else points(post["minus_limit"], "{:+.1f} [{:+.1f}, {:+.1f}]")
                return delta, yes(not c["exceeds_violation_limit"]), yes(post["within_limit_allowing_for_error"])

            out += [f"### {t('post')}", ""]
            if about.get("rule_with_fewest_violations"):
                out += [t("post_note", a=said(about["rule_with_fewest_violations"])), ""]
            out += table(T["post_cols"][k], [(method(c), points(c["violation_episode_rate"], "{:.1f}% [{:.1f}, {:.1f}]"), *comparison(c)) for c in later])
            out += later_note(later)
        out += [f"### {t('steps')}", ""]
        if page.get("paper_set") or any("search" in c["twin_steps"] for c in ran):
            rows = [(method(c) + over(c), c) for c in ran]
            rows += [(f"{method(c)} ({c['obs']}, {t('long')})" + over(c), c) for c in long if "plant_steps" in c]
            out += costs(rows, lang)
            out += later_note(c for _, c in rows)
        else:
            fmt = lambda x: t("undeclared") if x is None else f"{x:,}"
            out += [t("steps_note"), ""]
            out += table(T["steps_cols"][k], [(label[c["method"]] + over(c), fmt(c["plant_steps"]["training"]), fmt(c["plant_steps"]["tuning"]), fmt(c["base_plant_steps"]), fmt(c["filter_plant_steps"]),
                                               fmt(c["twin_steps"]["training"]), fmt(c["twin_steps"]["tuning"]), fmt(c["model_steps"]["training"])) for c in ran])
            out += later_note(ran)
        out += development(e.get("development"), lang)
        if searched := [c for c in [*ran, *apart] if c.get("tried_in_all") and (c["ranked"] or c.get("tried_on_earlier_versions"))]:
            some = lambda v: t("unknown") if v is None else f"{v:,}"
            runs = lambda n, least: t("least", n=f"{least:,}") if n is None and least else some(n)
            old = lambda c: (c.get("tried_on_earlier_versions") or {"runs": 0})
            show_steps = page.get("paper_set") or any("plant_steps" in x for c in searched for x in (old(c), *c["ranges_from"]))

            def earlier(x):
                if "plant_steps" not in x:
                    return "0" if x.get("runs") == 0 else t("unrecorded")
                n = step(x["plant_steps"], lang)
                return t("estimate", n=n) if x.get("estimate") else n

            def source(x):
                name = x["source"].replace("_", " ") if lang == "en" else SOURCES[x["source"]]
                how = x["how"] if lang == "en" else x.get("how_zh") or x["how"]
                extra = t("range_steps", n=earlier(x)) if "plant_steps" in x else ""
                return f"{name} ({x['when']}): {how}{extra}"

            def why(c):
                left = [t("why_left", s=x["settings"], n=x["runs"], x=x[what]) for x in c.get("left_out") or []]
                drew_on = [(x["source"].replace("_", " ") if x["source"] != "unknown" else "an unrecorded origin") if lang == "en" else SOURCES[x["source"]] for x in c["ranges_from"]]
                return f"{label[c['method']]} ({', '.join([*left, *([t('why_drew', x=(' and ' if lang == 'en' else '、').join(dict.fromkeys(drew_on)))] if drew_on else []), *([t('why_old', n=runs(old(c)['runs'], old(c).get('runs_at_least')))] if old(c)['runs'] != 0 else [])])})"

            out += [f"### {t('found')}", "", t("settings", n=page["protocol"].get("tuning_cap", P.PROTOCOL["tuning_cap"])["settings"]), ""]
            columns = list(T["found_cols"][k])
            if show_steps:
                columns.insert(-2, t("old_steps"))
            out += table(columns, [(method(c) + over(c), some(c["settings_tried"]), training_runs(c, c["search_runs"], lang), some(c["tried_in_all"]["settings"]),
                                    training_runs(c, c["search_runs"], lang, all_runs=True), runs(old(c)["runs"], old(c).get("runs_at_least")),
                                    *([earlier(old(c))] if show_steps else []), sep.join(map(source, c["ranges_from"])) or t("nothing"), "; ".join(c["outside_rule"]) or t("nothing")) for c in searched])
            out += later_note(searched)
            if show_steps:
                out += [t("shared"), ""]
            if left := [f"{label[c['method']]}: {t('why_left', s=x['settings'], n=x['runs'], x=x[what])}" for c in searched for x in c.get("left_out") or []]:
                out += [t("left_out", x=sep.join(left)), ""]
            if more := [why(c) for c in searched if c["over_under_stricter_reading"] and not c["over_tuning_cap"]]:
                out += [t("stricter", x=sep.join(more)), ""]
        if learned := [c for c in ran if c.get("trained", c.get("seed_spread"))]:
            ids = sorted({s["seed"] for c in learned for s in c["per_seed"]})
            out += [f"### {t('seeds')}", ""]
            out += table([t("method"), *(f"{t('seed')} {s}" for s in ids)], [(method(c), *(num({s["seed"]: s["return"] for s in c["per_seed"]}.get(i)) for i in ids)) for c in learned])
            out += later_note(learned)
        out += absent
    return "\n".join(out) + "\n"


def write(summary: Path) -> list[Path]:
    page, files = json.loads(Path(summary).read_text()), []
    for lang in LANGUAGES:
        files.append(Path(summary).with_name(f"PAPER_TABLES.{lang}.md"))
        files[-1].write_text(render(page, lang))
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", type=Path)
    print(*write(ap.parse_args().summary), sep="\n")
