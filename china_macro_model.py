# -*- coding: utf-8 -*-
"""
中国版宏观接管模型（包装引擎版）—— 国企蓄水池 + 以工代赈 + 债务/土地财政门
=====================================================================
本脚本是项目 1 的独立、可复跑原型。它不修改投稿引擎，只读加载权威引擎
double_task_sim_unified.py：

  * 基准制度（none/transfer/workfare）直接调用 unified.simulate_unified，使用
    权威参数（wP_mode="fixed", wage_slack="market"），数字与投稿引擎完全一致。
  * 中国版 simulate_china 逐行对照 unified，仅替换财政分配块为双通道
    （ES 国企软预算 + EW 以工代赈）并加入土地收入、显性/隐性债务上限。
  * 关键校验 test_parity：把中国参数退化（无国企、无软预算、无土地、无显性
    赤字、单通道、fixed 工资），断言 simulate_china 与引擎 full-absorption
    逐数组一致，证明财政重写未引入偏差。

确定性总量切换系统，参数为显式设定，未做估计。
=====================================================================
"""
import os
import importlib.util
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(OUT, 'outputs')
os.makedirs(OUTPUTS, exist_ok=True)

# ---- 加载随项目归档的引擎（自包含，不依赖外部路径）----
SIMDIR = os.path.join(OUT, 'engine')
_spec = importlib.util.spec_from_file_location(
    'unified', os.path.join(SIMDIR, 'double_task_sim_unified.py'))
unified = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(unified)
sigmoid = unified.sigmoid


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class ChinaParams(unified.Params):
    def __init__(self, **kw):
        super().__init__(**kw)
        # 中国制度增量（显式 model setting）
        self.sCap = 0.12          # 国企吸收容量上限（现实国有就业 7.3%，冲击下有限扩张）
        # 国企 TFP 折价：内生状态（初始锚定 IMF/WB 约 30%）
        self.chi_endog = True     # 开关：True=内生学习/僵尸化，False=固定 chi_S0
        self.chi_S0 = 0.30        # 初始/固定折价（国企人均生产率比私企低约 30%）
        self.chi_floor = 0.10     # 学习曲线可达的长期下限（保留结构性差距）
        self.chi_learn = 0.10     # 学习收敛速率（在岗经验积累）
        self.chi_zom = 0.08       # 僵尸化系数（软预算依赖使折价恶化）
        self.chi_max = 0.60       # 折价上限（clamp）
        # D1 深化：折价动态的两种口径
        # 'simple'＝旧式（mean reversion + 绝对僵尸增量，向后兼容）
        # 'experience'＝经验学习曲线 + 有界软依赖正反馈（理论化增强，可分析增益）
        self.chi_model = 'simple'
        self.chi_learn_x = 1.0    # 经验对学习速率的调节强度
        self.x_max = 2.0          # 累积在岗经验上限（组织学习饱和）
        self.zombie_persist = 3   # D2 僵尸判定的持续期（对标 OECD persistent 口径）
        self.wS = 0.80            # 国企工资（fixed 常数，低于市场、低工资高福利）
        self.wS_anchor = False    # 动态工资锚定：wS 按上一期国企人均产出调整（硬预算企业化）
        self.softRatio = 0.50     # ES 账单中软信贷可承担比例
        self.hCap = 0.05          # 公共就业专项新增软信贷上限，非全部 LGFV 债务估计
        self.i_soft = 0.04        # 软信贷利率（城投综合融资现实约 4.1-4.7%，债券口径 2.7%）
        self.h_amort = 0.10       # 软信贷每期摊销率（偿还占用一般预算）
        # E1：可征税资本/AGI 收益捕获率随自动化份额下降；新税种补偿侵蚀
        # tax_capture = 1 - tax_capture_erosion * (1-tax_replacement) * It/Nt
        # 默认 erosion=0，严格退回既有资本所得税口径；两者均为情景参数而非估计值。
        self.tax_capture_erosion = 0.0
        self.tax_replacement = 0.0
        # AI 租金税（情景参数）：对自动化任务对应的资本收入所征的专项附加税，默认 0
        self.ai_levy = 0.0
        self.wW = 0.85            # 以工代赈工资（fixed 常数，沿用工赈 0.85）
        self.land0 = 0.036        # 初始土地出让收入/GDP（2024 实测 3.6%，历史峰值 7.6%）
        self.landDecay = 0.03     # 土地收入年下降率（情景）
        self.B_gov0 = 0.685       # 初始显性债务/GDP（国债+地方法定 96 万亿，2025 约 68.5%）
        self.dCap = 0.73          # 负债率上限 B/GDP（经验锚点：2025 约 73%）
        self.gamma_S = 4.0        # 国企 -> 再附着 log-odds
        self.gamma_W = 4.5        # 以工代赈 -> 再附着 log-odds
        # 第二阶段配给：AGI 剩余的政府可征用比例（税收/国有化/AGI 税调配能力）
        self.approp_rate = 0.50   # 总产出中实际可用于配给的比例
        # D3 深化：公共就业挤出、工赈污名与锁定（默认全 0，向后兼容）
        self.crowd_elasticity = 0.0  # 有符号约化外部效应：正=挤出，负=挤入
        self.crowd_elasticity_S = None  # None=沿用共同系数；可分设国企通道
        self.crowd_elasticity_W = None  # None=沿用共同系数；可分设工赈通道
        self.stigma_rate = 0.0       # 工赈污名/人力资本折旧强度（再就业概率折损）
        self.spell_decay = 0.8       # 工赈参与状态的记忆衰减（锁定记忆，stigma=0 时无影响）
        for k, v in kw.items():
            setattr(self, k, v)


def simulate_china(par):
    """逐行对照 unified.simulate_unified，仅财政块为中国双通道。"""
    T = par.T
    It = np.zeros(T); Nt = np.zeros(T); nlab = np.zeros(T)
    LD = np.zeros(T); sL = np.zeros(T)
    GDP = np.zeros(T); cap_inc = np.zeros(T); tax = np.zeros(T); levy = np.zeros(T)
    auto_task_share = np.zeros(T); tax_capture = np.ones(T)
    P = np.zeros(T); D = np.zeros(T); C = np.zeros(T); pi = np.zeros(T)
    phi = np.zeros(T); u = np.zeros(T); i_arr = np.zeros(T); rd = np.zeros(T)
    b = np.zeros(T); w_real = np.zeros(T); omega_arr = np.zeros(T)
    wP_arr = np.zeros(T)
    wS_arr = np.zeros(T)
    wS_arr[0] = par.wS
    EP = np.zeros(T); Urem = np.zeros(T); TM = np.zeros(T)
    Eplan = np.zeros(T); shortfall = np.zeros(T); cap_share = np.zeros(T)
    skill = np.zeros(T); stress = np.zeros(T); net_b_arr = np.zeros(T)
    unfin_gap = np.zeros(T)
    # 中国双通道与财政
    ES = np.zeros(T); EW = np.zeros(T)
    B_gov = np.zeros(T); H_debt = np.zeros(T); land = np.zeros(T)
    deficit = np.zeros(T); soft_credit = np.zeros(T)
    # 国企生产块：内生 TFP 折价、国企产出、效率损失、含国企的总 GDP
    chi_S_arr = np.zeros(T)
    Y_S = np.zeros(T); eff_loss = np.zeros(T); GDP_total = np.zeros(T)
    # D1 深化：累积在岗经验、反馈/学习临界比率
    experience = np.zeros(T); loop_gain = np.zeros(T)
    # D2：经营现金流覆盖率、软依赖度、僵尸标记、软依赖饱和、软债上限触顶
    coverage = np.zeros(T); soft_dep_arr = np.zeros(T)
    zombie_flag = np.zeros(T); soft_sat = np.zeros(T); hcap_hit = np.zeros(T)
    chi_S_arr[0] = par.chi_S0
    # 第二阶段（配给通道化）：AGI 剩余、配给覆盖率、就业/转移通道、就业依赖度
    AGI_surplus = np.zeros(T)
    available_ration = np.zeros(T)
    cov_floor = np.zeros(T); cov_actual = np.zeros(T)
    ration_work = np.zeros(T); ration_transfer = np.zeros(T)
    work_ration_share = np.zeros(T)
    # D3：挤出岗位、工赈参与状态（锁定记忆）、净公共就业效应
    crowd_out = np.zeros(T); wf_spell = np.zeros(T); net_EP = np.zeros(T)

    It[0], Nt[0], nlab[0] = par.I0, par.N0, par.N0 - par.I0
    LD[0] = par.LS * clamp(nlab[0] / Nt[0], 0, 1)
    sL[0] = LD[0] / par.LS
    GDP[0] = 1.0
    GDP_total[0] = 1.0
    P[0], D[0] = par.P0, par.D0 * par.P0
    w_real[0] = 1.0
    wP_arr[0] = par.wP
    omega_arr[0] = par.omega0
    phi[0] = par.phi_base
    u[0] = 1 - LD[0] / par.LS
    EP[0] = 0.0
    Urem[0] = u[0] * par.LS
    TM[0] = phi[0] * par.w * Urem[0]
    Eplan[0] = wP_arr[0] * EP[0] + TM[0]
    cap_inc[0] = max(0.0, GDP[0] - w_real[0] * LD[0])
    auto_task_share[0] = clamp(It[0] / Nt[0], 0.0, 1.0)
    tax_capture[0] = clamp(
        1.0 - par.tax_capture_erosion * (1.0 - par.tax_replacement)
        * auto_task_share[0], 0.0, 1.0)
    tax[0] = par.tau * cap_inc[0] * tax_capture[0]
    levy[0] = par.ai_levy * auto_task_share[0] * cap_inc[0]
    cap_share[0] = 1.0
    skill[0] = (LD[0] + EP[0] + Urem[0] * (1 - par.delta_skill)) / par.LS
    stress[0] = par.alpha_s * (Urem[0] / par.LS)
    C[0] = w_real[0] * LD[0] + wP_arr[0] * EP[0] + par.mu_TM * TM[0]
    b[0] = D[0] / P[0]
    ell0 = np.log(par.omega0 / (1.0 - par.omega0))
    g_eff = par.gG * (1 - par.eta * par.tau)
    cap_path = par.A0 * (1.0 + par.gA) ** np.arange(T)
    B_gov[0] = par.B_gov0
    land[0] = par.land0
    zom_streak = 0

    for t in range(1, T):
        # ---- 复职：Gamma 按双通道（ES/EW），挤出打折，工赈污名负向项 ----
        # D3：公共岗位的再附着收益按 (1-crowd_elasticity) 折减；长期工赈通过
        # wf_spell 产生污名，压低再就业概率。默认参数为 0 时与引擎完全一致。
        rho_S = (par.crowd_elasticity if par.crowd_elasticity_S is None
                 else par.crowd_elasticity_S)
        rho_W = (par.crowd_elasticity if par.crowd_elasticity_W is None
                 else par.crowd_elasticity_W)
        Gamma = (((par.gamma_S * ES[t - 1] * (1.0 - rho_S)
                   + par.gamma_W * EW[t - 1] * (1.0 - rho_W)) / par.LS)
                 + par.gamma_TM * TM[t - 1] / (par.w * par.LS)
                 + par.gamma_R * par.retrain * skill[t - 1]
                 - par.stigma_rate * wf_spell[t - 1])
        g_t = np.log(cap_path[t] / par.A0)
        omega_t = sigmoid(ell0 + Gamma - par.beta_A * g_t)
        omega_arr[t] = omega_t

        cap = cap_path[t]
        Sh = par.S0 * max(0.0, 1.0 - par.lambda_h * (It[t - 1] / Nt[t - 1]))
        dN = par.kappa_N_h * Sh + par.kappa_N_AI * cap * par.M0
        dI_auto_gross = par.kappa_I * cap
        eff = clamp(omega_t * skill[t - 1], 0.0, 1.0)
        dN_L = eff * dN
        dN_AI = (1.0 - eff) * dN
        dI_auto = min(dI_auto_gross, nlab[t - 1] + dN_L)
        Nt[t] = Nt[t - 1] + dN
        It[t] = It[t - 1] + dN_AI + dI_auto
        nlab[t] = max(0.0, Nt[t] - It[t])
        LD[t] = par.LS * clamp(nlab[t] / Nt[t], 0, 1)
        sL[t] = LD[t] / par.LS
        u[t] = 1 - LD[t] / par.LS
        unemployed = u[t] * par.LS

        # fixed 工资口径（与权威 parity 配置一致）
        slack = u[t]
        w_real[t] = max(0.35, w_real[t - 1] *
                        (1 + par.gW - par.lambda_w * slack))
        if par.wS_anchor:
            # 硬预算企业化：国企工资锚定上一期人均产出，工资随可实现产出调整
            wS_t = (1.0 - chi_S_arr[t - 1]) * w_real[t - 1]
        else:
            wS_t = par.wS
        wW_t = par.wW
        wS_arr[t] = wS_t
        wP_arr[t] = wW_t

        # 国企 TFP 折价内生：学习曲线（向下限收敛）对软预算僵尸化（依赖度恶化）
        if par.chi_endog:
            if ES[t - 1] > 0:
                bill_prev = wS_arr[t - 1] * ES[t - 1]
                soft_dep = (soft_credit[t - 1] / bill_prev
                            if bill_prev > 0 else 0.0)
                if par.chi_model == 'experience':
                    # 经验学习：在岗经验按国企就业密度累积，组织学习饱和
                    experience[t] = clamp(
                        experience[t - 1] + ES[t - 1] / par.LS,
                        0.0, par.x_max)
                    # 学习速率随经验成熟：经验不足学得慢，成熟后稳定在 chi_learn
                    a_L = par.chi_learn * (0.5 + 0.5 * experience[t]
                                           / par.x_max)
                    learn = a_L * (par.chi_floor - chi_S_arr[t - 1])
                    # 软依赖正反馈：固定尺度有界，不随折价自我削弱
                    zom = (par.chi_zom * soft_dep
                           * (par.chi_max - par.chi_floor))
                    chi_t = chi_S_arr[t - 1] + learn + zom
                else:
                    chi_t = (chi_S_arr[t - 1]
                             + par.chi_learn * (par.chi_floor - chi_S_arr[t - 1])
                             + par.chi_zom * soft_dep)
                chi_S_arr[t] = clamp(chi_t, 0.0, par.chi_max)
            else:
                chi_S_arr[t] = chi_S_arr[t - 1]
                experience[t] = experience[t - 1]
        else:
            chi_S_arr[t] = par.chi_S0

        # 土地财政（外生下降）
        land[t] = par.land0 * (1.0 - par.landDecay) ** t

        ud = u[max(0, t - par.d)]
        phi[t] = min(par.phi_max, par.phi_base + par.resp * max(0.0, ud))

        # 产出（先于财政块，供债务空间计算；与引擎一致）
        disp = (It[t] - par.I0) / par.N0
        GDP[t] = (1 + g_eff) ** t * (1 + par.gDisp * disp)
        cap_inc[t] = max(0.0, GDP[t] - w_real[t - 1] * LD[t])
        auto_task_share[t] = clamp(It[t] / Nt[t], 0.0, 1.0)
        tax_capture[t] = clamp(
            1.0 - par.tax_capture_erosion * (1.0 - par.tax_replacement)
            * auto_task_share[t], 0.0, 1.0)
        tax[t] = par.tau * cap_inc[t] * tax_capture[t]
        levy[t] = par.ai_levy * auto_task_share[t] * cap_inc[t]

        # ========= 中国双通道财政块（唯一替换引擎的部分）=========
        B_rolled = B_gov[t - 1] * (1 + i_arr[t - 1])
        H_rolled = H_debt[t - 1] * (1 + par.i_soft)
        # 旧软信贷摊销，占用一般预算（软预算不是免费午餐）
        h_repay = par.h_amort * H_rolled
        # 显性债务空间：dCap 硬约束（按当期 GDP）
        explicit_room = max(0.0, (par.dCap - B_rolled / GDP[t]) * GDP[t])
        # 一般公共预算：上一期税（沿用引擎时点）+ 土地 + 显性债务空间，先还软债
        general_resource = tax[t - 1] + levy[t - 1] + land[t] + explicit_room
        general_after_repay = general_resource - h_repay

        # --- 6a. 国企 ES：生产 + 容量 + 软预算（硬化预算下内生选择）---
        es_target = min(unemployed, par.sCap)
        # 国企人均产出：市场人均产出 w_real 折价 chi_S（内生状态）
        prodS_t = (1.0 - chi_S_arr[t]) * w_real[t]
        bill_target = wS_t * es_target
        # 国企产出先自融资工资，净亏损才需外部补贴（软预算不是免费午餐）
        self_fund_cap = min(bill_target, prodS_t * es_target)
        loss_target = bill_target - self_fund_cap
        room_h = max(0.0, (par.hCap - H_rolled / GDP[t]) * GDP[t])
        soft_cap = min(loss_target, par.softRatio * bill_target, room_h)
        # 按人均口径一次性确定可雇人数，避免目标口径与实际口径不一致产生未融资缺口
        _per_worker_self = min(wS_t, prodS_t)
        _per_worker_need = wS_t - _per_worker_self
        _per_worker_soft = min(_per_worker_need, par.softRatio * wS_t)
        _G = max(0.0, general_after_repay)
        if _per_worker_need <= 1e-12:
            _es_afford = es_target
        else:
            _es1 = (_G / (_per_worker_need - _per_worker_soft)
                    if (_per_worker_need - _per_worker_soft) > 1e-12
                    else es_target)
            _es2 = (_G + room_h) / _per_worker_need
            _es_afford = min(_es1, _es2)
        ES[t] = min(es_target, _es_afford)
        # 按实际 ES 重算各融资，保证工资账单逐期闭合
        bill_es = wS_t * ES[t]
        Y_S[t] = prodS_t * ES[t]
        self_fund = min(bill_es, Y_S[t])
        loss_es = bill_es - self_fund
        soft_credit[t] = min(loss_es, soft_cap)
        es_fiscal = loss_es - soft_credit[t]
        general_left = general_after_repay - es_fiscal
        # 效率损失（相对市场配置）与含国企的总 GDP
        eff_loss[t] = chi_S_arr[t] * w_real[t] * ES[t]
        GDP_total[t] = GDP[t] + Y_S[t]

        # ---- D2：覆盖率、软依赖、反馈/学习临界比率、僵尸持续判定 ----
        coverage[t] = (Y_S[t] / bill_es if bill_es > 0 else 0.0)
        soft_dep_t = (soft_credit[t] / bill_es if bill_es > 0 else 0.0)
        soft_dep_arr[t] = soft_dep_t
        # 开环反馈增益（未饱和区）与当期学习恢复力之比：R>1 反馈主导
        a_L_t = par.chi_learn * (0.5 + 0.5 * experience[t] / par.x_max)
        G_t = (par.chi_zom * (par.chi_max - par.chi_floor)
               * par.softRatio * w_real[t] / wS_t)
        loop_gain[t] = G_t / a_L_t if a_L_t > 0 else 0.0
        # 可判定临界①：软依赖饱和（承担比例达 softRatio 制度上限）
        soft_sat[t] = 1.0 if (par.softRatio > 0 and
                              soft_dep_t >= par.softRatio - 1e-9) else 0.0
        # 僵尸状态：软信贷制度下持续靠软信贷滚动（硬预算 softRatio=0 永不触发）
        zom_now = (coverage[t] < 1.0) and (soft_credit[t] > 0.0)
        zom_streak = zom_streak + 1 if zom_now else 0
        zombie_flag[t] = 1.0 if zom_streak >= par.zombie_persist else 0.0

        # --- 6b. 以工代赈 EW：剩余一般预算 ---
        left_unemp = max(0.0, unemployed - ES[t])
        EW[t] = min(left_unemp, max(0.0, general_left) / wW_t)
        Urem[t] = max(0.0, left_unemp - EW[t])
        TM[t] = 0.0
        EP[t] = ES[t] + EW[t]

        # 计划/压缩/缺口（与引擎 summary 同构）
        EP_plan = unemployed
        Eplan[t] = wW_t * EP_plan
        funded = wS_t * ES[t] + wW_t * EW[t]
        cap_share[t] = funded / Eplan[t] if Eplan[t] > 0 else 1.0
        shortfall[t] = max(0.0, Eplan[t] - (tax[t - 1] + levy[t - 1] + land[t]))

        # --- 6c. 债务闭合 ---
        H_debt[t] = H_rolled + soft_credit[t] - h_repay
        # 可判定临界②：更新后的软债/GDP 触 hCap，僵尸融资断裂。
        # 原版本在 H_debt[t] 更新前读取，导致该诊断恒为零。
        hcap_hit[t] = 1.0 if H_debt[t] / GDP[t] >= par.hCap - 1e-9 else 0.0
        # 一般财政承担：软债偿还 + 国企净亏损补贴 + 工赈
        general_spend = h_repay + es_fiscal + wW_t * EW[t]
        deficit[t] = max(0.0, general_spend - tax[t - 1] - levy[t - 1] - land[t])
        B_gov[t] = B_rolled + deficit[t]
        # 会计闭合：国企产出已自融资 self_fund，外部支出须由软信贷+一般预算覆盖
        unfin_gap[t] = max(0.0,
                           h_repay + es_fiscal + wW_t * EW[t]
                           - general_resource)

        # 人口核算断言
        assert abs(LD[t] + ES[t] + EW[t] + Urem[t] - par.LS) < 1e-8

        # ---- D3：工赈参与状态（锁定记忆）、挤出岗位、净公共就业 ----
        # wf_spell 为工赈参与强度的指数加权（归一化到 0-1），spell_decay 越大
        # 记忆越长，刻画长期参与的锁定；稳态约等于工赈就业份额。
        wf_spell[t] = (par.spell_decay * wf_spell[t - 1]
                       + (1.0 - par.spell_decay) * EW[t] / par.LS)
        crowd_out[t] = rho_S * ES[t] + rho_W * EW[t]
        net_EP[t] = EP[t] - crowd_out[t]

        # 技能（与引擎一致）：污名/锁定不通过复利折旧，统一由 Gamma 再就业
        # 概率的负向项刻画，避免乘法递推把状态压到地板。
        dep = par.delta_skill * (1.0 - par.retrain * par.retain_retrain)
        employed = (LD[t] + EP[t]) / par.LS
        unemp_share = Urem[t] / par.LS
        skill[t] = max(0.30, skill[t - 1] *
                       (employed + unemp_share * (1.0 - dep)))

        stress[t] = par.alpha_s * (Urem[t] / par.LS)

        # 名义/家庭资产负债表（与引擎一致；消费含 ES/EW 工资）
        pi[t] = max(par.pi_lb, par.gamma_p * (C[t - 1] / (par.w * par.LS) - 1.0))
        P[t] = P[t - 1] * (1 + pi[t])
        i_arr[t] = max(0.0, par.rn + pi[t])
        rd[t] = i_arr[t] - pi[t]
        Yd = (w_real[t] * LD[t] + wS_t * ES[t] + wW_t * EW[t]
              + par.mu_TM * TM[t] - par.mu * max(0.0, rd[t]))
        D_rolled = D[t - 1] * (1 + i_arr[t])
        desired_net = (P[t] * par.debt_share * max(0.0, par.w * par.LS - Yd)
                       - par.chi_amort *
                       max(0.0, D_rolled - par.bbar * P[t]))
        D[t] = clamp(D_rolled + desired_net, 0.0, par.b_credit * P[t])
        net_b = D[t] - D_rolled
        net_b_arr[t] = net_b
        b[t] = D[t] / P[t]
        C[t] = max(0.0, Yd + net_b / P[t])
        unfin_gap[t] = max(unfin_gap[t], 0.0)

        # ---- 第二阶段：AGI 剩余配给覆盖与通道核算 ----
        # AGI 总产出与政府可征用剩余（受 approp_rate 调配能力约束）
        AGI_surplus[t] = GDP_total[t]
        available_ration[t] = par.approp_rate * AGI_surplus[t]
        cmin_t = par.q * par.w * par.LS
        # 配给通道：就业渠道（国企+工赈工资）vs 纯转移
        ration_work[t] = wS_t * ES[t] + wW_t * EW[t]
        ration_transfer[t] = par.mu_TM * TM[t]
        ration_paid = ration_work[t] + ration_transfer[t]
        work_ration_share[t] = (ration_work[t] / ration_paid
                                if ration_paid > 0 else 0.0)
        # 覆盖率（基于可征用剩余）：对生存地板、对实际发放
        cov_floor[t] = available_ration[t] / cmin_t
        cov_actual[t] = (available_ration[t] / ration_paid
                         if ration_paid > 0 else np.inf)

    # 两门/结局（与引擎同构）
    Cmin = par.q * par.w * par.LS
    ew = par.early_window
    reached = Urem[-1] < par.term_thresh
    C_below = bool(np.min(C[ew:]) < Cmin)
    C_early_below = bool(np.min(C[1:ew]) < Cmin)
    econ_crash = C_below or C_early_below
    over = stress[ew:] > par.stress_thresh
    sstreak = 0; soc_streak = 0
    for x in over:
        sstreak = sstreak + 1 if x else 0
        soc_streak = max(soc_streak, sstreak)
    social_crash = soc_streak >= par.soc_period
    early_collapse = bool(np.min(sL[1:ew]) < par.early_labor_floor)
    debt_ok = bool(np.max(B_gov / GDP) <= par.dCap + 1e-8 and
                   np.max(H_debt / GDP) <= par.hCap + 1e-8)
    # Definition 1 includes both debt ceilings in the smooth-transition gate.
    debt_crash = not debt_ok
    crash = econ_crash or social_crash or early_collapse or debt_crash
    smooth = reached and not crash
    outcome = 'smooth' if smooth else ('crash' if crash else 'not_reached')
    flags = []
    if social_crash: flags.append('social')
    if econ_crash: flags.append('econ')
    if early_collapse: flags.append('path')
    if debt_crash: flags.append('debt')

    # ---- 第二阶段标量：物质约束解除时点、配给就业依赖、phase2 可行性 ----
    cross_idx = np.argmax(cov_floor >= 1.0)
    material_crossover_t = (int(cross_idx)
                            if cov_floor[cross_idx] >= 1.0 else None)
    work_ration_share_end = float(work_ration_share[-1])
    # phase2 可行：实际配给全程被 AGI 剩余覆盖，且配给不断裂
    phase2_feasible = bool(np.min(cov_actual[1:]) >= 1.0
                           and not econ_crash)

    return dict(It=It, Nt=Nt, LD=LD, sL=sL, C=C, GDP=GDP, tax=tax, P=P, pi=pi,
                auto_task_share=auto_task_share, tax_capture=tax_capture,
                cap_inc=cap_inc,
                u=u, b=b, w_real=w_real, wS_path=wS_arr,
                omega=omega_arr, skill=skill,
                stress=stress, ES=ES, EW=EW, EP=EP, Urem=Urem, TM=TM,
                B_gov=B_gov, H_debt=H_debt, land=land, levy=levy, deficit=deficit,
                soft_credit=soft_credit, unfin_gap=unfin_gap,
                Y_S=Y_S, eff_loss=eff_loss, GDP_total=GDP_total,
                chi_S=chi_S_arr, experience=experience, loop_gain=loop_gain,
                coverage=coverage, soft_dep=soft_dep_arr,
                zombie_flag=zombie_flag, soft_sat=soft_sat, hcap_hit=hcap_hit,
                AGI_surplus=AGI_surplus,
                available_ration=available_ration,
                cov_floor=cov_floor,
                cov_actual=cov_actual, ration_work=ration_work,
                ration_transfer=ration_transfer,
                work_ration_share=work_ration_share,
                crowd_out=crowd_out, wf_spell=wf_spell, net_EP=net_EP,
                Eplan=Eplan, shortfall=shortfall, cap_share=cap_share,
                outcome=outcome, crash_type='+'.join(flags) if flags else 'none',
                reached=bool(reached), minC=float(np.min(C)), Cmin=float(Cmin),
                sL_end=float(sL[-1]), EP_end=float(EP[-1]),
                Urem_end=float(Urem[-1]),
                debt_ratio_end=float(B_gov[-1] / GDP[-1]),
                h_debt_ratio_end=float(H_debt[-1] / GDP[-1]),
                h_debt_ratio_max=float(np.max(H_debt / GDP)),
                debt_ratio_max=float(np.max(B_gov / GDP)),
                debt_ceiling_respected=debt_ok,
                h_debt_end=float(H_debt[-1]),
                Y_S_end=float(Y_S[-1]),
                eff_loss_end=float(eff_loss[-1]),
                eff_loss_peak=float(np.max(eff_loss[1:])),
                chi_S_end=float(chi_S_arr[-1]),
                chi_S_min=float(np.min(chi_S_arr[1:])),
                chi_S_max=float(np.max(chi_S_arr[1:])),
                # D1/D2 深化标量
                experience_end=float(experience[-1]),
                coverage_end=float(coverage[-1]),
                coverage_min=float(np.min(coverage[1:])),
                loop_gain_end=float(loop_gain[-1]),
                loop_gain_max=float(np.max(loop_gain[1:])),
                soft_dep_end=float(soft_dep_arr[-1]),
                soft_sat_first=(int(np.argmax(soft_sat >= 1.0))
                                if np.any(soft_sat >= 1.0) else None),
                hcap_hit_first=(int(np.argmax(hcap_hit >= 1.0))
                                if np.any(hcap_hit >= 1.0) else None),
                hcap_hit_end=bool(hcap_hit[-1] > 0),
                zombie_periods=int(np.sum(zombie_flag[1:])),
                zombie_end=bool(zombie_flag[-1] > 0),
                zombie_first=(int(np.argmax(zombie_flag >= 1.0))
                              if np.any(zombie_flag >= 1.0) else None),
                gdp_total_end=float(GDP_total[-1]),
                state_share_gdp=float(Y_S[-1] / GDP_total[-1]),
                social_crash=bool(social_crash), econ_crash=bool(econ_crash),
                early_collapse=bool(early_collapse), debt_crash=bool(debt_crash),
                stress_peak=float(np.max(stress)),
                material_crossover_t=material_crossover_t,
                work_ration_share_end=work_ration_share_end,
                phase2_feasible=phase2_feasible,
                cov_floor_min=float(np.min(cov_floor[1:])),
                cov_actual_min=float(np.min(cov_actual[1:])),
                # D3 标量：末期挤出、净就业、工赈参与峰值、末期技能
                crowd_out_end=float(crowd_out[-1]),
                net_EP_end=float(net_EP[-1]),
                wf_spell_peak=float(np.max(wf_spell[1:])),
                net_employment_ratio=float(net_EP[-1] / EP[-1]) if EP[-1] > 0 else 1.0,
                skill_end=float(skill[-1]))


# ---- 权威基准（直接调用引擎）----
def baseline_case(regime):
    if regime == 'none':
        p = unified.Params(tau=0.05, phi_max=0.15, wP_mode='fixed',
                           wage_slack='market', pe_policy='fixed', pE=0.0)
    elif regime == 'transfer':
        p = unified.Params(tau=0.15, phi_max=0.65, wP_mode='fixed',
                           wage_slack='market', pe_policy='fixed', pE=0.0)
    else:  # workfare full absorption（权威 check 配置）
        p = unified.Params(tau=0.15, eta=0.40, mu_TM=0.50, phi_max=0.02,
                           pe_policy='full_absorption', wP_mode='fixed',
                           wage_slack='market')
    return p, unified.simulate_unified(p)


def line_baseline(regime, r):
    return (f'{regime:>9} : outcome={r["outcome"]:>10} minC={np.min(r["C"]):.3f} '
            f'EP_end={r["EP"][-1]:.3f} Urem={r["Urem"][-1]:.3f} [engine]')


def line_china(r):
    return (f'{"china":>9} : outcome={r["outcome"]:>10} minC={r["minC"]:.3f} '
            f'EP_end={r["EP_end"]:.3f} (ES={r["ES"][-1]:.3f} EW={r["EW"][-1]:.3f}) '
            f'Urem={r["Urem_end"]:.3f} debtR={r["debt_ratio_end"]:.3f} '
            f'Hdebt={r["h_debt_end"]:.3f} crash={r["crash_type"]}\n'
            f'{"":>9}   Y_S={r["Y_S_end"]:.3f} (占GDP {r["state_share_gdp"]*100:.1f}%) '
            f'effLoss_end={r["eff_loss_end"]:.3f} peak={r["eff_loss_peak"]:.3f}\n'
            f'{"":>9}   chi_S: end={r["chi_S_end"]:.3f} '
            f'min={r["chi_S_min"]:.3f} max={r["chi_S_max"]:.3f}\n'
            f'{"":>9}   phase2: feasible={r["phase2_feasible"]} '
            f'material_crossover=t{r["material_crossover_t"]} '
            f'work_ration_share={r["work_ration_share_end"]:.3f}')


def test_parity():
    """退化中国参数，应等于引擎 full-absorption（fixed 口径）。"""
    p = ChinaParams(tau=0.15, eta=0.40, mu_TM=0.50, phi_max=0.02,
                    wP_mode='fixed', wage_slack='market',
                    sCap=0.0, softRatio=0.0, land0=0.0,
                    dCap=0.0, B_gov0=0.0)
    rc = simulate_china(p)
    pe, re = baseline_case('workfare')
    keys = ['sL', 'C', 'LD', 'EP', 'Urem', 'omega', 'skill', 'stress']
    worst = 0.0
    for k in keys:
        a = rc[k]
        b = re[k]
        d = float(np.max(np.abs(a - b)))
        worst = max(worst, d)
    ok = worst < 1e-8
    print('parity vs engine full-absorption: max|diff|=%.2e -> %s'
          % (worst, 'PASS' if ok else 'FAIL'))
    return ok


if __name__ == '__main__':
    print('中国版宏观接管模型 —— 包装引擎，四制度对照')
    print('=' * 95)
    parity_ok = test_parity()
    print('-' * 95)
    for regime in ['none', 'transfer', 'workfare']:
        _, r = baseline_case(regime)
        print(line_baseline(regime, r))
    cp = ChinaParams(tau=0.15, chi_endog=False)
    rc = simulate_china(cp)
    print(line_china(rc))
    # NOTE: the 'workfare' line above is the engine's balanced-budget closure
    # (current tax only: no borrowing, no land revenue), i.e. ZERO fiscal space.
    # It is not compared at the same fiscal setting as the 'china' line.
    # The same-setting comparison is workfare alone under the China fiscal gate:
    rw = simulate_china(ChinaParams(tau=0.15, chi_endog=False, sCap=0.0))
    print('%9s : outcome=%10s minC=%.3f (workfare alone, SAME fiscal gate as china)'
          % ('workfare*', rw['outcome'], rw['minC']))
    print('fiscal closure max unfin = %.2e' % np.max(rc['unfin_gap'][1:]))
    assert parity_ok, 'parity failed'
    assert np.max(rc['unfin_gap'][1:]) < 1e-8, 'fiscal closure broken'
    assert rc['debt_ceiling_respected'], 'debt ceiling violated'
    print('\nDONE')
