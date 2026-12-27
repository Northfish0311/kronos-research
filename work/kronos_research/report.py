"""Generate a self-contained Chinese report and ordinary exportable figures."""
import argparse,json,os
from pathlib import Path
import numpy as np,pandas as pd
os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).parent/'mpl-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

FONT=Path('C:/Windows/Fonts/msyh.ttc')
if FONT.exists():
    import matplotlib.font_manager as fm
    fm.fontManager.addfont(str(FONT));plt.rcParams['font.family']=FontProperties(fname=str(FONT)).get_name()
plt.rcParams.update({'axes.unicode_minus':False,'figure.facecolor':'#f7f9fc','axes.facecolor':'white','axes.spines.top':False,'axes.spines.right':False,'font.size':10})

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def main(root):
    root=root.resolve()
    protocol=load(root/'protocol.json');selection=load(root/'selection.json');test=load(root/'test_results.json')
    ver=load(root/'verification.json')
    folder=Path((root/'LATEST_FORECAST.txt').read_text(encoding='utf-8'));forward=load(folder/'summary.json')
    forward_check=load(folder/'verification.json')
    if not ver['passed'] or not forward_check['passed']:raise ValueError('Independent verification did not pass')
    figures=root/'figures';figures.mkdir(exist_ok=True)
    methods=['flat','raw_mean32','raw_mean64','old_mean32_s065','frozen_candidate']
    labels=['不涨不跌','原始 SC32','原始 SC64','旧方案 s=0.65','验证期选定方案']
    colors=['#8b93a7','#bcc7e0','#829dd0','#e1ad6f','#2d8277']
    fig,axes=plt.subplots(1,3,figsize=(13,4.8))
    for ax,asset,title in zip(axes,[None,'BTCUSDT','ETHUSDT'],['BTC + ETH','BTC/USDT','ETH/USDT']):
        stats=test['overall'] if asset is None else test['per_asset'][asset]
        values=[stats[n]['path_mape_pct'] for n in methods]
        bars=ax.barh(labels,values,color=colors)
        ax.invert_yaxis();ax.set_title(title,fontweight='bold');ax.set_xlabel('120 小时路径 MAPE（%，越低越好）')
        ax.set_xlim(0,max(values)*1.25);ax.grid(axis='x',alpha=.15)
        for b,v in zip(bars,values):ax.text(v+.015,b.get_y()+b.get_height()/2,f'{v:.3f}%',va='center',fontsize=9)
    fig.suptitle('独立测试：最后 90 天 · 18 个日期组 · 36 个资产窗口',fontsize=14,fontweight='bold')
    fig.tight_layout();fig.savefig(figures/'heldout_accuracy.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,1,figsize=(12,8))
    for ax,asset in zip(axes,['ETHUSDT','BTCUSDT']):
        d=pd.read_csv(folder/(asset+'_forecast.csv'));point=forward['assets'][asset];last=point['last_close']
        x=np.r_[0,d.horizon_hours];central=np.r_[last,d.forecast_close];raw=np.r_[last,d.raw_mean64]
        ax.fill_between(x,np.r_[last,d.empirical_error_p10],np.r_[last,d.empirical_error_p90],color='#d9e7ee',label='历史误差经验区间（非保证覆盖）')
        ax.plot(x,raw,':',color='#b17848',lw=1.5,label='原始模型 SC64')
        ax.plot(x,central,color='#187b71',lw=2,label='验证期选定方案')
        ax.axhline(last,color='#8b93a7',ls='--',lw=1,label='不涨不跌基线')
        ax.set_title(asset+' · 锚点收盘 '+point['anchor_close_time_utc'],loc='left',fontweight='bold')
        ax.set_ylabel('USDT');ax.set_xlim(0,120);ax.grid(alpha=.15);ax.legend(loc='best',fontsize=8)
        ax.set_xlabel('自锚点收盘起经过的小时数')
        for boundary in [24.5,48.5,72.5,96.5]:ax.axvline(boundary,color='#687482',lw=.7,ls=':',alpha=.35)
    fig.suptitle('未来 120 小时：'+('独立测试较优的候选方案' if test['promoted'] else '实验输出，未验证出优于基线的能力'),fontsize=13,fontweight='bold')
    fig.text(.5,.012,'每 24 小时的系数切换会产生阶跃，尤其第 97 小时；这些跳变不能解读为行情拐点。',ha='center',fontsize=9,color='#5d6575')
    fig.tight_layout(rect=[0,.03,1,1]);fig.savefig(figures/'forecast_120h.png',dpi=160);plt.close(fig)
    comparison={tag:load(root/'comparison'/(tag+'.json')) for tag in ['mini','small','base']}
    fig,ax=plt.subplots(figsize=(8,4))
    vals=[comparison[t]['metrics']['path_mape_pct'] for t in comparison]
    baseline=comparison['mini']['flat_baseline']['path_mape_pct']
    bars=ax.bar(list(comparison),vals,color=['#2d8277','#829dd0','#e1ad6f'],width=.55)
    ax.axhline(baseline,color='#667085',ls='--',label=f'不涨不跌 {baseline:.3f}%')
    for b,v in zip(bars,vals):ax.text(b.get_x()+b.get_width()/2,v+.025,f'{v:.3f}%',ha='center')
    ax.set_ylim(0,max(vals+[baseline])*1.2);ax.set_ylabel('原始收盘价路径 MAPE（%）');ax.legend()
    ax.set_title('真正的三模型对比：s=1 · 相同 54 窗口 · SC=8',fontweight='bold')
    fig.text(.5,.015,'BTC、ETH、PAXG 各 18 窗口；PAXG 是黄金代币，不是 XAU/USD',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(figures/'model_comparison.png',dpi=160);plt.close(fig)
    overall=test['overall'];cand=overall['frozen_candidate']['path_mape_pct'];old=overall['old_mean32_s065']['path_mape_pct'];flat=overall['flat']['path_mape_pct']
    rows=int((pd.Timestamp(protocol['data_end_exclusive'])-pd.Timestamp(protocol['data_start']))/pd.Timedelta(hours=1))
    lines=['# Kronos：两年数据、独立验证与未来 120 小时',
        '',f'已完成 BTC、ETH 各 **{rows:,} 根**完整小时线：`{protocol["data_start"]}` 至 `{protocol["data_end_exclusive"]}`（右端不含）。只使用已收盘的 Binance 现货数据。',
        '',f'**结论：验证期选择了 `{selection["winner"]}`。** 最后 90 天测试 MAPE 为 **{cand:.3f}%**；旧方案为 **{old:.3f}%**，不涨不跌基线为 **{flat:.3f}%**。',
        '',('候选在这组独立测试中同时低于旧方案和基线，已按预先规定的规则标为可采用；稳定性仍需更多日期验证。' if test['promoted'] else '候选未同时通过“优于旧方案且优于基线”的预定门槛，因此不把这次改造宣称为已经提高了可用的预测能力。未来曲线保留为实验输出。'),
        '',f'相对旧方案的误差变化：**{abs(test["improvement_vs_old_pct"]):.2f}% '+('改善' if test['improvement_vs_old_pct']>0 else '恶化')+'**。这是价格误差变化，不是赚钱概率。',
        '', '## 独立测试', '', '| 方案 | 路径 MAPE | 120h 终点 MAPE | 方向命中 |', '|---|---:|---:|---:|']
    for name,label in zip(methods,labels):
        r=overall[name];direction='—（未作方向预测）' if name=='flat' else f'{r["direction_hits"]}/{r["windows"]}（{r["direction_accuracy_pct"]:.1f}%）'
        lines.append(f'| {label} | {r["path_mape_pct"]:.3f}% | {r["endpoint_mape_pct"]:.3f}% | {direction} |')
    lines+=['','![独立测试误差](figures/heldout_accuracy.png)','','| 品种 | 基线 MAPE | 旧方案 MAPE | 候选 MAPE |','|---|---:|---:|---:|']
    for asset,r in test['per_asset'].items():lines.append(f'| {asset} | {r["flat"]["path_mape_pct"]:.3f}% | {r["old_mean32_s065"]["path_mape_pct"]:.3f}% | {r["frozen_candidate"]["path_mape_pct"]:.3f}% |')
    for b,title in [('flat','不涨不跌'),('old_mean32_s065','旧方案')]:
        d=test['paired_date_bootstrap'][b];lo,hi=d['ci95_pp']
        lines+=['',f'候选减去{title}的 MAPE 差：{d["delta_pp"]:+.4f} 个百分点；按日期分组重抽样的描述性 95% 区间为 [{lo:+.4f}, {hi:+.4f}]。'+('区间跨零，不能据此确认稳定优势。' if lo<=0<=hi else '该区间仅反映这 18 个日期组，不能外推为稳定盈利。')]
    lines+=['','## 真正的三模型原始误差','','相同 54 个窗口、SC=8、T=0.7、LB=400，统一源数据与种子；mini 用 Tokenizer-2k/2048，small/base 用 Tokenizer-base/512。全程 s=1，不使用校准。PAXG 只作诊断，未代替 XAU/USD。',
        '', '| 模型 | 路径 MAPE | 120h 方向命中 | BTC MAPE | ETH MAPE | PAXG MAPE |','|---|---:|---:|---:|---:|---:|']
    for tag,r in comparison.items():
        s=r['metrics'];a=r['per_asset']
        lines.append(f'| {tag} | {s["path_mape_pct"]:.3f}% | {s["direction_hits"]}/54 | {a["BTCUSDT"]["raw"]["path_mape_pct"]:.3f}% | {a["ETHUSDT"]["raw"]["path_mape_pct"]:.3f}% | {a["PAXGUSDT"]["raw"]["path_mape_pct"]:.3f}% |')
    lines+=['',f'同组 54 窗口的平价基线：**{baseline:.3f}%**。该对比是诊断，未用来回头重新挑选测试方案。','','![三模型比较](figures/model_comparison.png)',
        '', '## 最新 120 小时输出', '', f'生成于 `{forward["generated_at_utc"]}`。预测锚点为北京时间 **{pd.Timestamp(forward["data_snapshot"]["issued_after_utc"]).tz_convert("Asia/Shanghai"):%Y-%m-%d %H:%M}**。价格单位为 USDT；CSV 保留 UTC。预测采用冻结的实验方案，不再拿测试结果调参；未通过改进门槛的方案没有替换原脚本默认配置。',
        '', '| 品种 | 锚点收盘价 | +24h | +72h | +120h | 120h 变化 |','|---|---:|---:|---:|---:|---:|']
    for asset,r in forward['assets'].items():
        q=r['points'];lines.append(f'| {asset} | {r["last_close"]:,.2f} | {q["24"]["forecast"]:,.2f} | {q["72"]["forecast"]:,.2f} | {q["120"]["forecast"]:,.2f} | {q["120"]["change_pct"]:+.2f}% |')
        lo,hi=q['120']['empirical_error_range'];lines+=[]
    lines+=['','![未来 120 小时](figures/forecast_120h.png)',
        '', '**第 25/49/73/97 小时的跳变由分段校准系数切换产生，不能解读为模型预测了行情拐点。** 本次测试未通过，不用事后平滑曲线来重新计算或美化成绩。',
        '', '图中范围来自各品种 18 个历史测试窗口的同一小时预测残差 10/90 分位数，并非保证 80% 覆盖的置信区间；原始模型采样分位数另存于 CSV。没有把 K 线 high/low 当作预测置信带。',
        '', '**XAU/USD 现货黄金未出预测。** 2026-11-03 重新尝试 Dukascopy 历史小时数据接口仍然超时。既有 GC=F 是期货，后来的 PAXGUSDT 是黄金代币，均未用作国际现货黄金预测。',
        '', '## 修正内容与证据', '',
        '- 两年数据实际参与历史窗口采样；不再仅下载两年却只测试最近 18 个窗口。',
        '- 校准 / 验证 / 测试目标期严格按时间分开，同一时点所有资产归组，消除跨资产的未来标签泄漏。',
        '- 修正 `s=0` 冒充原始模型误差，以及把价格零当作平价基线的问题。',
        '- 固定随机种子、模型/分词器版本、源文件哈希和缓存参数；不按数组长度复用旧预测。',
        '- 保持 mini 和 LB=400；没有声称重新训练了模型权重。神经网络的预训练数据独立性未被证明。',
        '- 推理缓存通过完整原版前向检查及 120 步完整采样对照。指标另用价格空间公式独立复算。',
        '',f'独立核验：`verification.json` passed={ver["passed"]}；36 测试窗口 / 18 日期组，独立复算最大差 {ver["max_independent_mape_difference_pp"]:.8f} 个百分点。未来预测另通过输入快照、400 根已收盘上下文、120 个未来时间戳和采样汇总的独立检查。',
        '',f'本次未来采样包含不合法的 OHLC 排列：BTC {forward_check["assets"]["BTCUSDT"]["generated_ohlc_invalid_bars"]}/7680、ETH {forward_check["assets"]["ETHUSDT"]["generated_ohlc_invalid_bars"]}/7680。因此报告仅展示 close 统计量，不能用生成的 high/low 作为交易价位。',
        '', '## 文件', '', '- [固定实验协议](protocol.json)', '- [验证期选定方案及校准参数](selection.json)', '- [样本外测试结果](test_results.json)', '- [每个测试窗口误差](test_windows.csv)', '- [逐窗口三模型比较](comparison_windows.csv)', '- [独立核验](verification.json)',
        f'- [最新预测与时间戳]({folder.relative_to(root).as_posix()}/summary.json)',
        f'- [最新预测独立核验]({folder.relative_to(root).as_posix()}/verification.json)',
        '- [脚本与运行说明](../../work/kronos_research/README.md)',
        '', '原始行情字段与时间规则依据 [Binance Spot API Klines](https://developers.binance.com/en/docs/catalog/core-trading-spot-trading/api/rest-api/market)。模型与分词器搭配依据 [Kronos 官方仓库](https://github.com/shiyu-coder/Kronos)。现货黄金数据接口来源为 [Dukascopy 历史数据](https://www.dukascopy.com/swiss/english/marketwatch/historical/)。',
        '', '本报告评估预测误差，未测试交易规则、费用、滑点或真实收益。']
    (root/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(root/'report.md')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);main(p.parse_args().root)
