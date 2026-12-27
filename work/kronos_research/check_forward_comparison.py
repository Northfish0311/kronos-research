"""Independent checks and a report for the raw base/mini snapshot comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def main(folder, previous):
    folder, previous = folder.resolve(), previous.resolve()
    out=folder/'base_vs_mini_sc64'
    plan=read(out/'plan.json');result=read(out/'summary.json')
    source=read(folder/'summary.json')
    assert plan==result['plan']
    assert plan['shrink']==1 and plan['samples']==64 and plan['sampling_batch']==8
    assert sha(folder/'summary.json')==plan['snapshot_summary_sha256']
    expected=pd.date_range(pd.Timestamp(result['anchor_utc'])+pd.Timedelta(hours=1),periods=120,freq='h')
    verified={};curves={}
    for tag in ['base','mini']:
        model=result['models'][tag]
        assert all(p['passed'] for p in model['parity'])
        assert model['actual_parameter_device']=='cuda:0'
        assert model['engine']['max_context']==(512 if tag=='base' else 2048)
        assert model['engine']['tokenizer']==('Kronos-Tokenizer-base' if tag=='base' else 'Kronos-Tokenizer-2k')
        for asset in ['BTCUSDT','ETHUSDT']:
            assert sha(folder/(asset+'_context.csv'))==plan['context_hashes'][asset]
            chunks=[];hashes=[]
            for bi in range(8):
                path=out/f'{tag}_{asset}_batch{bi}.npz'
                with np.load(path,allow_pickle=False) as f:
                    m=json.loads(str(f['metadata']));p=f['paths'].astype(float)
                    assert p.shape==(8,120,6) and np.isfinite(p).all()
                    assert m['plan_sha256']==sha(out/'plan.json')
                    assert m['model']==tag and m['asset']==asset and m['batch_index']==bi
                    assert m['seed']==plan['seeds'][asset][bi] and m['engine']==model['engine']
                    chunks.append(p)
                hashes.append(dict(file=path.name,sha256=sha(path)))
            paths=np.concatenate(chunks)
            csv=out/f'{tag}_{asset}_forecast.csv'
            frame=pd.read_csv(csv)
            assert pd.DatetimeIndex(pd.to_datetime(frame.close_time_utc,utc=True)).equals(expected)
            assert frame.horizon_hours.tolist()==list(range(1,121))
            mean=paths[:,:,3].mean(axis=0)
            np.testing.assert_allclose(mean,frame.raw_mean_close,rtol=1e-14,atol=1e-9)
            last=source['assets'][asset]['last_close']
            np.testing.assert_allclose(frame.flat_baseline,last,rtol=0,atol=1e-9)
            assert model['assets'][asset]['samples']==64
            for h in [24,72,120]:
                point=model['assets'][asset]['points'][str(h)]
                assert abs(mean[h-1]-point['raw_mean'])<1e-9
                assert abs((mean[h-1]-last)/last*100-point['change_pct'])<1e-10
            verified[tag+'_'+asset]=dict(samples=64,steps=120,csv_sha256=sha(csv),batches=hashes)
            curves[(tag,asset)]=frame
    write(out/'verification.json',dict(passed=True,summary_sha256=sha(out/'summary.json'),checks=verified))
    old=read(previous/'summary.json')
    assessment=read(folder/('prior_'+previous.name)/'score.json')
    assert sha(previous/'summary.json')==assessment['previous_summary_sha256']
    diagnosis={}
    h=assessment['observed_hours']
    for asset in ['ETHUSDT','BTCUSDT']:
        with np.load(previous/(asset+'_samples.npz'),allow_pickle=False) as f:
            pool=f['paths'][:,:,3].astype(float)
        last=old['assets'][asset]['last_close'];returns=(pool[:,h-1]/last-1)*100
        scale=float(np.asarray(old['spec']['scale'])[h-1])
        item=assessment['assets'][asset]
        diagnosis[asset]=dict(horizon=h,samples=len(returns),positive_samples=int((returns>0).sum()),
            raw_mean_pct=float(returns.mean()),raw_median_pct=float(np.median(returns)),
            shrink=scale,calibrated_pct=item['predicted_change_pct_same_hour'],actual_pct=item['actual_change_pct'],
            samples_sha256=sha(previous/(asset+'_samples.npz')))
    write(out/'diagnosis.json',dict(old_forecast=str(previous),assessment_sha256=sha(folder/('prior_'+previous.name)/'score.json'),assets=diagnosis,
        interpretation='All sampled paths were positive at the assessed horizon. Positive shrinkage cannot flip direction. This is one failed forecast origin, not proof of permanent bullish bias or a calibrated up probability.'))
    historical={tag:read(folder.parent.parent/'comparison'/(tag+'.json')) for tag in ['mini','base']}
    lines=['# base 与 mini 的同一快照对比', '',
        f'输入截止北京时间 **{result["anchor_beijing"]}**，预测终点 **{result["end_beijing"]}**。结果于 `{result["completed_at_utc"]}` 计算完成。为保证可比性，本次使用刚才 mini 预测的同一份历史快照，base 输出并非在该锚点时刻提前发布。', '',
        '两模型均使用 LB400、未来120小时、64条样本，分8批、每批8条，T=0.7、top_p=0.9，批次种子相同。两边都展示 s=1 的原始输出。base 使用其配套 Tokenizer-base/512，mini 使用 Tokenizer-2k/2048。', '',
        '此次 mini 也按相同分批设置重新采样，因此原始均值会与前一轮一次生成64条的结果略有不同。原先发布的预测和校准参数均未修改。', '',
        '| 品种 | 模型 | 起点价 | +24h | +72h | +120h | 120h变化 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for asset in ['ETHUSDT','BTCUSDT']:
        for tag in ['mini','base']:
            entry=result['models'][tag]['assets'][asset];p=entry['points']
            lines.append(f'| {asset} | {tag} | {entry["anchor_price"]:,.2f} | {p["24"]["raw_mean"]:,.2f} | {p["72"]["raw_mean"]:,.2f} | {p["120"]["raw_mean"]:,.2f} | {p["120"]["change_pct"]:+.2f}% |')
    lines+=['','![两模型原始输出](comparison.png)','','## 历史上 base 是否更准', '',
        '既有相同54窗口测试，BTC、ETH、PAXG各18个窗口；两模型都用SC8、s=1和正确分词器。PAXG仅为历史诊断，不是XAU/USD现货黄金。', '',
        '| 模型 | 路径MAPE | 方向命中 | BTC MAPE | ETH MAPE |', '|---|---:|---:|---:|---:|']
    for tag,entry in historical.items():
        m=entry['metrics'];a=entry['per_asset']
        lines.append(f'| {tag} | {m["path_mape_pct"]:.3f}% | {m["direction_hits"]}/54 | {a["BTCUSDT"]["raw"]["path_mape_pct"]:.3f}% | {a["ETHUSDT"]["raw"]["path_mape_pct"]:.3f}% |')
    lines+=['',f'同组平价基线 MAPE 为 {historical["mini"]["flat_baseline"]["path_mape_pct"]:.3f}%。这组历史结果未显示 base 优于 mini。当前两条未来曲线尚未到期，不能据此判断谁更准。', '',
        '## 上次预测为什么失误', '',
        f'已观察 {h}/120 小时，按同一收盘时刻核对原始采样、校准值和实际变化。', '',
        '| 品种 | 原始均值变化 | 原始中位数变化 | 正收益样本数 | 校准变化 | 实际变化 |',
        '|---|---:|---:|---:|---:|---:|']
    for asset,d in diagnosis.items():
        lines.append(f'| {asset} | {d["raw_mean_pct"]:+.2f}% | {d["raw_median_pct"]:+.2f}% | {d["positive_samples"]}/{d["samples"]} | {d["calibrated_pct"]:+.2f}% | {d["actual_pct"]:+.2f}% |')
    lines+=['',
        '- 这次错误在原始模型输出中已经存在。均值和中位数都偏涨，64条样本在该时刻也全部偏涨，无法用少数极端样本拉高均值解释。',
        '- 该时刻收缩系数为0.5，只缩小收益幅度，无法改变方向。增加采样只能更稳定地估计模型自己的分布，不会自动修正与现实偏离的分布。',
        '- 两年历史数据用于校准、验证和测试，预训练模型权重未微调。单次输入仍是最近400根小时线，约16.7天，含OHLC、成交量、成交额与时间，不包含新闻、资金流或宏观事件输入。',
        '- 源数据和推理一致性检查通过，没有发现导致本轮方向错误的取数或GPU执行故障。现有证据不能定位某一市场事件或神经网络内部机制为唯一原因。',
        '- 本例不能证明模型永远看涨，也不能把64/64正收益样本解释成真实市场100%上涨概率。原始模型历史测试的平均偏差并非始终向上。', '',
        f'本次比较用时约 {result["elapsed_seconds"]:.1f} 秒，设备为 {result["gpu"]}。原始采样、模型权重哈希、源数据哈希和独立核验均已保存。', '',
        '[固定比较协议](plan.json) · [完整输出](summary.json) · [独立核验](verification.json) · [失误诊断统计](diagnosis.json)', '',
        '模型结构、输入与分词器配套依据 [Kronos官方模型卡](https://huggingface.co/NeoQuasar/Kronos-base)。']
    # Standard exportable figure; no probability bands are implied.
    os.environ.setdefault('MPLCONFIGDIR',str(Path(__file__).parent/'mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm
    font=Path('C:/Windows/Fonts/msyh.ttc')
    fm.fontManager.addfont(str(font));plt.rcParams['font.family']=fm.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,1,figsize=(11,7),sharex=True)
    for ax,asset in zip(axes,['ETHUSDT','BTCUSDT']):
        last=source['assets'][asset]['last_close']
        for tag,color in [('mini','#178277'),('base','#c37b35')]:
            frame=curves[(tag,asset)];change=(frame.raw_mean_close/last-1)*100
            ax.plot(np.r_[0,frame.horizon_hours],np.r_[0,change],label=f'{tag} 原始均值',color=color,lw=2)
        ax.axhline(0,ls='--',color='#8b93a7',label='不涨不跌')
        ax.set_title(f'{asset} · 起点 {last:,.2f} USDT',loc='left')
        ax.set_ylabel('较起点变化（%）');ax.grid(alpha=.2);ax.legend(loc='best')
    axes[-1].set_xlabel('自数据锚点起的小时数');axes[-1].set_xlim(0,120)
    fig.suptitle('base / mini 同一输入、64次采样对比（未校准原始输出）',fontweight='bold')
    fig.text(.5,.012,'数据锚点 北京时间 '+result['anchor_beijing']+'；两条曲线均未证明预测优势。',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.035,1,.96]);fig.savefig(out/'comparison.png',dpi=160);plt.close(fig)
    (out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'passed':True,'report':str(out/'report.md'),'raw_endpoints':{tag:{a:d['points']['120'] for a,d in entry['assets'].items()} for tag,entry in result['models'].items()}},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--folder',type=Path,required=True);parser.add_argument('--previous',type=Path,required=True)
    args=parser.parse_args();main(args.folder,args.previous)
