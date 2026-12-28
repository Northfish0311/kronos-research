"""Plot archived paired-date error differences and study 16 direction counts."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "outputs/kronos-series-20261227"
NAVY, MUTED, TEAL, RED, LIGHT = "#122F42", "#496577", "#067970", "#B2482E", "#DFE8EB"


def plot():
    fonts = [os.getenv("KRONOS_CHINESE_FONT"), "C:/Windows/Fonts/msyh.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/System/Library/Fonts/PingFang.ttc"]
    font = next((p for p in fonts if p and Path(p).is_file()),None)
    if font is None:
        raise ValueError("Set KRONOS_CHINESE_FONT to a CJK font file")
    fp = FontProperties(fname=font)
    x = pd.read_csv(BASE/"16_context/windows.csv",parse_dates=["issued_at"])
    delta = 100*((x.raw1024/x.actual-1).abs()-(x.raw400/x.actual-1).abs()).groupby(x.issued_at).mean()
    s = pd.read_csv(BASE/"16_context/scores.csv").query("asset=='ALL' and split=='combined'").set_index("method")
    assert len(delta)==25 and np.isclose(delta.mean(),s.loc["raw1024","delta_pp"])
    fig = plt.figure(figsize=(12,7.4),facecolor="white",dpi=150)
    def text(left,top,label,size=11,color=NAVY,**kwargs):
        fig.text(left,top,label,fontsize=size,fontproperties=fp,color=color,va="center",**kwargs)
    text(.053,.931,"历史从 400 延至 1,024 小时，五日价格误差增大",22)
    text(.053,.871,"2026 年 8 月至 12 月    /    BTC 与 ETH 现货    /    每币 25 个窗口，每窗 64 条路径    /    仅历史模拟",11,MUTED)
    text(.053,.785,"01    1,024 小时与 400 小时的原始价格误差之差",14)
    text(.946,.785,f"按日期平均   {delta.mean():+.3f} 个百分点",12,RED,ha="right")
    ax = fig.add_axes([.096,.499,.846,.242])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color=LIGHT,lw=.8)
    ax.axvspan(17.5,24.6,color="#F3F6F9",zorder=-1)
    ax.bar(range(25),delta,width=.68,color=[TEAL if v < 0 else RED for v in delta])
    ax.axhline(0,color=NAVY,lw=.8)
    ax.set(xlim=(-.6,24.6),ylim=(-2.2,5.0),yticks=[-2,0,2,4])
    idx = [0,4,8,12,16,18,21,24]
    ax.set_xticks(idx,[delta.index[i].strftime("%m/%d") for i in idx])
    ax.tick_params(colors=MUTED,length=0,pad=7)
    text(.095,.415,"每根柱代表同一天两币的平均误差差值。",10,MUTED)
    text(.47,.415,f"误差降低  {sum(delta<0)} 期",10,TEAL)
    text(.625,.415,f"误差上升  {sum(delta>0)} 期",10,RED)
    text(.94,.415,"浅灰底为追加 7 期",10,MUTED,ha="right")
    text(.053,.334,"02    预测方向与五日价格分开看",14)
    for x0,col in zip([.07,.325,.50,.67,.835],["历史长度","BTC 命中","ETH 命中","平均预测幅度","平均价格误差"]):
        text(x0,.268,col,10,MUTED)
    for i,(method,name) in enumerate([("raw400","400 小时"),("raw1024","1,024 小时")]):
        by_asset = pd.read_csv(BASE/"16_context/scores.csv").query(
            "split=='combined' and method==@method").set_index("asset")
        cols = [name,*[f"{by_asset.loc[a,'hits']} / 25" for a in ("BTCUSDT","ETHUSDT")],
                f"{s.loc[method,'mean_abs_move_pct']:.2f}%",f"{s.loc[method,'mape']:.3f}%"]
        for left,val in zip([.07,.325,.50,.67,.835],cols):
            text(left,.208-.062*i,val,13)
    text(.053,.055,"时间按 UTC 记录。价格误差为终点 MAPE，预测幅度为相对起点的绝对变化。价格不变基线为 3.818%。",10,MUTED)
    fig.savefig(ROOT/"docs/context.png",metadata={"Software":"Kronos research / matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    plot()
