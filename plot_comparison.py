"""Two-panel close-error and direction chart for the shared 18 test dates."""
from pathlib import Path
import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

ROOT=Path(__file__).resolve().parent
SERIES=ROOT/"outputs/kronos-series-20261227"


def plot():
    fonts=[os.environ.get("KRONOS_CHINESE_FONT"),"C:/Windows/Fonts/msyh.ttc",
       "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","/System/Library/Fonts/PingFang.ttc"]
    f=next((p for p in fonts if p and Path(p).is_file()),None)
    if not f: raise ValueError("Set KRONOS_CHINESE_FONT to a CJK font file")
    font=FontProperties(fname=f)
    def get(sub,method):
        with (SERIES/sub/"metrics.csv").open(encoding="utf-8-sig") as stream:
            rows=[r for r in csv.DictReader(stream) if r["asset"]=="ALL" and r["method"]==method and r["split"]=="old"]
        assert len(rows)==1 and int(rows[0]["n"])==36
        return float(rows[0]["mape"]),int(rows[0]["hits"])
    base=get("08_sizes","flat")[0]
    points=[("mini",*get("08_sizes","mini")),("small",*get("08_sizes","small")),
            ("small 微调",*get("07_small","trained")),("base",*get("08_sizes","base")),
            ("base 微调",*get("07_base","trained"))]
    for name in ["small","base"]:
        # Same windows in date-first vs asset-first order can round the sum differently.
        np.testing.assert_allclose(get("08_sizes",name),get("07_"+name,"raw"),atol=1e-12,rtol=0)
    navy="#142C40"
    muted="#536879"
    teal="#006F6B"
    blue="#255A91"
    shade="#EFF4F6"
    fig=plt.figure(figsize=(12.5,6.4),dpi=150,facecolor="white")
    def label(x,y,s,n=11,color=navy,**kwargs):
        return fig.text(x,y,s,fontproperties=font,fontsize=n,color=color,**kwargs)
    label(.045,.905,"五日收盘价预测   /   三种模型与两组微调",21)
    label(.045,.838,"BTCUSDT 与 ETHUSDT 现货    ·    2026 年 8 月 4 日至 11 月 2 日    ·    每币 18 期，每窗 8 次采样",11,muted)
    label(.198,.742,"终点平均绝对百分比误差，越低越好",12)
    label(.725,.742,"涨跌方向命中次数",12)
    left=fig.add_axes([.198,.213,.452,.485])
    right=fig.add_axes([.725,.213,.225,.485])
    for ax in (left,right):
        ax.set_ylim(4.62,-.62)
        ax.axis("off")
    left.set_xlim(0,8.9)
    right.set_xlim(-.65,36.65)
    for i,(name,value,hits) in enumerate(points):
        col=teal if "微调" in name else blue
        left.text(-.29,i,name,ha="right",va="center",fontproperties=font,fontsize=13,color=navy)
        left.barh(i,8,height=.51,color=shade)
        left.barh(i,value,height=.51,color=col)
        left.text(value+.10,i,f"{value:.3f}%",va="center",ha="left",fontsize=11.5,color=navy,
                  bbox=dict(facecolor="white",alpha=.95,pad=1,edgecolor="none"))
        groups=np.arange(36)
        right.scatter(groups*.77,np.full_like(groups,i),s=14,marker="s",
                      c=np.where(groups<hits,col,"#DCE5EB"),linewidths=0)
        right.text(36.5,i,f"{hits} / 36",ha="right",va="center",color=navy,fontsize=11.5)
    left.axvline(base,color="#AB5B12",ls=(0,(4,3)),lw=1.7,zorder=3)
    left.text(base,4.96,f"价格不变  {base:.3f}%",ha="center",va="center",fontproperties=font,fontsize=10,
              color="#954A0D",clip_on=False)
    label(.045,.081,"微调列为训练后验证损失最低的第 1 轮。若把原版也纳入选择，四组验证都选中原版。",10,muted)
    label(.045,.035,"同日两币计两次命中，统计比较按日期配对。右图每格代表一个资产窗口。",10,muted)
    dest=ROOT/"docs"/"model-comparison.png"
    fig.savefig(dest,metadata={"Software":"Kronos research / matplotlib"},dpi=150)
    plt.close(fig)


if __name__=="__main__": plot()
