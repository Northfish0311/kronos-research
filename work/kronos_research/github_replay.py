"""Cross-check independent cash-flow arithmetic against Backtrader's offline broker."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from github_study_data import HERE, OUT, PAPER, H, ASSETS, DATES, plan, frames, sha, write, load

sys.path.insert(0,str(HERE/"research_ext"))
import backtrader as bt

FEE=plan["fee"]
SLIP=plan["slippage"]
THRESHOLD=plan["threshold"]
METHODS=["cash","buy_hold","momentum","kronos_raw","kronos_calibrated","chronos_bolt","lightgbm"]
INITIAL=100000.0


class Paper(bt.Strategy):
    params=(("changes",None),)

    def __init__(self):
        self.equity=[]
        self.fills=[]

    def prenext_open(self):
        self.next_open()

    def nextstart_open(self):
        self.next_open()

    def next_open(self):
        # Signal is fixed from the preceding close. Current open is only used for sizing.
        i=len(self.data)-1
        if i not in self.p.changes:
            return
        target=self.p.changes[i]
        if target and not self.position:
            buy=float(self.data.open[0])*(1+SLIP)
            qty=self.broker.getcash()/(buy*(1+FEE))*(1-1e-12)
            self.buy(size=qty)
        elif not target and self.position:
            self.close()

    def notify_order(self,order):
        if order.status in [order.Submitted,order.Accepted]:
            return
        if order.status != order.Completed:
            raise ValueError(f"Order failed: {order.getstatusname()}")
        ex=order.executed
        side="buy" if order.isbuy() else "sell"
        self.fills.append(dict(i=len(self.data)-1,side=side,fill=ex.price,
                               quantity=abs(ex.size)/INITIAL,fee=ex.comm/INITIAL))

    def next(self):
        self.equity.append(self.broker.getvalue()/INITIAL)


def run_bt(block, changes):
    # Final extra row is only an accounting boundary at the last actual close.
    settlement=block.iloc[[-1]].copy()
    settlement.index=settlement.index+pd.Timedelta(hours=1)
    p=settlement.close.iloc[0]
    for col in ["open","high","low","close"]:
        settlement[col]=p
    settlement["volume"]=0.
    df=pd.concat([block,settlement])
    df.index=df.index.tz_convert("UTC").tz_localize(None)
    e=bt.Cerebro(stdstats=False,cheat_on_open=True)
    e.broker.setcash(INITIAL)
    e.broker.setcommission(commission=FEE,stocklike=True,percabs=True)
    e.broker.set_slippage_perc(perc=SLIP,slip_open=True,slip_match=True,slip_out=True)
    e.adddata(bt.feeds.PandasData(dataname=df,timeframe=bt.TimeFrame.Minutes,compression=60))
    e.addstrategy(Paper,changes=changes)
    strategy=e.run()[0]
    assert not strategy.position and len(strategy.equity)==len(block)+1
    curve=np.array(strategy.equity[:-1])
    curve[-1]=strategy.equity[-1]
    return curve,strategy.fills


def accounting(block,changes):
    capital=1.
    curve=np.ones(len(block))
    last=0
    pos=False
    fills=[]
    for i,target in changes.items():
        if pos==target:
            continue
        if target:
            curve[last:i]=capital
            price=block.open.iloc[i]*(1+SLIP)
            units=capital/(price*(1+FEE))
            start=i
            pos=True
        else:
            price=(block.open.iloc[i] if i<len(block) else block.close.iloc[-1])*(1-SLIP)
            curve[start:i]=block.close.to_numpy()[start:i]*units
            capital=units*price*(1-FEE)
            last=i
            pos=False
        fills.append((i,'buy' if target else 'sell',price,units,units*price*FEE))
    assert not pos
    curve[last:]=capital
    curve[-1]=capital
    return curve,fills


def stats(e):
    a=np.r_[1,e]
    return dict(net_pct=(a[-1]-1)*100,drawdown_pct=(a/np.maximum.accumulate(a)-1).min()*100)


def main():
    assert bt.__version__=="1.9.78.123"
    manifest=load(OUT/"forecast_manifest.json")
    assert manifest["plan_sha256"]==sha(OUT/"plan.json")
    assert all(sha(OUT/p)==h for p,h in manifest["files"].items())
    data=frames()
    signals=pd.read_csv(OUT/"signals.csv")
    signals.issued_at=pd.to_datetime(signals.issued_at,utc=True)
    previous=load(PAPER/'results.json')
    old_curve=pd.read_csv(PAPER/'equity.csv')
    old_orders=pd.read_csv(PAPER/'orders.csv')
    assert FEE==previous['assumptions']['fee_per_side'] and SLIP==previous['assumptions']['slippage_per_side']
    assert THRESHOLD==previous['assumptions']['threshold']
    summary,orders,curves=[],[],[]
    err=err_old=err_comm=0.
    runs=old_n=0
    for split,ts in DATES.items():
        inputs={}
        for a in ASSETS:
            s=signals.loc[(signals.split==split)&(signals.asset==a)].sort_values('issued_at')
            assert pd.DatetimeIndex(s.issued_at).equals(ts)
            block=data[a].loc[ts[0]:ts[-1]+pd.Timedelta(hours=H-1),["open","high","low","close","volume"]].copy()
            assert len(block)==len(ts)*H
            inputs[a]=(s,block)
        for delay in (0,1):
            for method in METHODS:
                both=[]
                total=hours=0
                for a in ASSETS:
                    s,block=inputs[a]
                    if method in ['cash','buy_hold']:
                        targets=[method=='buy_hold']*len(ts)
                    else:
                        targets=list(s[method].to_numpy()>THRESHOLD)
                    changes={i*H+delay:bool(v) for i,v in enumerate(targets)}
                    changes[len(block)]=False
                    manual,expected=accounting(block,changes)
                    curve,fills=run_bt(block,changes)
                    runs+=1
                    assert len(fills)==len(expected)
                    err=max(err,float(np.max(np.abs(manual-curve))))
                    positions=np.zeros(len(block),dtype=bool)
                    for j,(actual,match) in enumerate(zip(fills,expected)):
                        i,side,price,units,fee=match
                        assert (actual["i"],actual["side"])==(i,side)
                        np.testing.assert_allclose([actual['fill'],actual['quantity'],actual['fee']],
                                                   [price,units,fee],atol=1e-11,rtol=1e-10)
                        err_comm=max(err_comm,float(abs(actual["fee"]-fee)))
                        positions[i:]=(side=="buy")
                        orders.append(dict(split=split,delay_h=delay,method=method,asset=a,
                            utc=str(ts[0]+pd.Timedelta(hours=i)),**actual))
                    if split=="old" and delay==0 and method in previous["portfolio"]:
                        ref=previous["per_asset"][a][method]
                        ev=stats(curve)
                        assert abs(ev["net_pct"]-ref["total_return_pct"])<1e-8
                        assert abs(ev["drawdown_pct"]-ref["max_drawdown_pct"])<1e-8
                        old=old_orders[(old_orders.asset==a)&(old_orders.strategy==method)]
                        assert len(old)==len(fills)==ref["orders"]
                        for order,record in zip(fills,old.itertuples()):
                            assert pd.Timestamp(record.time)==ts[0]+pd.Timedelta(hours=order['i'])
                            assert record.side==order['side']
                            np.testing.assert_allclose([record.price,record.units,record.fee],
                                              [order["fill"],order["quantity"],order["fee"]],atol=1e-11,rtol=1e-10)
                            old_n+=1
                    summary.append(dict(split=split,delay_h=delay,asset=a,method=method,
                                         orders=len(fills),exposure_time_pct=100*positions.mean(),**stats(curve)))
                    hours+=positions.sum()
                    total+=len(fills)
                    both.append(curve)
                combo=np.mean(both,axis=0)
                if split=="old" and delay==0 and method in previous["portfolio"]:
                    ref=previous["portfolio"][method]
                    assert total==ref["orders"]
                    assert np.array_equal(pd.to_datetime(old_curve.timestamp,utc=True),block.index)
                    err_old=max(err_old,float(np.abs(old_curve[method].to_numpy()-combo).max()))
                summary.append(dict(split=split,delay_h=delay,asset="ALL",method=method,orders=total,
                                    exposure_time_pct=100*hours/2/len(combo),**stats(combo)))
                curves.append(pd.DataFrame(dict(split=split,delay_h=delay,method=method,
                                               open_utc=block.index,equity_after_close=combo)))
                print(f"checked {split} delay={delay} {method}",flush=True)
    assert err<1e-9 and err_old<1e-9 and runs==56 and old_n==len(old_orders)
    tab=pd.DataFrame(summary)
    tab.to_csv(OUT/'replay.csv',index=False)
    pd.DataFrame(orders).to_csv(OUT/'simulated_orders.csv',index=False)
    pd.concat(curves).to_csv(OUT/'portfolio_equity.csv',index=False)
    report=dict(passed=True,version=bt.__version__,runs=runs,previous_orders_matched=old_n,
                max_absolute_equity_difference=err,max_prior_combo_equity_difference=err_old,
                max_normalized_fee_difference=err_comm,source=sha(Path(__file__)),
                hashes={p:sha(OUT/p) for p in ["replay.csv","simulated_orders.csv","portfolio_equity.csv"]})
    write(OUT/'backtrader_verification.json',report)
    print(report)
    print(tab[(tab.asset=="ALL") & (tab.delay_h==0)].round(3).to_string(index=False))


if __name__=='__main__':
    main()
