"""Per-asset DualHead tuning and fair evaluation on previously seen historical windows."""
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from series_common import ASSETS,DIR,OLD,PROTOCOL,DATES,frames,load,sha,write,seed_for,prediction,score,save

P=load(DIR/"amendment.json")["07"]
MODEL={"mini":"a7d5f37e2e9fbd9891f7d7d4f72574512dd1f704fee14223e0a8cd0fbf54197c",
 "small":"b082dfcbd8e8c142a725c8bbb99781802f38fec81210e13479effb32b3c3e020",
 "base":"abff193acab6db1a0368e9773e75799d11403b6d054ee6d5f0a11aeabc5f4b83"}
TOK={"Kronos-Tokenizer-base":"59d85f6af76a2c3b8240ea06cb21db4213b4eeca053f246b23e29cf832fc6bee",
     "Kronos-Tokenizer-2k":"b97ec46b3b72160509e289183eaf7bdf5f0dac5bb9b49522f6d46638a99a8717"}


def reference(tag,a,t,data):
    idx=data[a].index.get_loc(t)
    task=f"compare_{idx}_{a}"
    item=next(j for j in load(OLD/"comparison"/(tag+".json"))["cache_manifest"] if j["window"]==task)
    path=OLD/"cache"/item["file"]
    assert sha(path)==item["sha256"]
    with np.load(path,allow_pickle=False) as f:
        z=f["paths"]
        m=json.loads(str(f["metadata"]))
    assert z.shape==(8,120,6) and np.isfinite(z).all() and (z[:,:,3]>0).all()
    assert (m["asset"],m["end"],m["seed"],m["samples"])==(a,idx,seed_for(a,t),8)
    assert (m["temperature"],m["top_p"],m["lookback"],m["horizon"])==(.7,.9,400,120)
    assert m["data_sha256"]==PROTOCOL["data_hashes"][a]
    tok="Kronos-Tokenizer-2k" if tag=="mini" else "Kronos-Tokenizer-base"
    e=m["engine"]
    assert e["tokenizer"]==tok and e["model"]=="Kronos-"+tag
    assert e["max_context"]==(2048 if tag=="mini" else 512)
    assert e[tok+"_sha256"]==TOK[tok] and e["Kronos-"+tag+"_sha256"]==MODEL[tag]
    return z[:,:,3].astype(float)


def digest(state):
    h=hashlib.sha256()
    for name,v in sorted(state.items()):
        h.update(name.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train(tag):
    import torch
    import torch.nn.functional as nnf
    from safetensors.torch import save_file
    from engine_cached import CachedEngine
    from finetune_heads import extract
    dest=DIR/("07_"+tag)
    tmp=dest/"raw"
    tmp.mkdir(parents=True,exist_ok=True)
    gpu=CachedEngine(tag,"cuda",threads=2)
    assert gpu.metadata["Kronos-"+tag+"_sha256"]==MODEL[tag]
    assert gpu.metadata["Kronos-Tokenizer-base_sha256"]==TOK["Kronos-Tokenizer-base"]
    parity=[gpu.parity(),gpu.parity(510,5)]
    assert all(v["passed"] for v in parity)
    data=frames()
    torch.cuda.reset_peak_memory_stats()
    for p in [*gpu.model.parameters(),*gpu.tokenizer.parameters()]:p.requires_grad_(False)
    head=gpu.model.head
    for p in head.parameters():p.requires_grad_(True)
    def snapshot():
        return {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    original=snapshot()
    first=min(w["end"] for w in PROTOCOL["windows"] if w["split"]=="validation")
    last=min(w["end"] for w in PROTOCOL["windows"] if w["split"]=="test")
    report=dict(tag=tag,parity=parity,engine=gpu.metadata,trainable=sum(p.numel() for p in head.parameters()),
        total=sum(p.numel() for p in gpu.model.parameters()),initial_head=digest(original),assets={},
        plan=sha(DIR/"amendment.json"),source=sha(Path(__file__)))
    for asset in ASSETS:
        torch.manual_seed(P["seed"])
        head.load_state_dict(original)
        tr=[(asset,i) for i in range(400,first-120,P["stride"])]
        va=[(asset,i) for i in range(first,last-120,P["stride"])]
        dates=data[asset].index
        assert dates[tr[-1][1]]+pd.Timedelta(hours=1)<=dates[va[0][1]]
        assert dates[va[-1][1]]+pd.Timedelta(hours=1)<=DATES["old"][0]
        print(tag,asset,"extracting",len(tr),len(va),flush=True)
        x=extract(gpu,data,tr)
        v=extract(gpu,data,va)
        assert [len(x[0]),len(v[0])]==[265,43]
        opt=torch.optim.AdamW(head.parameters(),lr=P["lr"],weight_decay=.01)
        def loss(t,idx):
            h1,h2,t1,t2=[y[idx].to("cuda") for y in t]
            return (nnf.cross_entropy(head(h1),t1)+nnf.cross_entropy(head.cond_forward(h2),t2))*.5
        with torch.no_grad():
            start=float(loss(v,slice(None)).cpu())
        history=[start]
        best=1e20
        for epoch in range(1,P["epochs"]+1):
            head.train()
            for idx in torch.randperm(len(tr)).split(32):
                opt.zero_grad(set_to_none=True)
                val=loss(x,idx)
                val.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
                opt.step()
            head.eval()
            with torch.no_grad(): value=float(loss(v,slice(None)).cpu())
            assert np.isfinite(value)
            history.append(value)
            if value<best:
                best=value
                trained=snapshot()
        best_epoch=int(np.argmin(history[1:]))+1
        chosen=int(np.argmin(history))
        assert chosen in [0,best_epoch] and digest(trained)!=digest(original)
        path=tmp/(asset+".safetensors")
        save_file(trained,str(path))
        report["assets"][asset]=dict(train=len(tr),validation=len(va),train_last_due=str(dates[tr[-1][1]+1]),
              validation_last_due=str(dates[va[-1][1]+1]),validation_losses=history,selected_epoch=chosen,
              best_nonzero=best_epoch,trained_head=digest(trained),weight_sha256=sha(path))
        print(asset,"base",round(start,5),"best trained",round(best,5),"selected",chosen,flush=True)
    report["peak_allocated_mib"]=round(torch.cuda.max_memory_allocated()/2**20,1)
    print("PyTorch peak allocated MiB",report["peak_allocated_mib"],flush=True)
    write(tmp/"training.json",report)


def compare(tag):
    import torch
    from engine_cached import CachedEngine
    from safetensors.torch import load_file
    folder="07_"+tag
    dest=DIR/folder
    info=load(dest/"raw/training.json")
    assert info["source"]==sha(Path(__file__)) and info["plan"]==sha(DIR/"amendment.json")
    model=CachedEngine(tag,"cuda",threads=2)
    assert model.metadata==info["engine"] and digest(model.model.head.state_dict())==info["initial_head"]
    data=frames()
    (dest/"samples").mkdir(exist_ok=True)
    checks=[]
    rows=[]
    started=time.monotonic()
    for asset in ASSETS:
        conf=info["assets"][asset]
        p=dest/"raw"/(asset+".safetensors")
        assert sha(p)==conf["weight_sha256"]
        weights=load_file(str(p))
        assert digest(weights)==conf["trained_head"]
        model.model.head.load_state_dict(weights)
        model.model.eval()
        for t in DATES["old"]:
            idx=data[asset].index.get_loc(t)
            ctx=data[asset].iloc[idx-400:idx].reset_index(drop=True)
            future=pd.date_range(t,periods=120,freq="h")
            anchor=float(ctx.close.iloc[-1])
            seed=seed_for(asset,t)
            price=reference(tag,asset,t,data).mean(0)
            sig=dict(asset=asset,tag=tag,issued_at=str(t),seed=seed,weight=conf["trained_head"],
                     input_sha256=hashlib.sha256(ctx.to_csv(index=False).encode()).hexdigest(),
                     source=info["source"],n=8,T=.7,top_p=.9)
            f=dest/"samples"/(asset+t.strftime("_%Y%m%d.npz"))
            if not f.exists():
                z=model.samples(ctx,future,count=8,seed=seed,temperature=.7,top_p=.9,decode_batch=2)
                np.savez_compressed(f,metadata=json.dumps(sig),closes=z[:,:,3])
            with np.load(f,allow_pickle=False) as obj:
                assert json.loads(str(obj["metadata"]))==sig
                cand=obj["closes"].astype(float)
            assert cand.shape==(8,120) and np.isfinite(cand).all() and (cand>0).all()
            truth=data[asset].close.iloc[idx:idx+120].to_numpy(float)
            candidate=cand.mean(0)
            chosen=candidate if conf["selected_epoch"] else price
            checks.append(dict(file=f.name,sha256=sha(f)))
            for key,arr in dict(flat=np.full(120,anchor),raw=price,trained=candidate,selected=chosen).items():
                rows.append(dict(split="old",asset=asset,issued_at=t,h=120,anchor=anchor,actual=truth[-1],
                       method=key,predicted=arr[-1],ape=100*abs(arr[-1]-truth[-1])/truth[-1],
                       path_mape=100*np.mean(abs(arr-truth)/truth),
                       hit=np.nan if arr[-1]==anchor else int((arr[-1]-anchor)*(truth[-1]-anchor)>0)))
            if len(checks)%3==0 or len(checks)==1:
                print(tag,len(checks),"/36",round(time.monotonic()-started,1),"s",flush=True)
    table=pd.DataFrame(rows)
    metrics=score(table,"raw",aggregate=False)
    for i,r in metrics.iterrows():
        u=table[table.method==r.method]
        metrics.loc[i,"path_mape"]=(u if r.asset=="ALL" else u[u.asset==r.asset]).path_mape.mean()
    save(folder,__file__,{"windows.csv":table,"metrics.csv":metrics},{"training.json":info,"samples.json":checks},
         dict(tag=tag,matched=36,SC=8,amendment=sha(DIR/"amendment.json")))
    print(metrics.round(4).to_string(index=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tag",choices=["small","base"])
    p.add_argument("mode",choices=["train","compare"])
    a=p.parse_args()
    (train if a.mode=="train" else compare)(a.tag)
