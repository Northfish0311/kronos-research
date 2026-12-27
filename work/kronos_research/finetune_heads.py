"""Fit Kronos-mini output heads on earlier closed data, then score fixed windows.

Backbone and tokenizer stay frozen. This is an exploratory retrospective test.
"""
import argparse
import datetime as dt
import gc
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from engine_cached import CachedEngine
from engine import COLS, file_hash


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


@torch.no_grad()
def extract(engine, data, jobs, context=400):
    all_h1=[];all_h2=[];all_t1=[];all_t2=[]
    from model.kronos import calc_time_stamps
    for asset,end in jobs:
        d=data[asset].iloc[end-context:end+1]
        if len(d)!=context+1:raise ValueError('Incomplete training example')
        values=d[COLS].to_numpy(np.float32)
        mean=values[:-1].mean(0);std=values[:-1].std(0)
        values=np.clip((values-mean)/(std+1e-5),-5,5)
        xt=torch.as_tensor(values[None],device=engine.device)
        tokens=engine.tokenizer.encode(xt,half=True)
        stamp=calc_time_stamps(pd.Series(pd.to_datetime(d.timestamp,utc=True))).values.astype(np.float32)
        stamp=torch.as_tensor(stamp[None,:-1],device=engine.device)
        t1,t2=tokens[0][:,-1:],tokens[1][:,-1:]
        _,hidden=engine.model.decode_s1(tokens[0][:,:-1],tokens[1][:,:-1],stamp)
        # Single query with the next first token, matching inference conditioning.
        layer=engine.model.dep_layer;att=layer.cross_attn
        q=engine.heads(att,att.q_proj(engine.model.embedding.emb_s1(t1)))
        k=engine.heads(att,att.k_proj(hidden));v=engine.heads(att,att.v_proj(hidden))
        a=F.scaled_dot_product_attention(q,k,v,is_causal=False,dropout_p=0.)
        a=a.transpose(1,2).contiguous().view(1,1,att.d_model)
        h2=layer.norm(hidden[:,-1:]+att.out_proj(a))
        all_h1.append(hidden[:,-1,:].cpu());all_h2.append(h2[:,0,:].cpu())
        all_t1.append(t1[:,0].cpu());all_t2.append(t2[:,0].cpu())
    return [torch.cat(v) for v in [all_h1,all_h2,all_t1,all_t2]]


def main(root,out):
    root=root.resolve();out.mkdir(parents=True,exist_ok=False)
    protocol=read(root/'protocol.json');data={}
    for asset in ['BTCUSDT','ETHUSDT']:
        p=root/'data'/(asset+'.csv')
        if file_hash(p)!=protocol['data_hashes'][asset]:raise ValueError('Data hash mismatch')
        data[asset]=pd.read_csv(p);data[asset]['timestamp']=pd.to_datetime(data[asset].timestamp,utc=True)
    val_start=min(j['end'] for j in protocol['windows'] if j['split']=='validation')
    test_start=min(j['end'] for j in protocol['windows'] if j['split']=='test')
    # Target is one closed hour. Reserve the last 90 days for retrospective evaluation.
    train=[(a,i) for i in range(400,val_start-120,48) for a in data]
    valid=[(a,i) for i in range(val_start,test_start-120,48) for a in data]
    plan=dict(train_examples=len(train),validation_examples=len(valid),train_end_exclusive=val_start-120,
        validation_start=val_start,validation_end_exclusive=test_start-120,test_start=test_start,
        context=400,stride=48,epochs=12,seed=271828,learning_rate=.0003,
        trainable='DualHead projection weights and biases only',protocol_sha256=file_hash(root/'protocol.json'),
        implementation_sha256=file_hash(Path(__file__)),note='Exploratory retrospective test; prior test metrics were already inspected.')
    write(out/'plan.json',plan)
    torch.manual_seed(plan['seed']);np.random.seed(plan['seed'])
    engine=CachedEngine('mini','cuda',threads=2)
    for p in list(engine.model.parameters())+list(engine.tokenizer.parameters()):p.requires_grad_(False)
    print('Extracting',len(train),'training and',len(valid),'validation examples',flush=True)
    tr=extract(engine,data,train);va=extract(engine,data,valid)
    head=engine.model.head
    for p in head.parameters():p.requires_grad_(True)
    opt=torch.optim.AdamW(head.parameters(),lr=plan['learning_rate'],weight_decay=.01)
    def loss(z,idx):
        h1,h2,t1,t2=[v[idx].to('cuda') for v in z]
        return (F.cross_entropy(head(h1),t1)+F.cross_entropy(head.cond_forward(h2),t2))/2
    best=float('inf');best_state=None;history=[]
    with torch.no_grad():base_val=float(loss(va,slice(None)).cpu())
    for epoch in range(plan['epochs']):
        perm=torch.randperm(len(tr[0]));head.train()
        for idx in perm.split(32):
            opt.zero_grad(set_to_none=True);l=loss(tr,idx);l.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.);opt.step()
        head.eval()
        with torch.no_grad():v=float(loss(va,slice(None)).cpu())
        history.append(dict(epoch=epoch+1,validation_cross_entropy=v))
        if v<best:
            best=v;best_state={k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
    head.load_state_dict(best_state);head.eval()
    torch.save(best_state,out/'head.pt')
    write(out/'training.json',dict(plan=plan,engine=engine.metadata,base_validation_cross_entropy=base_val,
        best_validation_cross_entropy=best,history=history,head_sha256=file_hash(out/'head.pt')))
    print('Head training completed',base_val,best,flush=True)
    # Same comparison windows and seeds as the existing SC8 raw benchmark.
    jobs=[j for j in protocol['comparison'] if j['asset'] in data]
    manifest=read(root/'comparison/mini.json')['cache_manifest']
    old={r['window']:r for r in manifest}
    rows=[];started=time.perf_counter()
    for n,j in enumerate(jobs):
        asset=j['asset'];end=j['end'];d=data[asset];x=d.iloc[end-400:end];y=d.iloc[end:end+120]
        seed=int(hashlib.sha256((asset+str(x.timestamp.iloc[-1])+str(protocol['seed'])).encode()).hexdigest()[:8],16)
        path=root/'cache'/old[j['id']]['file']
        if file_hash(path)!=old[j['id']]['sha256']:raise ValueError('Baseline cache changed')
        with np.load(path,allow_pickle=False) as f:
            meta=json.loads(str(f['metadata']));baseline=f['paths'][:,:,3].astype(float).mean(0)
        if meta['seed']!=seed or meta['samples']!=8:raise ValueError('Baseline seed mismatch')
        paths=engine.samples(x,y.timestamp,count=8,seed=seed,temperature=.7,decode_batch=2)
        np.savez_compressed(out/(j['id']+'.npz'),paths=paths)
        tuned=paths[:,:,3].astype(float).mean(0);truth=y.close.to_numpy(float);last=float(x.close.iloc[-1])
        def mape(p):return float(np.mean(np.abs(p-truth)/truth)*100)
        rows.append(dict(asset=asset,issued_at=j['issued_at'],seed=seed,base_mini=mape(baseline),
            finetuned=mape(tuned),flat=mape(np.full(120,last)),
            base_direction=bool(np.sign(baseline[-1]-last)==np.sign(truth[-1]-last)),
            tuned_direction=bool(np.sign(tuned[-1]-last)==np.sign(truth[-1]-last))))
        print(f'Evaluated {n+1}/{len(jobs)} {asset} elapsed {time.perf_counter()-started:.1f}s',flush=True)
    table=pd.DataFrame(rows);table.to_csv(out/'windows.csv',index=False)
    metrics={}
    for asset in ['ALL',*data]:
        t=table if asset=='ALL' else table[table.asset==asset]
        metrics[asset]={c:float(t[c].mean()) for c in ['base_mini','finetuned','flat','base_direction','tuned_direction']}
        metrics[asset]['windows']=len(t)
    result=dict(plan=plan,metrics=metrics,head_sha256=file_hash(out/'head.pt'),
        note='SC8 raw path MAPE on previously inspected test windows. Training only head parameters; future performance unverified.')
    write(out/'results.json',result);print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.root,a.out)
