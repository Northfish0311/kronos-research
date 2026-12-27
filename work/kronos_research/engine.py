"""Pinned local checkpoints; evaluation-mode KV cache with upstream parity checks.

Forecast tokens use the same causal attention and sampling as upstream. Only
repeated work is cached. Small/base rebuild their context when it slides at 512.
The tokenizer decoder still sees the entire final context, as in upstream.
"""
from __future__ import annotations
import hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault('HF_HUB_OFFLINE','1')
sys.path.insert(0,str(Path(__file__).parent/'vendor'))
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from model import Kronos, KronosTokenizer
from model.kronos import calc_time_stamps, sample_from_logits

COLS=['open','high','low','close','volume','amount']
PINS={
 'mini':('Kronos-mini','f4e68697d9d5aed55cef5c96aabc3376bcad9f81','Kronos-Tokenizer-2k','26966d0035065a0cae0ebad7af8ece35bc1fb51c',2048),
 'small':('Kronos-small','901c26c1332695a2a8f243eb2f37243a37bea320','Kronos-Tokenizer-base','0e0117387f39004a9016484a186a908917e22426',512),
 'base':('Kronos-base','2b554741eca47781b64468546e77fef3e85130e6','Kronos-Tokenizer-base','0e0117387f39004a9016484a186a908917e22426',512),
}
def file_hash(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def seed_all(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class Engine:
    def __init__(self,tag='mini',device='cpu',threads=2):
        torch.set_num_threads(threads)
        self.tag,self.device=tag,device
        model,rev,tok,trev,self.max_context=PINS[tag]
        hub=Path(os.environ.get('HF_HUB_CACHE',Path.home()/'.cache/huggingface/hub'))
        self.metadata=dict(model=model,revision=rev,tokenizer=tok,tokenizer_revision=trev,
                           max_context=self.max_context,device=device,torch=torch.__version__,threads=threads)
        def load(cls,name,revision):
            path=hub/f'models--NeoQuasar--{name}'/'snapshots'/revision
            obj=cls(**json.loads((path/'config.json').read_text()))
            obj.load_state_dict(load_file(str(path/'model.safetensors')),strict=True)
            self.metadata[name+'_sha256']=file_hash(path/'model.safetensors')
            return obj.to(device).eval()
        self.tokenizer=load(KronosTokenizer,tok,trev)
        self.model=load(Kronos,model,rev)
        self.cache=[]

    @staticmethod
    def heads(att,x):
        return x.view(x.shape[0],x.shape[1],att.n_heads,att.head_dim).transpose(1,2)

    @staticmethod
    def rope(att,q,k,offset):
        freq=torch.outer(torch.arange(offset,offset+q.shape[-2],device=q.device,
                         dtype=att.rotary.inv_freq.dtype),att.rotary.inv_freq)
        emb=torch.cat((freq,freq),dim=-1)[None,None,:,:]
        c,s=emb.cos(),emb.sin()
        return q*c+att.rotary._rotate_half(q)*s,k*c+att.rotary._rotate_half(k)*s

    def transformer(self,tokens,stamp,prefill=False):
        m=self.model
        x=m.embedding(tokens)+m.time_emb(stamp)
        x=m.token_drop(x)
        if prefill: self.cache=[]
        for i,layer in enumerate(m.transformer):
            att=layer.self_attn; norm=layer.norm1(x)
            q,k,v=[self.heads(att,proj(norm)) for proj in (att.q_proj,att.k_proj,att.v_proj)]
            offset=0 if prefill else self.cache[i][0].shape[-2]
            q,k=self.rope(att,q,k,offset)
            if not prefill:
                k=torch.cat((self.cache[i][0],k),dim=-2)
                v=torch.cat((self.cache[i][1],v),dim=-2)
                self.cache[i]=(k,v)
            else: self.cache.append((k,v))
            a=F.scaled_dot_product_attention(q,k,v,is_causal=prefill,dropout_p=0.0)
            a=a.transpose(1,2).contiguous().view(x.shape[0],x.shape[1],att.d_model)
            x=x+att.out_proj(a)
            x=x+layer.ffn(layer.norm2(x))
        h=m.norm(x)
        if prefill: self.hidden=h
        else: self.hidden=torch.cat((self.hidden,h),dim=1)
        return m.head(h[:,-1:,:])[:,-1,:]

    def expand(self,count):
        self.cache=[(k.expand(count,-1,-1,-1).contiguous(),v.expand(count,-1,-1,-1).contiguous()) for k,v in self.cache]
        self.hidden=self.hidden.expand(count,-1,-1).contiguous()

    def second(self,pre):
        # Upstream decode_s2 has a one-token query. Its rotary phase is zero
        # for BOTH query and keys, and its attention is noncausal in eval mode.
        layer=self.model.dep_layer; att=layer.cross_attn
        sibling=self.model.embedding.emb_s1(pre)
        q=self.heads(att,att.q_proj(sibling))
        k=self.heads(att,att.k_proj(self.hidden)); v=self.heads(att,att.v_proj(self.hidden))
        a=F.scaled_dot_product_attention(q,k,v,is_causal=False,dropout_p=0.0)
        a=a.transpose(1,2).contiguous().view(q.shape[0],1,att.d_model)
        h=layer.norm(self.hidden[:,-1:,:]+att.out_proj(a))
        return self.model.head.cond_forward(h)[:,-1,:]

    @torch.inference_mode()
    def samples(self,df,y_timestamp,count=64,seed=20261102,temperature=.7,top_p=.9,decode_batch=8):
        seed_all(seed)
        x=df[COLS].to_numpy(dtype=np.float32)
        mean,std=x.mean(axis=0),x.std(axis=0)
        x=np.clip((x-mean)/(std+1e-5),-5,5)
        xt=torch.as_tensor(x[None],device=self.device)
        stamps=calc_time_stamps(pd.Series(pd.to_datetime(df.timestamp,utc=True))).values.astype(np.float32)
        future=calc_time_stamps(pd.Series(pd.to_datetime(y_timestamp,utc=True))).values.astype(np.float32)
        stamp=torch.as_tensor(np.concatenate((stamps,future))[None],device=self.device)
        tokens=list(self.tokenizer.encode(xt,half=True))
        n,horizon=len(df),len(y_timestamp)
        logits=self.transformer(tokens,stamp[:,:n],prefill=True)
        self.expand(count)
        logits=logits.expand(count,-1).contiguous()
        tokens=[t.expand(count,-1).contiguous() for t in tokens]
        stamp=stamp.expand(count,-1,-1)
        for i in range(horizon):
            pre=sample_from_logits(logits,temperature=temperature,top_k=0,top_p=top_p)
            second=self.second(pre)
            post=sample_from_logits(second,temperature=temperature,top_k=0,top_p=top_p)
            tokens=[torch.cat((tokens[0],pre),dim=1),torch.cat((tokens[1],post),dim=1)]
            if i<horizon-1:
                length=n+i+1
                if length>self.max_context:
                    logits=self.transformer([t[:,-self.max_context:] for t in tokens],
                                            stamp[:,length-self.max_context:length],prefill=True)
                else:
                    logits=self.transformer([pre,post],stamp[:,length-1:length],prefill=False)
        # Decode in small batches to bound memory on the 2-GB GPU / local CPU.
        out=[]
        for start in range(0,count,decode_batch):
            z=self.tokenizer.decode([t[start:start+decode_batch,-self.max_context:].contiguous() for t in tokens],half=True)
            out.append(z[:,-horizon:].cpu().numpy())
        result=np.concatenate(out)*(std+1e-5)+mean
        if result.shape!=(count,horizon,6) or not np.isfinite(result).all():
            raise ValueError('Invalid generated sample array')
        return result

    @torch.inference_mode()
    def parity(self,seq_len=400,steps=5):
        """Independent full-forward logits at prefill and each cache step."""
        seed_all(1763)
        m=self.model
        a=torch.randint(0,1024,(2,seq_len+steps),device=self.device)
        b=torch.randint(0,1024,(2,seq_len+steps),device=self.device)
        stamps=torch.tensor([[0,12,1,15,5]],dtype=torch.float32,device=self.device).repeat(2,seq_len+steps,1)
        max_pre,max_post=0.,0.
        for i in range(steps):
            n=seq_len+i; start=max(0,n-self.max_context)
            ref,context=m.decode_s1(a[:,start:n],b[:,start:n],stamps[:,start:n])
            if i==0 or n>self.max_context:
                got=self.transformer([a[:,start:n],b[:,start:n]],stamps[:,start:n],prefill=True)
            else:
                got=self.transformer([a[:,n-1:n],b[:,n-1:n]],stamps[:,n-1:n])
            post_ref=m.decode_s2(context,a[:,n:n+1])[:,-1,:]
            post_got=self.second(a[:,n:n+1])
            torch.testing.assert_close(got,ref[:,-1,:],rtol=2e-4,atol=2e-4)
            torch.testing.assert_close(post_got,post_ref,rtol=2e-4,atol=2e-4)
            max_pre=max(max_pre,float((got-ref[:,-1,:]).abs().max()))
            max_post=max(max_post,float((post_got-post_ref).abs().max()))
        return dict(passed=True,steps=steps,start_length=seq_len,max_logit_error_s1=max_pre,max_logit_error_s2=max_post)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--model',default='mini');p.add_argument('--device',default='cpu')
    p.add_argument('--data',type=Path);p.add_argument('--count',type=int,default=64)
    args=p.parse_args(); e=Engine(args.model,args.device)
    print(json.dumps(e.metadata),flush=True)
    print(json.dumps(e.parity()),flush=True)
    if args.model!='mini': print(json.dumps(e.parity(510,5)),flush=True)
    if args.data:
        d=pd.read_csv(args.data).tail(520).reset_index(drop=True)
        t=time.perf_counter(); z=e.samples(d.iloc[:400],d.timestamp.iloc[400:],count=args.count)
        print(json.dumps(dict(shape=z.shape,seconds=time.perf_counter()-t,last_price=float(d.close.iloc[399]),forecast120=float(z[:,-1,3].mean()))),flush=True)
