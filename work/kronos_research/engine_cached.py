"""Further cache cross-attention K/V; identical full-forward parity contract."""
import torch
import torch.nn.functional as F
from engine import Engine

class CachedEngine(Engine):
    def transformer(self,tokens,stamp,prefill=False):
        logits=super().transformer(tokens,stamp,prefill)
        att=self.model.dep_layer.cross_attn
        h=self.hidden if prefill else self.hidden[:,-1:,:]
        k=self.heads(att,att.k_proj(h));v=self.heads(att,att.v_proj(h))
        if prefill:self.cross_k,self.cross_v=k,v
        else:
            self.cross_k=torch.cat((self.cross_k,k),dim=-2)
            self.cross_v=torch.cat((self.cross_v,v),dim=-2)
        return logits

    def expand(self,count):
        super().expand(count)
        self.cross_k=self.cross_k.expand(count,-1,-1,-1).contiguous()
        self.cross_v=self.cross_v.expand(count,-1,-1,-1).contiguous()

    def second(self,pre):
        layer=self.model.dep_layer;att=layer.cross_attn
        q=self.heads(att,att.q_proj(self.model.embedding.emb_s1(pre)))
        a=F.scaled_dot_product_attention(q,self.cross_k,self.cross_v,is_causal=False,dropout_p=0.)
        a=a.transpose(1,2).contiguous().view(q.shape[0],1,att.d_model)
        return self.model.head.cond_forward(layer.norm(self.hidden[:,-1:,:]+att.out_proj(a)))[:,-1,:]

if __name__=='__main__':
    import argparse,time,json,pandas as pd
    p=argparse.ArgumentParser();p.add_argument('--device',default='cpu');p.add_argument('--model',default='mini')
    p.add_argument('--count',type=int,default=8);p.add_argument('--data',required=True);a=p.parse_args()
    e=CachedEngine(a.model,a.device)
    print(json.dumps(e.parity()),flush=True)
    if a.model!='mini':print(json.dumps(e.parity(510,5)),flush=True)
    d=pd.read_csv(a.data).tail(520).reset_index(drop=True)
    t=time.perf_counter();z=e.samples(d.iloc[:400],d.timestamp.iloc[400:],count=a.count)
    print(json.dumps(dict(seconds=time.perf_counter()-t,shape=z.shape,mean120=float(z[:,-1,3].mean()))),flush=True)
