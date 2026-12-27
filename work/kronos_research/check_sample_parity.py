"""Same seed, same full forecast: upstream predictor vs cached engine."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from engine import Engine,seed_all,COLS
from model import KronosPredictor

root=Path(__file__).resolve().parents[2]/'outputs/kronos-two-year-2026-11-02'
d=pd.read_csv(root/'data/ETHUSDT.csv').iloc[:520].copy();d['timestamp']=pd.to_datetime(d.timestamp,utc=True)
e=Engine('mini','cpu',threads=1)
x=d.iloc[:400].reset_index(drop=True);y=d.timestamp.iloc[400:].reset_index(drop=True)
cached=e.samples(x,y,count=2,seed=17630)
p=KronosPredictor(e.model,e.tokenizer,device='cpu',max_context=2048)
seed_all(17630)
reference=p.predict(x[COLS],x.timestamp,y,pred_len=120,T=.7,top_p=.9,sample_count=2,verbose=False)
delta=np.abs(reference.to_numpy()-cached.mean(axis=0))
# Stochastic outcomes are identical for this fixed full-horizon probe;
# tolerances allow the different order of de-normalization and averaging.
np.testing.assert_allclose(reference.to_numpy(),cached.mean(axis=0),rtol=3e-5,atol=2e-3)
out=dict(passed=True,device='cpu',count=2,horizon=120,seed=17630,
         max_close_abs_error=float(delta[:,3].max()),max_relative_error=float(np.max(delta/np.maximum(1,np.abs(reference.to_numpy())))))
(root/'checks/full_sample_parity.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out))
