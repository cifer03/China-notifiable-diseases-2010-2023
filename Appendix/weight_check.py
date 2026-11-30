from pathlib import Path
from itertools import combinations
import sys
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
a=Path(__file__).resolve().parent
root=(a/'analysis_inputs')
sys.path.insert(0,str(root/'transmission_national'))
from groups import GROUPS, DISEASES, assemble, COVARS, RATE, CORE, KEY, fit_covariance
d=assemble(pd.read_csv(root/'annual_17_five_models/model_input_original.csv'))
global_rows=[]; groups=[]
for weighted in [False,True]:
    coef=[]; scores=[]
    for disease in DISEASES:
        f=d[d.disease==disease].sort_values(KEY).copy()
        assert len(f)==337 and f.province_code.nunique()==31
        w=f.population_10k/10 if weighted else 1
        f=f.assign(cases=f[RATE]*w,population_10k=w*10,NO2_product='unused')
        b,s=fit_covariance(f,'cases',COVARS,return_influence=True)
        coef.append(b); scores.append(s)
    b=np.stack(coef); s=np.stack(scores)
    rng=np.random.default_rng(26).choice([-1.,1.],size=(12000,31))
    refs=[]; tmp=[]
    for exp in CORE:
        k=COVARS.index(exp)
        vals=b[:,k]; inf=s[:,:,k]
        for level in ['diseases','groups']:
            if level=='groups':
                ix=[[DISEASES.index(x) for x in members] for members in GROUPS.values()]
                vals=np.array([vals[g].mean() for g in ix]); inf=np.stack([inf[g].mean(0) for g in ix])
            i,j=np.array(list(combinations(range(len(vals)),2))).T
            delta=vals[i]-vals[j]; U=inf[i]-inf[j]; se=np.linalg.norm(U,axis=1)
            ref=np.abs(rng@(U/se[:,None]).T)
            if level=='diseases':
                p=(1+(ref.max(1)>=np.max(np.abs(delta/se))).sum())/12001
                global_rows.append(dict(weighted=weighted,exposure=exp,p=p))
            else:
                refs.append(ref.max(1))
                tmp.extend((exp,list(GROUPS)[l],list(GROUPS)[r],v,e) for l,r,v,e in zip(i,j,delta,se))
    crit=np.quantile(np.maximum.reduce(refs),.95)
    for exp,l,r,v,e in tmp:
        groups.append(dict(weighted=weighted,exposure=exp,first=l,second=r,rr=np.exp(v),lo=np.exp(v-crit*e),hi=np.exp(v+crit*e)))
g=pd.DataFrame(global_rows);g['q']=g.groupby('weighted').p.transform(false_discovery_control)
g.to_csv(a/'Table_S12_weighted_global.csv',index=False)
c=pd.DataFrame(groups);c.to_csv(a/'Table_S12_group_contrasts.csv',index=False)
print(g);print(c.query("exposure=='temperature_c' and first=='Enteric' and second.str.startswith('Blood')",engine='python'))
