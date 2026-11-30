"""Calendar-quarter composition of the fitted seasonal profile, standard 365-day year."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
a=Path(__file__).resolve().parent
src=a.parent/'plot/source'
sys.path.insert(0,str(src))
from check import model_design
from monthly import fit,hac,harmonics
env=pd.read_csv(src/'national_environment_2010_2023.csv',parse_dates=['date'])
cases=pd.read_csv(src/'national_input_population.csv',parse_dates=['date'])
basis=harmonics(np.arange(1,13))
days=np.array([31,28,31,30,31,30,31,31,30,31,30,31])
rows=[]
for mode in ['common_slopes','no_weather']:
 dates,x=model_design(env,2020,3,mode)
 offset=dates.date.dt.days_in_month.to_numpy()/(365.25/12)
 output=[]; scores=[]
 for disease,g in cases.groupby('disease'):
  b,u=fit(g.set_index('date').loc[dates.date].cases.to_numpy(),x,offset)
  shares=[];grad=[]
  for j in [0,1]:
   weights=days*np.exp(basis@b[j*4:j*4+4]);w=weights/weights.sum()
   shares.append(100*w.reshape(4,3).sum(1))
   grad.append(100*(w[:,None]*(basis-w@basis)).reshape(4,3,4).sum(1))
  delta=shares[1]-shares[0]
  assert abs(delta.sum())<1e-9
  J=np.column_stack([-grad[0],grad[1]])
  scores.append(u[:,:8]@J.T)
  output.extend(dict(disease=disease,quarter=k+1,model=mode,before=shares[0][k],during=shares[1][k],change=delta[k]) for k in range(4))
 V=hac(np.column_stack(scores),6);se=np.sqrt(np.diag(V))
 R=V/np.outer(se,se);ev,Q=np.linalg.eigh(R)
 assert ev.min()>-1e-8
 sim=np.random.default_rng(2026).standard_normal((50000,len(se)))@(Q*np.sqrt(ev.clip(min=0))).T
 crit=np.quantile(abs(sim).max(1),.95)
 for row,e in zip(output,se):
  row.update(lower=row['change']-crit*e,upper=row['change']+crit*e)
 rows+=output
d=pd.DataFrame(rows);d.to_csv(a/'Table_S17_quarter_shares.csv',index=False)
print(d.query('lower>0 or upper<0').round(2).to_string(index=False))
print(d.query("model=='common_slopes' and disease in ['Measles','Dysentery','Haemorrhagic fever with renal syndrome']").round(2).to_string(index=False))
