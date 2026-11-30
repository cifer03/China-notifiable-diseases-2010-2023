from pathlib import Path
import sys
import numpy as np
import pandas as pd
a=Path(__file__).resolve().parent
src=a.parent/'plot/source'
sys.path.insert(0,str(src))
from check import model_design,amplitude
from monthly import hac,fit
d=pd.read_csv(a/'analysis_inputs/annual_17_five_models/model_input_original.csv')
r='analysis_candidate_rate'
d=d[d.year.between(2017,2022)]
assert not d.duplicated(['province','disease','year']).any()
g=d.assign(window=np.where(d.year<2020,'early','late')).groupby(['disease','province','window'])[r].agg(['mean','count']).unstack()
for w in ['early','late']:g.loc[g[('count',w)]!=3,('mean',w)]=np.nan
delta=(g['mean']['late']-g['mean']['early']).round(8)
grid=pd.MultiIndex.from_product([d.disease.unique(),d.province.unique()],names=['disease','province'])
out=g['mean'].reindex(grid).assign(change=delta)
out.to_csv(a/'Table_S16_provinces.csv')
rows=[]
for ill,tab in out.groupby(level='disease'):
 v=tab.change.dropna();rows.append(dict(disease=ill,n=len(v),lower=sum(v<0),equal=sum(v==0),higher=sum(v>0),median=v.median()))
s=pd.DataFrame(rows);s.to_csv(a/'Table_S16_summary.csv',index=False);print(s.to_string(index=False),flush=True)
env=pd.read_csv(src/'national_environment_2010_2023.csv',parse_dates=['date'])
cases=pd.read_csv(src/'national_input_population.csv',parse_dates=['date'])
rows=[]
for cut,span in [(2014,3),(2015,3),(2016,3),(2017,3),(2020,3),(2020,10)]:
 for mode in ['common_slopes','phase_slopes','no_weather']:
  dates,x=model_design(env,cut,span,mode)
  offset=dates.date.dt.days_in_month.to_numpy()/(365.25/12)
  for ill,tab in cases.groupby('disease'):
   b,scores=fit(tab.set_index('date').loc[dates.date].cases.to_numpy(),x,offset)
   for bw in [6,12]:
    rows.append(dict(disease=ill,break_year=cut,pre_years=span,spec=mode,hac=bw,**amplitude(b,hac(scores,bw),26)))
res=pd.DataFrame(rows);res.to_csv(a/'Table_S15_amplitudes.csv',index=False)
main=res.query("break_year==2020 and pre_years==3 and spec=='common_slopes' and hac==6");print(main.to_string(index=False))
old=pd.read_csv(a/'Table_S1_seasonal_window_results.csv')
keys=['disease','break_year','pre_years','spec','hac'];over=old.merge(res,on=keys);assert len(over)==len(old)
for col in ['peak_trough_ratio_post_vs_pre','projected_lower','projected_upper']:np.testing.assert_allclose(over[col+'_x'],over[col+'_y'],rtol=1e-6)
