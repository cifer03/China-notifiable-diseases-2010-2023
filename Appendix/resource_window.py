from pathlib import Path
import sys
import pandas as pd
from scipy.stats import false_discovery_control
a=Path(__file__).resolve().parent
sys.path.insert(0,str(a/'analysis_inputs/scarlet_resource_decomposition'))
from analyze import common,KEY,DISEASES,RESOURCES,fit,prepare
r=pd.read_csv(a/'analysis_inputs/scarlet_resource_decomposition/resource_inputs.csv')
raw=pd.read_csv(a/'analysis_inputs/annual_17_five_models/model_input_original.csv')
lag=r.assign(year=r.year+1).rename(columns={v:v+'_lag1' for v in RESOURCES})
d=common(raw.drop(columns=['physicians_per_10k']).query('year>=2011'),DISEASES).merge(r,on=KEY,validate='many_to_one').merge(lag,on=KEY,validate='many_to_one')
assert len(d)==337*17
short=prepare().drop_duplicates(KEY)
rows=[];tests=[]
for prior in [False,True]:
 for trend in [False,True]:
  for resource in RESOURCES:
   b,t=fit(d,resource,prior,trend,limits=short[resource].quantile([.25,.75]))
   rows.extend(b);tests.append(t)
b=pd.DataFrame(rows);t=pd.DataFrame(tests)
b['q']=b.groupby(['prior_year','province_trends']).p.transform(false_discovery_control)
t['q']=t.groupby(['prior_year','province_trends']).p_global.transform(false_discovery_control)
b.to_csv(a/'Table_S14_resource_window_individual.csv',index=False);t.to_csv(a/'Table_S14_resource_window_joint.csv',index=False)
print(t[['resource','prior_year','province_trends','q']]);print(b.query("prior_year and province_trends and disease=='Scarlet fever' and exposure=='pm25' and resource=='physicians_per_10k'").to_string(index=False));print(b.query('prior_year and province_trends and q<.05')[['resource','disease','exposure','q']])
