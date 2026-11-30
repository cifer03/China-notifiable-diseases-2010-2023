from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t
a=Path(__file__).resolve().parent
sys.path.insert(0,str((a/'analysis_inputs')/'scarlet_resource_decomposition'))
from analyze import prepare, RATE, ENV_NO_NO2, SOCIAL, RESOURCES, CORE, SCALE, fit_covariance
d=prepare().query("disease=='Scarlet fever'").copy()
assert len(d)==205
lo,hi=d[RESOURCES[0]].quantile([.25,.75])
d['capacity']=(d[RESOURCES[0]+'_lag1']-(hi+lo)/2)/(hi-lo)
d['period']=d.year.between(2020,2022).astype(float)
x=ENV_NO_NO2+SOCIAL+['capacity'];rows=[]
for e in CORE:
    d[e+'_x']=(d[e]-d.groupby('province_code')[e].transform('mean'))/SCALE[e]*d.capacity
    x.append(e+'_x')
d['pm']=(d.pm25-d.groupby('province_code').pm25.transform('mean'))/SCALE['pm25']
for name in ['pm','capacity','pm25_x']:
    d[name+'_period']=d[name]*d.period
d=d.assign(cases=d[RATE],population_10k=10,NO2_product='unused')
for name,sub,terms in [('published',d,x),('period comparison',d,x+['pm_period','capacity_period','pm25_x_period']),('excluding 2020-22',d[d.period==0],x)]:
    b,V=fit_covariance(sub,'cases',terms,province_trends=True)
    contrasts={'pooled':['pm25_x']} if name!='period comparison' else {'other years':['pm25_x'],'2020-22':['pm25_x','pm25_x_period'],'period ratio':['pm25_x_period']}
    for label,cols in contrasts.items():
        h=np.array([int(v in cols) for v in terms]);val=h@b;se=np.sqrt(h@V@h)
        rr,l,u=np.exp(val+t.ppf(.975,sub.province_code.nunique()-1)*se*np.array([0,-1,1]))
        rows.append(dict(model=name,contrast=label,n=len(sub),provinces=sub.province_code.nunique(),rr=rr,lo=l,hi=u))
s=pd.DataFrame(rows);s.to_csv(a/'Table_S13_period_check.csv',index=False);print(s)
