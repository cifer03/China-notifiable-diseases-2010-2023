"""Extend the equal-window shape tests to every national outcome."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import chi2, false_discovery_control

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source))
from check import model_design
from monthly import fit, hac

env = pd.read_csv(source/'national_environment_2010_2023.csv', parse_dates=['date'])
cases = pd.read_csv(source/'national_input_population.csv', parse_dates=['date'])
contr = np.column_stack([-np.eye(4), np.eye(4)])
out = []
for cut in (2014,2015,2016,2017,2020):
    for spec in ('common_slopes','phase_slopes','no_weather'):
        d,x = model_design(env, cut, 3, spec)
        offset = d.date.dt.days_in_month.to_numpy()/(365.25/12)
        for disease,g in cases.groupby('disease'):
            y = g.set_index('date').loc[d.date].cases.to_numpy()
            beta,score=fit(y,x,offset)
            for width in (6,12):
                delta=contr@beta[:8]
                cov=contr@hac(score,width)[:8,:8]@contr.T
                cstat=delta@np.linalg.solve(cov,delta)
                out.append((cut,spec,width,disease,len(y),chi2.sf(cstat,4)))
out=pd.DataFrame(out,columns=['break_year','spec','hac','disease','months','shape_p'])
out['q_17_within_window']=out.groupby(['break_year','spec','hac']).shape_p.transform(false_discovery_control)
out.to_csv(Path(__file__).with_name('Table_S1_all_17_shape_tests.csv'),index=False)
