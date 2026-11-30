"""Matched-season windows and pre-pandemic time-placebos for national notifications."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control

from monthly import SCALE, fit, hac, harmonics, prepare

HERE = Path(__file__).resolve().parent
EXPOSURES = ['temperature_c', 'humidity_proxy_pct', 'pm25', 'precipitation_mm']
DISEASES = ['Measles', 'Dysentery']


def model_design(panel, cut, span, mode):
    weather = EXPOSURES if mode != 'no_weather' else []
    data = prepare(panel, weather)
    data[weather] = (data[weather] + data[weather].shift()) / 2
    start = cut - span
    data = data.loc[data.year.between(start, cut+2)].dropna().reset_index(drop=True)
    assert len(data) == 12*(span+3) - int(start == 2010 and bool(weather))
    later = data.year.ge(cut).to_numpy()
    basis = harmonics(data.month)
    x = [basis * (~later)[:, None], basis * later[:, None], pd.get_dummies(data.year,dtype=float).to_numpy()]
    if mode == 'common_slopes':
        x.append(data[weather].to_numpy())
    if mode == 'phase_slopes':
        z = data[weather[:-1]].to_numpy()
        x.extend([z * (~later)[:,None], z*later[:,None], data[[weather[-1]]].to_numpy()])
    return data, np.column_stack(x)


def amplitude(beta, cov, seed):
    """Project a joint 95% max-T region for monthly pair differences to seasonal ranges."""
    months=harmonics(np.arange(1,13))
    a,b=np.array(list(combinations(range(12),2))).T
    differences=months[a]-months[b]
    # Include both signs, as a season's range is the maximum ordered difference.
    d=np.vstack([differences,-differences])
    z=np.zeros_like(d)
    design=np.block([[d,z],[z,d]])
    center=design@beta[:8]
    covariance=cov[:8,:8]
    eig,axes=np.linalg.eigh(covariance)
    assert eig.min()>-1e-9
    root=axes*np.sqrt(np.maximum(0.,eig))
    mapped=design@root
    se=np.linalg.norm(mapped,axis=1)
    draws=np.random.default_rng(seed).standard_normal((12000,8))
    multiplier=np.quantile(np.abs(draws@(mapped/se[:,None]).T).max(axis=1),.95)
    width=multiplier*se
    bounds=[]
    for c,w in zip(np.split(center,2),np.split(width,2),strict=True):
        bounds.append((c.max(),max(0.,(c-w).max()),(c+w).max()))
    (pre,pre_lo,pre_hi),(post,post_lo,post_hi)=bounds
    return dict(pre_peak_trough=np.exp(pre), post_peak_trough=np.exp(post),
                peak_trough_ratio_post_vs_pre=np.exp(post-pre),
                projected_lower=np.exp(post_lo-pre_hi),projected_upper=np.exp(post_hi-pre_lo))


def run():
    environments=pd.read_csv(HERE/'national_environment_2010_2023.csv',parse_dates=['date'])
    notifications=pd.read_csv(HERE/'national_input_population.csv',parse_dates=['date'])
    individuals=notifications[notifications.disease.isin(DISEASES)]
    out=[]
    for cut, span in [(2014,3),(2015,3),(2016,3),(2017,3),(2020,3),(2020,10)]:
        for mode in ('common_slopes','phase_slopes','no_weather'):
            date,x=model_design(environments,cut,span,mode)
            offset=date.date.dt.days_in_month.to_numpy()/(365.25/12)
            for illness,data in individuals.groupby('disease'):
                y=data.set_index('date').loc[date.date].cases.to_numpy()
                beta,scores=fit(y,x,offset)
                for bandwidth in (6,12):
                    cov=hac(scores,bandwidth)
                    contrast=np.column_stack([-np.eye(4),np.eye(4)])
                    delta=contrast@beta[:8]
                    dcov=contrast@cov[:8,:8]@contrast.T
                    p=chi2.sf(delta@np.linalg.solve(dcov,delta),4)
                    out.append(dict(disease=illness,break_year=cut,pre_years=span,post_years=3,
                                    months=len(date),spec=mode,hac=bandwidth,shape_p=p)
                               |amplitude(beta,cov,26))
    result=pd.DataFrame(out)
    result['shape_q_placebo_family']=np.nan
    eligible=result.break_year.lt(2020)
    result.loc[eligible,'shape_q_placebo_family']=result.loc[eligible].groupby(
        ['spec','hac']).shape_p.transform(false_discovery_control)
    result.to_csv(HERE/'seasonal_window_results.csv',index=False,encoding='utf-8-sig')
    common=pd.read_csv(HERE/'common_samples.csv')
    use=common[common['sample'].isin(['original_yearbook','including_2014_candidate'])].copy()
    key=['province_code','province','year']
    provinces=use[['province_code','province']].drop_duplicates()
    grid=provinces.merge(pd.DataFrame({'year':range(2011,2024)}),how='cross')
    wide=use.assign(included=1).pivot(index=key,columns='sample',values='included').reset_index()
    grid=grid.merge(wide,on=key,how='left',validate='one_to_one').fillna(0).sort_values(key)
    assert len(grid)==403 and grid.original_yearbook.sum()==337 and grid.including_2014_candidate.sum()==364
    grid.to_csv(HERE/'common_panel_coverage.csv',index=False,encoding='utf-8-sig')


if __name__=='__main__':
    run()
