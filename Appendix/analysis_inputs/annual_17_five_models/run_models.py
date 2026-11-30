"""Use the expanded yearbook rates for an annual multi-disease comparison."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from annual_model import DOCTOR, ENV, HERE, SOCIAL, fit

KEY = ['province_code','year']
CORE = ['temperature_c','rh_proxy_pct','pm25']
ENV_NO_NO2 = [v for v in ENV if v!='NO2_298K']
DISEASES = ['Hepatitis C','Hepatitis B','Typhoid and paratyphoid','Brucellosis','Hepatitis E','Unclassified hepatitis','Syphilis','Haemorrhagic fever with renal syndrome',
            'Gonorrhoea','Scarlet fever','Hepatitis A','Malaria','Dysentery','Pertussis','Pulmonary tuberculosis','AIDS','Measles']


def prepare(source):
    wide = pd.read_csv(source)
    data = wide.loc[wide.disease.isin(DISEASES)].copy()
    data['log_gdp_per_capita']=np.log(data.gdp_per_capita_nominal)
    useful = [*KEY,'province','disease','analysis_candidate_rate','population_10k','audit_level','NO2_product',
              *ENV,*SOCIAL,DOCTOR]
    data = data[useful]
    assert data.disease.nunique()==len(DISEASES) and data[ENV+SOCIAL+[DOCTOR]].notna().all().all()
    assert not data.duplicated([*KEY,'disease']).any()
    data.to_csv(HERE/'model_input.csv',index=False,encoding='utf-8-sig')
    return data


def common(data, subset, positive=False):
    rows = data.loc[data.disease.isin(subset)&data.analysis_candidate_rate.notna()].copy()
    if positive:
        rows = rows.loc[rows.analysis_candidate_rate.gt(0)]
    valid = rows.groupby(KEY).disease.transform('size').eq(len(subset))
    return rows.loc[valid]


def run(data):
    main = common(data,DISEASES)
    early = main.loc[main.year.lt(2019)]
    specs = {
        'main_common_rates':(main,'rate_ppml',ENV_NO_NO2,False),
        'population_weighted':(main,'weighted_rate_ppml',ENV_NO_NO2,False),
        'province_trends':(main,'rate_ppml',ENV_NO_NO2,True),
        'exclude_2022_scan':(main.loc[main.year.ne(2022)],'rate_ppml',ENV_NO_NO2,False),
        'exclude_2020_2022':(main.loc[~main.year.between(2020,2022)],'rate_ppml',ENV_NO_NO2,False),
        'positive_rate_common':(common(data,DISEASES,positive=True),'log_rates',ENV_NO_NO2,False),
        'disease_specific_rates':(data.loc[data.analysis_candidate_rate.notna()],'rate_ppml',ENV_NO_NO2,False),
        'early_matched_without_NO2':(early,'rate_ppml',ENV_NO_NO2,False),
        'early_matched_with_NO2':(early,'rate_ppml',ENV,False),
        'sixteen_diseases_include_2014':(common(data,[d for d in DISEASES if d!='Hepatitis C']),
                                         'rate_ppml',ENV_NO_NO2,False),
    }
    rows,coverage=[],[]
    for scenario,(sample,method,exposure,trends) in specs.items():
        rates = sample.analysis_candidate_rate
        if method=='weighted_rate_ppml':
            # Equivalent to directly weighting the quasi-likelihood for rates by population.
            analysis = sample.assign(cases=rates*sample.population_10k/10)
        elif method=='rate_ppml':
            analysis = sample.assign(cases=rates,population_10k=10.)
        else:
            analysis = sample.assign(working_rate=rates)
        if 'NO2_298K' not in exposure:
            analysis = analysis.assign(NO2_product='NO2 not included')
        for disease,group in analysis.groupby('disease'):
            outcome='rates' if method=='log_rates' else 'cases'
            sta = list(fit(group,outcome,exposure+SOCIAL+[DOCTOR],province_trends=trends))
            rows.extend(dict(scenario=scenario,disease=disease,method=method,**r)
                        for r in sta if r['variable'] in exposure)
            coverage.extend(dict(scenario=scenario,disease=disease,year=y,n=len(g),
                                 numeric_zero=g.analysis_candidate_rate.eq(0).sum())
                            for y,g in group.groupby('year'))
    estimates=pd.DataFrame(rows)
    estimates['family']=np.where(estimates.variable.isin(CORE),'core three','additional exposures')
    estimates['BH_q']=estimates.groupby(['scenario','family']).p.transform(false_discovery_control)
    assert not estimates.duplicated(['scenario','disease','variable']).any()
    estimates.to_csv(HERE/'model_estimates.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coverage).to_csv(HERE/'analysis_sample_coverage.csv',index=False,encoding='utf-8-sig')
    print(estimates[estimates.BH_q.lt(.05)].round(4).to_string(index=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source',type=Path)
    args = p.parse_args()
    run(prepare(args.source) if args.source else pd.read_csv(HERE/'model_input.csv'))
