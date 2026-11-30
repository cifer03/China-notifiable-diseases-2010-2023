"""Estimate resource modification of environmental associations across 17 diseases."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

from annual_model import SCALE, SOCIAL, fit_covariance
from run_models import CORE, DISEASES, ENV_NO_NO2, KEY, common

ROOT = Path(__file__).resolve().parent
RATE = 'analysis_candidate_rate'
RESOURCES = ['physicians_per_10k','nurses_per_10k','beds_per_10k','visits_per_resident']


def prepare():
    data = pd.read_csv(ROOT/'model_input_with_candidate.csv')
    resources = pd.read_csv(ROOT/'resource_inputs.csv')
    lagged = resources.assign(year=resources.year+1).rename(columns={r:r+'_lag1' for r in RESOURCES})
    resource_panel = resources.merge(lagged,on=KEY,how='left',validate='one_to_one')
    physicians = data[KEY+['physicians_per_10k']].drop_duplicates().merge(resources,on=KEY,validate='one_to_one')
    np.testing.assert_allclose(physicians.physicians_per_10k_x, physicians.physicians_per_10k_y)
    sample = common(data.drop(columns=['physicians_per_10k']).loc[data.year.ge(2017)],DISEASES)
    sample = sample.merge(resource_panel,on=KEY,validate='many_to_one')
    assert sample[RESOURCES+[x+'_lag1' for x in RESOURCES]].notna().all().all()
    assert sample.province_code.nunique()==31
    return sample


def fit(data, resource, prior, trend, diseases=DISEASES, limits=None):
    frame = data.copy()
    dedup = frame.drop_duplicates(KEY)
    lo, hi = dedup[resource].quantile([.25,.75]) if limits is None else limits
    iqr = hi-lo
    assert iqr>0
    modifier = resource+'_lag1' if prior else resource
    frame['capacity'] = (frame[modifier]-(lo+hi)/2)/iqr
    cross = []
    for exposure in CORE:
        col = exposure+'_capacity'
        mean = frame.groupby('province_code')[exposure].transform('mean')
        frame[col] = (frame[exposure]-mean)/SCALE[exposure]*frame.capacity
        cross.append(col)
    variables = ENV_NO_NO2+SOCIAL+['capacity']+cross
    rows, all_beta, all_scores = [], [], []
    for disease in diseases:
        subset = frame.loc[frame.disease.eq(disease)].sort_values(KEY).assign(
            NO2_product='not used',cases=lambda x:x[RATE],population_10k=10)
        beta, scores = fit_covariance(subset,'cases',variables,province_trends=trend,return_influence=True)
        b, influence = beta[-len(cross):], scores[:,-len(cross):]
        se = np.linalg.norm(influence,axis=0)
        assert np.all(se>0)
        df = len(scores)-1
        for v, coef, error in zip(CORE,b,se,strict=True):
            rr, lower, upper = np.exp(coef+t.ppf(.975,df)*error*np.array([0,-1,1]))
            rows.append(dict(resource=resource, prior_year=prior, province_trends=trend, disease=disease,
                             exposure=v,n=len(subset),provinces=len(scores),low=lo,high=hi,
                             ratio_of_rate_ratios=rr,lower_95=lower,upper_95=upper,
                             p=2*t.sf(abs(coef/error),df)))
        all_beta.extend(b)
        all_scores.extend(influence.T)
    b, score = np.array(all_beta), np.column_stack(all_scores)
    se = np.linalg.norm(score,axis=0)
    draws = np.random.default_rng(26).choice([-1.,1.],size=(12000,score.shape[0]))
    maximum = np.abs(draws@(score/se)).max(axis=1)
    stat = abs(b/se)
    p_global = (1+np.count_nonzero(maximum>=stat.max()))/(1+len(maximum))
    for row, test in zip(rows,stat,strict=True):
        row['p_max_51'] = (1+np.count_nonzero(maximum>=test))/(1+len(maximum))
    return rows, dict(resource=resource, prior_year=prior, province_trends=trend,
                      p_global=p_global, leading_disease=rows[stat.argmax()]['disease'],
                      leading_exposure=rows[stat.argmax()]['exposure'])


def run():
    data = prepare()
    results, tests = [], []
    for prior, trend in [(False,False),(False,True),(True,False),(True,True)]:
        for resource in RESOURCES:
            rows, test = fit(data,resource,prior,trend)
            results.extend(rows)
            tests.append(test)
    result = pd.DataFrame(results)
    table = pd.DataFrame(tests)
    result['q_within_resource'] = result.groupby(['resource','prior_year','province_trends']).p.transform(
        false_discovery_control)
    result['q_across_resources'] = result.groupby(['prior_year','province_trends']).p.transform(
        false_discovery_control)
    table['q_resource_global'] = table.groupby(['prior_year','province_trends']).p_global.transform(
        false_discovery_control)
    result.to_csv(ROOT/'interactions.csv',index=False,encoding='utf-8-sig')
    table.to_csv(ROOT/'global_tests.csv',index=False,encoding='utf-8-sig')
    data[KEY+['province']].drop_duplicates().to_csv(ROOT/'common_sample.csv',index=False,encoding='utf-8-sig')
    doctor = RESOURCES[0]
    limits = data.drop_duplicates(KEY)[doctor].quantile([.25,.75])
    scarlet = data.loc[data.disease.eq('Scarlet fever')]
    omission_rows = []
    for prior in [False, True]:
        for trend in [False, True]:
            for year in sorted(scarlet.year.unique()):
                rows, _ = fit(scarlet.loc[scarlet.year.ne(year)], doctor, prior, trend,
                              diseases=['Scarlet fever'], limits=limits)
                omission_rows.extend(dict(omitted_year=year, **row) for row in rows)
    pd.DataFrame(omission_rows).drop(columns='p_max_51').to_csv(
        ROOT/'scarlet_omit_year.csv',index=False,encoding='utf-8-sig')
    print(table.round(4).to_string(index=False))
    print(result[result.q_across_resources.lt(.05)].round(4).to_string(index=False))


if __name__ == '__main__':
    run()
