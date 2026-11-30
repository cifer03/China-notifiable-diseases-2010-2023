"""Fit four association models to a harmonised sample and backtest gradient boosting."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import false_discovery_control, t

from annual_model import DOCTOR, SCALE, SOCIAL, fit_covariance
from backtest import evaluate
from run_models import CORE, DISEASES, ENV_NO_NO2, KEY, common

ROOT = Path(__file__).resolve().parent
RATE = 'analysis_candidate_rate'
COVARS = ENV_NO_NO2+SOCIAL+[DOCTOR,'log_population']
RESOURCES = ['beds_per_10k','nurses_per_10k','visits_per_resident']
LAGS = [v+'_lag1' for v in CORE]
SCALE.update({lag:SCALE[v] for v,lag in zip(CORE,LAGS,strict=True)})


def ols(frame, terms):
    fixed = pd.get_dummies(frame[KEY].astype(str), columns=KEY, dtype=float).to_numpy()
    _, r, order = qr(fixed, mode='economic', pivoting=True)
    rank = np.linalg.matrix_rank(r)
    x = np.column_stack([fixed[:,order[:rank]],frame[terms].div([SCALE.get(v,1) for v in terms])])
    assert np.linalg.matrix_rank(x)==x.shape[1]
    y = np.log1p(frame[RATE].to_numpy())
    bread = np.linalg.pinv(x)
    beta = bread @ y
    provinces = frame.province_code.to_numpy()
    residual = y-x@beta
    scores = np.stack([bread[:,provinces==p]@residual[provinces==p] for p in np.unique(provinces)])
    n,k = x.shape
    g = len(scores)
    scores *= np.sqrt(g/(g-1)*(n-1)/(n-k))
    return beta[-len(terms):],scores[:,-len(terms):]


def assemble(data):
    env = data[KEY+CORE].drop_duplicates()
    assert env.shape[0]==434 and not env.duplicated(KEY).any()
    lag = env.rename(columns=dict(zip(CORE,LAGS,strict=True))).assign(year=lambda x:x.year+1)
    sample = common(data,DISEASES).merge(lag,on=KEY,how='inner',validate='many_to_one')
    return sample.assign(log_population=np.log(sample.population_10k))


def estimate(data, label, model, trend=False, extra=()):
    terms = COVARS+list(extra)+(LAGS if model=='M4_lagged_PPML' else [])
    b, z = [], []
    for disease in DISEASES:
        frame = data.loc[data.disease.eq(disease)].sort_values(KEY)
        if model=='M3_log1p_OLS':
            beta, score = ols(frame,terms)
        else:
            frame = frame.assign(cases=frame[RATE],population_10k=10.,NO2_product='unused')
            beta, score = fit_covariance(frame,'cases',terms,province_trends=trend,return_influence=True)
        b.append(beta)
        z.append(score)
    b,z = np.stack(b),np.stack(z)
    g = z.shape[1]
    n = len(data)//len(DISEASES)
    i,j = np.array(list(combinations(range(len(DISEASES)),2))).T
    multipliers = np.random.default_rng(26).choice([-1.,1.],size=(12000,g))
    values, maxima = [], []
    for v in CORE:
        variants = {'current':[v]}
        if model=='M4_lagged_PPML':
            variants['lag1']=[v+'_lag1']
            variants['current_plus_lag1']=[v,v+'_lag1']
        for contrast, names in variants.items():
            cols = [terms.index(name) for name in names]
            coefficient = b[:,cols].sum(axis=1)
            influence = z[:,:,cols].sum(axis=2)
            se = np.linalg.norm(influence,axis=1)
            bound = t.ppf(.975,g-1)*se
            meta = dict(sample=label,model=model,exposure=v,contrast=contrast,n=n,provinces=g,
                        scale='log(1 + rate)' if model=='M3_log1p_OLS' else 'log rate ratio')
            for index,d in enumerate(DISEASES):
                c = coefficient[index]
                values.append(meta | dict(disease=d,beta=c,lower_95=c-bound[index],upper_95=c+bound[index],
                                          p=2*t.sf(abs(c/se[index]),g-1)))
            delta = coefficient[i]-coefficient[j]
            score = (influence[i]-influence[j]).T
            delta_se = np.linalg.norm(score,axis=0)
            observed = (abs(delta)/delta_se).max()
            reference = np.abs(multipliers @ (score/delta_se)).max(axis=1)
            maxima.append(meta | {'p':(1+np.count_nonzero(reference>=observed))/(1+len(reference))})
    return values,maxima


def run():
    fits,tests,samples=[],[],[]
    for label, file in [('original_yearbook','model_input_original.csv'),
                         ('including_2014_candidate','model_input_with_candidate.csv')]:
        data = pd.read_csv(ROOT/file)
        sample = assemble(data)
        samples.append(sample[KEY+['province']].drop_duplicates().assign(sample=label))
        for model,trend in [('M1_PPML',False),('M2_PPML_province_trends',True),
                            ('M3_log1p_OLS',False),('M4_lagged_PPML',False)]:
            a,b = estimate(sample,label,model,trend)
            fits.extend(a)
            tests.extend(b)
        if label=='including_2014_candidate':
            resource = pd.read_csv(ROOT/'resource_inputs.csv')
            recent = sample.loc[sample.year.ge(2017)].merge(resource[KEY+RESOURCES],on=KEY,validate='many_to_one')
            samples.append(recent[KEY+['province']].drop_duplicates().assign(sample='2017–2023_expanded_resources'))
            for model,trend in [('M1_PPML',False),('M2_PPML_province_trends',True),
                                ('M3_log1p_OLS',False),('M4_lagged_PPML',False)]:
                a,b = estimate(recent,'2017–2023_expanded_resources',model,trend,RESOURCES)
                fits.extend(a)
                tests.extend(b)
            evaluate(data)
    for name,items in [('annual_estimates',fits),('annual_global_tests',tests)]:
        result=pd.DataFrame(items)
        result['q'] = result.groupby(['sample','model','contrast']).p.transform(false_discovery_control)
        result.to_csv(ROOT/(name+'.csv'),index=False,encoding='utf-8-sig')
    pd.concat(samples).to_csv(ROOT/'common_samples.csv',index=False,encoding='utf-8-sig')


if __name__ == '__main__':
    run()
