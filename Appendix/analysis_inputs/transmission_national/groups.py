"""Compare equally weighted disease associations, retaining shared province covariance."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'annual_17_five_models'))
from compare import COVARS, CORE, DISEASES, KEY, LAGS, RATE, RESOURCES, assemble, fit_covariance, ols

GROUPS = {
    'Respiratory': ['Scarlet fever', 'Pertussis', 'Pulmonary tuberculosis', 'Measles'],
    'Enteric': ['Hepatitis A', 'Hepatitis E', 'Dysentery', 'Typhoid and paratyphoid'],
    'Zoonotic or vector-borne': ['Malaria', 'Haemorrhagic fever with renal syndrome', 'Brucellosis'],
    'Bloodborne or sexually transmitted': ['Hepatitis B', 'Hepatitis C', 'Syphilis', 'Gonorrhoea', 'AIDS'],
}
UNTYPED = 'Unclassified hepatitis'
MODELS = ('M1_PPML', 'M2_PPML_province_trends', 'M3_log1p_OLS', 'M4_lagged_PPML')


def get_fits(data, model, extra):
    terms = COVARS + extra + (LAGS if model == MODELS[3] else [])
    fits = []
    for disease in DISEASES:
        frame = data.loc[data.disease.eq(disease)].sort_values(KEY)
        if model == MODELS[2]:
            fits.append(ols(frame, terms))
        else:
            frame = frame.assign(cases=frame[RATE], population_10k=10, NO2_product='unused')
            fits.append(fit_covariance(frame, 'cases', terms, province_trends=model == MODELS[1],
                                       return_influence=True))
    betas, scores = map(np.stack, zip(*fits, strict=True))
    return terms, betas, scores


def run():
    root = HERE.parent / 'annual_17_five_models'
    original = assemble(pd.read_csv(root / 'model_input_original.csv'))
    candidate = assemble(pd.read_csv(root / 'model_input_with_candidate.csv'))
    recent = candidate.loc[candidate.year.ge(2017)].merge(
        pd.read_csv(root / 'resource_inputs.csv')[KEY + RESOURCES], on=KEY, validate='many_to_one')
    assert set(sum(GROUPS.values(), []) + [UNTYPED]) == set(DISEASES)
    pd.DataFrame([(k, d) for k, members in (GROUPS | {'Unclassified': [UNTYPED]}).items()
                  for d in members], columns=['group', 'disease']).to_csv(
        HERE / 'disease_group_mapping.csv', index=False, encoding='utf-8-sig')
    means, contrasts, omnibus, leave_one = [], [], [], []
    group_indexes = [[DISEASES.index(d) for d in members] for members in GROUPS.values()]
    weights = np.zeros((len(GROUPS) + 1, len(DISEASES)))
    for row, indexes in zip(weights, group_indexes + [[DISEASES.index(UNTYPED)]], strict=True):
        row[indexes] = 1 / len(indexes)
    left, right = np.array(list(combinations(range(len(GROUPS)), 2))).T

    for label, data, extra in [('original_yearbook', original, []), ('including_2014_candidate', candidate, []),
                               ('2017–2023_expanded_resources', recent, RESOURCES)]:
        for model in MODELS:
            terms, beta, scores = get_fits(data, model, extra)
            g = scores.shape[1]
            multipliers = np.random.default_rng(26).choice([-1, 1], size=(12000, g))
            model_rows, observed_all, reference_all = [], [], []
            for exposure in CORE:
                selected = [terms.index(exposure)]
                if model == MODELS[3]:
                    selected.append(terms.index(exposure + '_lag1'))
                assoc = beta[:, selected].sum(axis=1)
                influence = scores[:, :, selected].sum(axis=2)
                value, score = weights @ assoc, weights @ influence
                se = np.linalg.norm(score, axis=1)
                bound = t.ppf(.975, g - 1) * se
                meta = dict(sample=label, model=model, exposure=exposure, provinces=g,
                            province_years=len(data) // len(DISEASES),
                            contrast='current_plus_lag1' if len(selected) == 2 else 'current',
                            scale='log1p_rate' if model == MODELS[2] else 'log_rate_ratio')
                for i, group in enumerate([*GROUPS, 'Unclassified']):
                    means.append(meta | dict(group=group, beta=value[i], lower=value[i] - bound[i],
                                             upper=value[i] + bound[i], p=2*t.sf(abs(value[i]/se[i]), g-1)))
                    if i < len(GROUPS):
                        for omitted in group_indexes[i]:
                            keep = [d for d in group_indexes[i] if d != omitted]
                            leave_one.append(meta | dict(group=group, omitted=DISEASES[omitted],
                                                         beta=assoc[keep].mean()))
                delta, pair_scores = value[left] - value[right], score[left] - score[right]
                delta_se = np.linalg.norm(pair_scores, axis=1)
                observed = np.abs(delta / delta_se)
                reference = np.abs(multipliers @ (pair_scores / delta_se[:, None]).T)
                p = (1 + (reference.max(axis=1) >= observed.max()).sum()) / (len(reference) + 1)
                omnibus.append(meta | dict(p=p))
                observed_all.append(observed)
                reference_all.append(reference)
                for i, (l, r) in enumerate(zip(left, right, strict=True)):
                    model_rows.append(meta | dict(group_a=list(GROUPS)[l], group_b=list(GROUPS)[r],
                                                  beta=delta[i], se=delta_se[i]))
            overall = np.concatenate(reference_all, axis=1).max(axis=1)
            critical = np.quantile(overall, .95)
            for row, statistic in zip(model_rows, np.concatenate(observed_all), strict=True):
                contrasts.append(row | dict(p_maxT=(1 + (overall >= statistic).sum()) / (len(overall) + 1),
                                            simultaneous_lower=row['beta'] - critical * row['se'],
                                            simultaneous_upper=row['beta'] + critical * row['se']))
    table = pd.DataFrame(omnibus)
    table['q'] = table.groupby(['sample', 'model']).p.transform(false_discovery_control)
    for file, result in [('annual_group_means', pd.DataFrame(means)), ('annual_group_contrasts', pd.DataFrame(contrasts)),
                         ('annual_group_omnibus', table), ('annual_group_leave_one', pd.DataFrame(leave_one))]:
        if 'scale' in result and 'beta' in result:
            for column in ['beta', 'lower', 'upper', 'simultaneous_lower', 'simultaneous_upper']:
                if column in result:
                    result['display_' + column] = result[column].where(result.scale.eq('log1p_rate'), np.exp(result[column]))
        result.to_csv(HERE / (file + '.csv'), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    run()
