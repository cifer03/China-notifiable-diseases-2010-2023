"""Annual within-province ecological associations, with identical rows across models."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import false_discovery_control, t
from sklearn.linear_model import PoissonRegressor

HERE = Path(__file__).resolve().parent
KEY = ['province_code', 'year']
SCALE = {'temperature_c': 1, 'rh_proxy_pct': 5, 'pm25': 10,
         'precipitation_mm': 100, 'NO2_298K': 10, 'O3_298K': 10}
ENV = list(SCALE)
SOCIAL = ['log_gdp_per_capita', 'urban_pct', 'age65_pct']
DOCTOR = 'physicians_per_10k'
BEDS = 'beds_per_10k'
SPECS = {
    'environment': [],
    'socioeconomic': SOCIAL,
    'physicians': SOCIAL + [DOCTOR],
    'beds_instead': SOCIAL + [BEDS],
    'physicians_without_age': SOCIAL[:2] + [DOCTOR],
}


def read_inputs(root):
    working = pd.read_csv(next((root / 'covariate_check/input').glob('*.csv')))
    columns = {'\u7701\u7ea7\u4ee3\u7801': 'province_code', '\u5e74\u4efd': 'year',
               '\u4eba\u53e3（\u4e07\u4eba，\u539f\u8d44\u6e90\u8868）': 'source_population_10k',
               '\u4eba\u5747GDP（\u5143，\u5f53\u5e74\u4ef7）': 'gdp_per_capita_nominal',
               '65\u5c81\u53ca\u4ee5\u4e0a\u6bd4\u4f8b（%）': 'age65_pct', '\u5e74\u9f84\u7edf\u8ba1\u7c7b\u578b': 'age_definition',
               '\u57ce\u9547\u5316\u7387（%）': 'urban_pct',
               '\u6267\u4e1a\u53ca\u52a9\u7406\u533b\u5e08\u6570（\u4eba）': 'physicians', '\u533b\u7597\u536b\u751f\u673a\u6784\u5e8a\u4f4d\u6570（\u5f20）': 'beds'}
    soc = working[list(columns)].rename(columns=columns).drop_duplicates()
    assert len(soc) == 434 and not soc.duplicated(KEY).any()
    assert soc[['gdp_per_capita_nominal', 'source_population_10k', 'physicians', 'beds']].gt(0).all().all()
    soc['log_gdp_per_capita'] = np.log(soc.gdp_per_capita_nominal)
    soc[DOCTOR] = soc.physicians / soc.source_population_10k
    soc[BEDS] = soc.beds / soc.source_population_10k
    h = pd.read_csv(root / 'audit_inputs/China_province_humidity_monthly_2010_2023.csv')
    assert h.shape[0] == 434 * 12 and not h.duplicated(KEY + ['month']).any()
    s = 'rh_proxy_pct_from_monthly_mean_t_and_td_area_weighted'
    assert h.groupby(KEY)[s].count().eq(12).all()
    humidity = h.groupby(KEY, as_index=False)[s].mean().rename(columns={s: 'rh_proxy_pct'})
    panel = pd.read_csv(root / 'covariate_check/refchap/province_year_disease_chap_panel.csv')
    panel = panel.merge(soc, on=KEY, validate='many_to_one').merge(humidity, on=KEY, validate='many_to_one')
    assert len(panel) == 434 * 26 and not panel.duplicated(KEY + ['disease']).any()
    assert panel.population_10k.eq(panel.source_population_10k).all()
    common = pd.read_csv(root / 'covariate_check/refannual/audit/2010-2019\u5171\u540c\u7701\u5e74\u8bd5\u6a21\u6837\u672c.csv')
    common = common.rename(columns={'\u7701\u7ea7\u4ee3\u7801': 'province_code', '\u5e74\u4efd': 'year', '\u75c5\u79cd': 'disease'})
    common = common.loc[common.year.lt(2019), KEY + ['disease']].assign(primary_common=True)
    assert len(common) == 254 * 12
    panel = panel.merge(common, how='left', on=KEY + ['disease'], validate='one_to_one')
    panel['primary_common'] = panel.primary_common.eq(True)
    assert panel[ENV + SOCIAL + [DOCTOR, BEDS]].notna().all().all()
    return panel


def fit_covariance(frame, outcome, variables, province_trends=False, return_influence=False):
    if frame.NO2_product.nunique() > 1:
        names = frame.province_code.astype(str) + '_' + frame.NO2_product
    else:
        names = frame.province_code.astype(str)
    groups = pd.DataFrame({'province_or_era': names, 'year': frame.year.astype(str)})
    # QR preserves the fixed-effect space when province-by-product absorbs a year contrast.
    fixed = pd.get_dummies(groups, dtype=float)
    if province_trends:
        slopes = pd.get_dummies(names, prefix='province_trend', dtype=float)
        slopes = slopes.mul(frame.year - frame.year.min(), axis=0)
        fixed = fixed.join(slopes)
    _, triangular, order = qr(fixed.to_numpy(), mode='economic', pivoting=True)
    diagonal = np.abs(triangular.diagonal())
    rank = int(np.sum(diagonal > diagonal.max() * len(frame) * np.finfo(float).eps))
    fixed = fixed.iloc[:, sorted(order[:rank])]
    values = frame[variables].div(pd.Series({v: SCALE.get(v, 1) for v in variables}))
    x = np.column_stack([fixed, values - values.mean()])
    n, k = x.shape
    assert n > k and np.linalg.matrix_rank(x) == k
    if outcome == 'cases':
        y = frame.cases.to_numpy()
        population = frame.population_10k.to_numpy() / 10
        model = PoissonRegressor(alpha=0, fit_intercept=False, solver='newton-cholesky', tol=1e-9, max_iter=600)
        model.fit(x, y / population, sample_weight=population)
        beta = model.coef_
        weights = model.predict(x) * population
        residual = y - weights
        assert model.n_iter_ < model.max_iter
        assert np.max(np.abs(x.T @ residual)) / y.sum() < 1e-7
    else:
        y = np.log(frame.working_rate.to_numpy())
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        residual = y - x @ beta
        weights = np.ones(n)
    score = pd.DataFrame(x * residual[:, None]).groupby(frame.province_code.to_numpy()).sum().to_numpy()
    g = len(score)
    bread = np.linalg.inv(x.T @ (weights[:, None] * x))
    influence = np.sqrt((g / (g - 1)) * ((n - 1) / (n - k))) * (score @ bread)
    influence = influence[:, rank:]
    if return_influence:
        return beta[rank:], influence
    return beta[rank:], influence.T @ influence


def fit(frame, outcome, variables, province_trends=False):
    beta, covariance = fit_covariance(frame, outcome, variables, province_trends)
    g = frame.province_code.nunique()
    se = np.sqrt(np.diag(covariance))
    critical = t.ppf(.975, g - 1)
    for j, name in enumerate(variables):
        yield dict(variable=name, n=len(frame), provinces=g, first_year=frame.year.min(), last_year=frame.year.max(),
                   beta=beta[j], se=se[j], ratio=np.exp(beta[j]),
                   lower=np.exp(beta[j] - critical * se[j]), upper=np.exp(beta[j] + critical * se[j]),
                   p=2 * t.sf(abs(beta[j] / se[j]), g - 1))


def run(panel):
    estimates = []
    coverage = []
    for name, data in panel.groupby('disease', sort=True):
        candidates = {
            'common_2010_2018': (data.loc[data.primary_common], 'cases'),
            'common_2013_2018': (data.loc[data.primary_common & data.year.ge(2013)], 'cases'),
            'disease_specific_2010_2018': (data.loc[data.year.lt(2019) & data.cases.notna()], 'cases'),
            'yearbook_2010_2023': (data.loc[data.working_rate.gt(0)], 'rates'),
            'yearbook_2010_2018': (data.loc[data.year.lt(2019) & data.working_rate.gt(0)], 'rates'),
            'yearbook_2019_2023': (data.loc[data.year.ge(2019) & data.working_rate.gt(0)], 'rates'),
        }
        for sample, (frame, outcome) in candidates.items():
            eligible = frame.copy()
            if outcome == 'cases' and len(frame):
                # All-zero province or year fixed-effect levels are separated.
                while len(frame):
                    keep = frame.groupby('province_code').cases.transform('sum').gt(0)
                    keep &= frame.groupby('year').cases.transform('sum').gt(0)
                    if keep.all():
                        break
                    frame = frame.loc[keep]
            estimated = len(frame) >= 100 and frame.province_code.nunique() >= 20 and frame.year.nunique() >= 5
            period = data
            if sample.endswith('2010_2018'):
                period = data.loc[data.year.lt(2019)]
            elif sample.endswith('2019_2023'):
                period = data.loc[data.year.ge(2019)]
            coverage.append(dict(disease=name, sample=sample, outcome=outcome, eligible_rows=len(eligible),
                                 analysis_rows=len(frame), provinces=frame.province_code.nunique(),
                                 years=frame.year.nunique(), estimated=estimated,
                                 zero_rates_excluded=int(period.working_rate.eq(0).sum()) if outcome=='rates' else 0))
            if estimated:
                for specification, extra in SPECS.items():
                    estimates.extend(dict(disease=name, sample=sample, outcome=outcome,
                                          specification=specification, **row)
                                     for row in fit(frame, outcome, ENV + extra))
    results = pd.DataFrame(estimates)
    results['q_environment'] = np.nan
    env = results.variable.isin(ENV)
    results.loc[env, 'q_environment'] = results.loc[env].groupby(['sample', 'specification']).p.transform(false_discovery_control)
    paired = results.loc[env].pivot(index=['sample', 'outcome', 'disease', 'variable'], columns='specification',
                                    values=['beta', 'ratio', 'lower', 'upper', 'p', 'q_environment'])
    paired.columns = [f'{stat}_{specification}' for stat, specification in paired.columns]
    paired['beta_shift_after_physicians'] = paired.beta_physicians - paired.beta_environment
    paired['beta_shift_physicians_only'] = paired.beta_physicians - paired.beta_socioeconomic
    paired['sign_changed'] = np.sign(paired.beta_physicians) != np.sign(paired.beta_environment)
    pd.DataFrame(coverage).to_csv(HERE / 'coverage.csv', index=False, encoding='utf-8-sig')
    results.to_csv(HERE / 'estimates.csv', index=False, encoding='utf-8-sig')
    paired.reset_index().to_csv(HERE / 'environment_comparisons.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rebuild-from-workspace', type=Path)
    args = parser.parse_args()
    target = HERE / 'analysis_input.csv'
    if args.rebuild_from_workspace:
        panel = read_inputs(args.rebuild_from_workspace)
        columns = KEY + ['province', 'disease', 'cases', 'working_rate', 'population_10k', 'primary_common',
                         'NO2_product', *ENV, *SOCIAL, DOCTOR, BEDS, 'age_definition',
                         'gdp_per_capita_nominal', '\u4f20\u67d3\u75c5\u6838\u67e5\u72b6\u6001']
        panel[columns].to_csv(target, index=False, encoding='utf-8-sig')
    run(pd.read_csv(target))
