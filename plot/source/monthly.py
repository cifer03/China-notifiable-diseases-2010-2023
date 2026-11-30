"""Build the auditable national panel and fit stage interactions in monthly PPML."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control, norm
from sklearn.linear_model import PoissonRegressor

HERE = Path(__file__).resolve().parent
ALIASES = {'Scarlet fever': ['\u7329\u7ea2\u70ed', 'Scarlet fever'], 'Pertussis': ['\u767e\u65e5\u54b3', 'Pertussis'], 'Pulmonary tuberculosis': ['\u80ba\u7ed3\u6838', 'Pulmonary tuberculosis'], 'Measles': ['\u9ebb\u75b9', 'Measles'], 'Hepatitis A': ['\u7532\u578b\u809d\u708e', '\u7532\u809d', '\u7532\u578b\u75c5\u6bd2\u6027\u809d\u708e', 'Hepatitis A'], 'Hepatitis E': ['\u620a\u578b\u809d\u708e', '\u620a\u809d', '\u620a\u578b\u75c5\u6bd2\u6027\u809d\u708e', 'Hepatitis E'], 'Dysentery': ['\u75e2\u75be', '\u7ec6\u83cc\u6027\u548c\u963f\u7c73\u5df4\u6027\u75e2\u75be', 'Dysentery'], 'Typhoid and paratyphoid': ['\u4f24\u5bd2\u548c\u526f\u4f24\u5bd2', '\u4f24\u5bd2+\u526f\u4f24\u5bd2', 'Typhoid and paratyphoid'], 'Malaria': ['\u759f\u75be', 'Malaria'], 'Haemorrhagic fever with renal syndrome': ['\u6d41\u884c\u6027\u51fa\u8840\u70ed', '\u51fa\u8840\u70ed', 'Haemorrhagic fever with renal syndrome'], 'Brucellosis': ['\u5e03\u9c81\u6c0f\u83cc\u75c5', '\u5e03\u75c5', 'Brucellosis'], 'Hepatitis B': ['\u4e59\u578b\u809d\u708e', '\u4e59\u809d', '\u4e59\u578b\u75c5\u6bd2\u6027\u809d\u708e', 'Hepatitis B'], 'Hepatitis C': ['\u4e19\u578b\u809d\u708e', '\u4e19\u809d', '\u4e19\u578b\u75c5\u6bd2\u6027\u809d\u708e', 'Hepatitis C'], 'Syphilis': ['\u6885\u6bd2', 'Syphilis'], 'Gonorrhoea': ['\u6dcb\u75c5', 'Gonorrhoea'], 'AIDS': ['\u827e\u6ecb\u75c5', 'AIDS'], 'Unclassified hepatitis': ['\u672a\u5206\u578b\u809d\u708e', '\u809d\u708e\u672a\u5206\u578b', '\u809d\u708e\uff08\u672a\u5206\u578b\uff09', '\u672a\u5206\u578b\u75c5\u6bd2\u6027\u809d\u708e', 'Unclassified hepatitis']}
WEATHER = ['temperature_c', 'humidity_proxy_pct']
SCALE = {'temperature_c': 1, 'humidity_proxy_pct': 5, 'precipitation_mm': 10, 'pm25': 10}
KEY = ['province_code', 'year', 'month']
PHASES = ['pre_2010_2019', 'pandemic_2020_2022', 'transition_2023']


def build(root):
    cohorts = {alias: disease for disease, names in ALIASES.items() for alias in names}
    raw = pd.read_excel(root / 'phsm-master.xlsx', sheet_name='Nation', usecols=['date','value','disease_cn','url'])
    raw['disease'] = raw.disease_cn.map(cohorts)
    raw = raw.loc[raw.disease.notna() & raw.date.dt.year.between(2010, 2023)].copy()
    raw = raw.rename(columns={'value': 'cases', 'disease_cn': 'source_label'})
    assert raw.cases.notna().all() and raw.cases.ge(0).all() and raw.cases.mod(1).eq(0).all()
    assert not raw.duplicated(['date', 'disease']).any()
    assert raw.groupby('disease').date.nunique().eq(168).all() and raw.date.nunique() == 168
    assert raw.url.notna().all()

    w = pd.read_csv(root / 'audit_inputs/China_province_weather_monthly_2010_2023.csv').rename(columns={
        'mean_temperature_c_area_weighted': 'temperature_c',
        'total_precipitation_mm_area_weighted': 'precipitation_mm'})
    h = pd.read_csv(root / 'audit_inputs/China_province_humidity_monthly_2010_2023.csv').rename(columns={
        'rh_proxy_pct_from_monthly_mean_t_and_td_area_weighted': 'humidity_proxy_pct'})
    env = w[KEY + ['temperature_c','precipitation_mm']].merge(h[KEY + ['humidity_proxy_pct']],
                                                               on=KEY, validate='one_to_one')
    records = pd.read_csv(root / 'annual_17_five_models/model_input_original.csv')
    weights = records.loc[records.year.eq(2019), ['province_code', 'population_10k']].drop_duplicates()
    weights.assign(weight=weights.population_10k / weights.population_10k.sum())[
        ['province_code','weight']].to_csv(HERE / 'national_pm_weights.csv', index=False)
    env = env.merge(weights, on='province_code', validate='many_to_one')
    assert env.groupby(['year', 'month']).province_code.nunique().eq(31).all()
    cols = WEATHER + ['precipitation_mm']
    assert env[cols].notna().all().all() and weights.population_10k.gt(0).all()

    for name, weights_name in [('population', 'population_10k'), ('equal_province', None)]:
        wgt = env[weights_name] if weights_name else pd.Series(1., index=env.index)
        agg = env[cols].mul(wgt, axis=0).assign(year=env.year, month=env.month, weight=wgt)
        sums = agg.groupby(['year','month']).sum()
        exposure = sums[cols].div(sums.weight, axis=0).reset_index()
        exposure['date'] = pd.to_datetime(exposure.assign(day=1)[['year','month','day']])
        result = raw.merge(exposure, on='date', validate='many_to_one').sort_values(['disease','date'])
        result.to_csv(HERE / f'national_input_{name}.csv', index=False, encoding='utf-8-sig')


def prepare(panel, terms):
    x = panel[['date', 'year', 'month', *terms]].drop_duplicates().sort_values('date').reset_index(drop=True)
    assert x.date.diff().iloc[1:].between(pd.Timedelta(days=28), pd.Timedelta(days=31)).all()
    base = x.loc[x.year.lt(2020)].groupby('month')[terms].mean()
    for name in terms:
        x[name] = (x[name] - x.month.map(base[name])) / SCALE[name]
    return x


def design(x, end, lagged, varied, omitted):
    cols = [*varied, 'precipitation_mm']
    for col in cols:
        if lagged:
            x[col] = (x[col] + x[col].shift(1)) / 2
    x = x.loc[x.year.le(end) & x.year.ne(omitted)].dropna().reset_index(drop=True)
    phase = np.select([x.year.lt(2020), x.year.lt(2023)], PHASES[:2], default=PHASES[2])
    terms, season_idx, slope_idx = [], {}, {}
    harm = harmonics(x.month)
    for stage in np.unique(phase):
        share = phase == stage
        start = len(terms)
        terms.extend(harm.T * share)
        season_idx[stage] = np.arange(start, len(terms))
        if varied:
            start = len(terms)
            terms.extend(x[list(varied)].to_numpy().T * share)
            slope_idx[stage] = np.arange(start, len(terms))
    if varied:
        terms.append(x.precipitation_mm)
    terms.extend(pd.get_dummies(x.year, dtype=float).to_numpy().T)
    return x, np.column_stack(terms), season_idx, slope_idx


def harmonics(month):
    angle = 2 * np.pi * (np.asarray(month) - 1) / 12
    return np.column_stack([np.sin(angle), np.cos(angle), np.sin(2*angle), np.cos(2*angle)])


def fit(y, x, offset):
    n, k = x.shape
    assert len(y) == n > k and np.linalg.matrix_rank(x) == k
    scale = y.mean()
    model = PoissonRegressor(alpha=0, fit_intercept=False, solver='newton-cholesky', max_iter=250, tol=1e-10)
    model.fit(x, y / (scale * offset), sample_weight=offset)
    mu = model.predict(x) * scale * offset
    assert model.n_iter_ < 250 and np.linalg.norm(x.T @ (y - mu), ord=np.inf) / y.sum() < 1e-7
    bread = np.linalg.inv(x.T @ (mu[:, None] * x))
    score = (x * (y - mu)[:, None]) @ bread
    return model.coef_, score * np.sqrt(n / (n - k))


def hac(score, width):
    out = score.T @ score
    for l in range(1, width + 1):
        a = score[l:].T @ score[:-l]
        out += (1 - l / (width + 1)) * (a + a.T)
    return out


def contrasts(after, before, length):
    identity = np.eye(length)
    return identity[after] - identity[before]


def run():
    slopes, seasons, profiles = [], [], []
    national_exposure = None
    specs = [
        ('primary_lag01', 'population', 2022, True, 6, WEATHER, None),
        ('HAC12', 'population', 2022, True, 12, WEATHER, None),
        ('current_only', 'population', 2022, False, 6, WEATHER, None),
        ('equal_province_weights', 'equal_province', 2022, True, 6, WEATHER, None),
        ('through_2023_separate_stage', 'population', 2023, True, 6, WEATHER, None),
        ('season_without_weather', 'population', 2022, True, 6, [], None),
    ]
    for year in range(2020, 2023):
        specs.append((f'omit_{year}', 'population', 2022, True, 6, WEATHER, year))
    if (HERE / 'CHAP_PM25_province_2010_2023.csv').exists():
        specs.extend([
            ('CHAP_lag01', 'population', 2022, True, 6, WEATHER + ['pm25'], None),
            ('CHAP_HAC12', 'population', 2022, True, 12, WEATHER + ['pm25'], None),
            ('CHAP_current_only', 'population', 2022, False, 6, WEATHER + ['pm25'], None),
            ('CHAP_through_2023', 'population', 2023, True, 6, WEATHER + ['pm25'], None),
        ])
        for year in range(2020, 2023):
            specs.append((f'CHAP_omit_{year}', 'population', 2022, True, 6, WEATHER + ['pm25'], year))
        specs.append(('CHAP_equal_province_weights', 'equal_province', 2022, True, 6, WEATHER + ['pm25'], None))
    for spec, weight, end, lagged, bandwidth, varied, omitted in specs:
        panel = pd.read_csv(HERE / f'national_input_{weight}.csv', parse_dates=['date'])
        if 'pm25' in varied:
            pm = pd.read_csv(HERE / 'CHAP_PM25_province_2010_2023.csv')
            assert pm.groupby(['year','month']).province_code.nunique().eq(31).all()
            province_weights = pd.read_csv(HERE / 'national_pm_weights.csv')
            pm = pm.merge(province_weights, on='province_code', validate='many_to_one')
            if weight == 'equal_province':
                pm['weight'] = 1 / 31
            pm['weighted_pm'] = pm.PM2_5 * pm.weight
            summary = pm.groupby(['year','month'], as_index=False).weighted_pm.sum().rename(
                columns={'weighted_pm': 'pm25'})
            panel = panel.merge(summary, on=['year','month'], how='left', validate='many_to_one')
            assert panel.pm25.notna().all()
        if spec == 'CHAP_lag01':
            national_exposure = panel[['date', 'year', 'month', *varied, 'precipitation_mm']].drop_duplicates().sort_values('date')
            assert len(national_exposure) == 168
        x = prepare(panel, [*varied, 'precipitation_mm'])
        original_index = x.set_index('date').index
        frame, matrix, season, slope = design(x, end, lagged, varied, omitted)
        pre, during, transition = PHASES
        offsets = frame.date.dt.days_in_month.to_numpy() / (365.25 / 12)
        for disease, data in panel.groupby('disease'):
            y = data.set_index('date').loc[frame.date].cases.to_numpy()
            beta, score = fit(y, matrix, offsets)
            score_grid = np.zeros((len(original_index), score.shape[1]))
            score_grid[original_index.get_indexer(frame.date)] = score
            covariance = hac(score_grid, bandwidth)
            meta = dict(spec=spec, disease=disease, months=len(frame), hac_bandwidth=bandwidth)
            c = contrasts(season[during], season[pre], len(beta))
            delta, vc = c @ beta, c @ covariance @ c.T
            assert np.linalg.eigvalsh(vc).min() > 0
            p = chi2.sf(delta @ np.linalg.solve(vc, delta), len(delta))
            seasonal_stats = {}
            for stage, index in season.items():
                values = harmonics(np.arange(1,13)) @ beta[index]
                for month, value in enumerate(values, 1):
                    profiles.append(meta | dict(phase=stage, month=month, seasonal_multiplier=np.exp(value)))
                seasonal_stats.update({stage + '_peak_month': int(values.argmax()+1),
                                       stage + '_peak_trough_ratio': np.exp(np.ptp(values))})
            seasons.append(meta | dict(p=p, **seasonal_stats))
            if varied:
                c = contrasts(slope[during], slope[pre], len(beta))
                alpha = norm.ppf(.975)
                for j, name in enumerate(varied):
                    d, se = c[j] @ beta, np.sqrt(c[j] @ covariance @ c[j])
                    slopes.append(meta | dict(exposure=name, increment=SCALE[name],
                                              before_rr=np.exp(beta[slope[pre][j]]),
                                              during_rr=np.exp(beta[slope[during][j]]), interaction_ratio=np.exp(d),
                                              lower=np.exp(d-alpha*se), upper=np.exp(d+alpha*se),
                                              p=2*norm.sf(abs(d/se))))
    if national_exposure is not None:
        national_exposure.to_csv(HERE / 'national_environment_2010_2023.csv', index=False, encoding='utf-8-sig')
    for name, values in [('national_weather_interactions', slopes), ('national_seasonality', seasons),
                         ('national_seasonal_profiles', profiles)]:
        table = pd.DataFrame(values)
        if 'p' in table:
            table['q'] = table.groupby('spec').p.transform(false_discovery_control)
        table.to_csv(HERE / (name + '.csv'), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, help='Original project workspace containing source files')
    args = parser.parse_args()
    if args.build:
        build(args.build)
    run()
