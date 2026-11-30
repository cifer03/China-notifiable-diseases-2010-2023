"""Compare forecasts of annual provincial notification rates on common test rows."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
KEY = ['province_code', 'disease', 'year']
RATE = 'analysis_candidate_rate'
SOCIAL = ['population_10k', 'log_gdp_per_capita', 'urban_pct', 'age65_pct', 'physicians_per_10k']
CORE = ['temperature_c', 'rh_proxy_pct', 'pm25']
EXTRA = ['precipitation_mm', 'O3_298K']
FIRST_TEST, LAST_TEST = 2018, 2023
BASE = ['lag_log_rate', *SOCIAL]


def prepare(raw, delay):
    assert not raw.duplicated(KEY).any()
    assert raw[RATE].dropna().ge(0).all()
    history = raw[[*KEY, RATE, *SOCIAL, *CORE, *EXTRA]].copy()
    history['year'] += delay
    history = history.rename(columns={RATE: 'lag_rate'})
    test_targets = raw[[*KEY, 'province', RATE]]
    data = test_targets.merge(history, on=KEY, validate='one_to_one')
    data = data.dropna(subset=[RATE, 'lag_rate', *SOCIAL, *CORE, *EXTRA]).copy()
    data['lag_log_rate'] = np.log1p(data.lag_rate)
    return data


def predict(algorithm, features, train, test):
    columns = ColumnTransformer(
        [('province', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['province_code']),
         ('numeric', StandardScaler(), features)])
    if algorithm == 'ridge':
        model = Ridge(alpha=10)
    else:
        model = HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7,
                                              min_samples_leaf=15, l2_regularization=1,
                                              early_stopping=False, random_state=42)
    pipeline = make_pipeline(columns, model)
    pipeline.fit(train, np.log1p(train[RATE]))
    return np.expm1(pipeline.predict(test)).clip(min=0)


def evaluate(raw):
    predictions = []
    for delay in [1, 2]:
        panel = prepare(raw, delay)
        for disease, frame in panel.groupby('disease'):
            for year in range(FIRST_TEST, LAST_TEST + 1):
                # Training outcomes must also have been observable at the forecast origin.
                train = frame[frame.year.le(year - delay)]
                test = frame[frame.year.eq(year)].copy()
                assert len(train) >= 60 and len(test) > 0
                result = test[[*KEY, 'province', RATE]].copy()
                result['history_delay'] = delay
                result['train_n'] = len(train)
                result['persistence'] = test.lag_rate
                for algorithm in ['ridge', 'boosting']:
                    for variant, features in [
                        ('base', BASE), ('core', BASE + CORE), ('extended', BASE + CORE + EXTRA)
                    ]:
                        result[f'{algorithm}_{variant}'] = predict(algorithm, features, train, test)
                predictions.append(result)
    out = pd.concat(predictions, ignore_index=True)
    assert np.isfinite(out.select_dtypes('number')).all().all()
    out.to_csv(ROOT / 'predictions.csv', index=False, encoding='utf-8-sig')

    index = ['history_delay', 'disease', 'year']
    long = out.melt(id_vars=[*index, RATE], value_vars=['persistence'] + [
        f'{algo}_{variant}' for algo in ['ridge', 'boosting'] for variant in ['base', 'core', 'extended']
    ], var_name='model', value_name='prediction')
    long['absolute_log_error'] = np.abs(np.log1p(long.prediction) - np.log1p(long[RATE]))
    long['absolute_rate_error'] = np.abs(long.prediction - long[RATE])
    annual = long.groupby(index + ['model']).agg(
        n=(RATE, 'size'), log_mae=('absolute_log_error', 'mean'), rate_mae=('absolute_rate_error', 'mean')
    ).reset_index()
    annual.to_csv(ROOT / 'metrics_by_disease_year.csv', index=False, encoding='utf-8-sig')
    by_disease = annual.groupby(['history_delay', 'disease', 'model'])[['log_mae', 'rate_mae']].mean()
    by_disease.to_csv(ROOT / 'metrics_by_disease.csv', encoding='utf-8-sig')
    overall = by_disease.groupby(['history_delay', 'model']).log_mae.mean()
    overall.to_csv(ROOT / 'overall_log_mae.csv')
    print(overall.to_string())


if __name__ == '__main__':
    evaluate(pd.read_csv(ROOT / 'input.csv'))
