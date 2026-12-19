"""Beijing single-site PM2.5 forecasting. No training occurs on import."""
from pathlib import Path
import argparse
import json


import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'raw' / 'PRSA_data_2010.1.1-2014.12.31.csv'
WEATHER = ['DEWP', 'TEMP', 'PRES', 'cbwd', 'Iws', 'Is', 'Ir']


def load_data(path):
    data = pd.read_csv(path)
    required = ['year', 'month', 'day', 'hour', 'pm2.5'] + WEATHER
    missing = set(required) - set(data.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    data.index = pd.DatetimeIndex(pd.to_datetime(data[['year', 'month', 'day', 'hour']]), name='time')
    if data.index.has_duplicates:
        raise ValueError('Duplicate timestamps must be resolved before modeling.')
    data = data.sort_index()
    # Reindex BEFORE shifting: one row must represent exactly one hour.
    data = data.reindex(pd.date_range(data.index.min(), data.index.max(), freq='h', name='time'))
    if (data['pm2.5'].dropna() < 0).any():
        raise ValueError('Negative PM2.5 concentration found.')
    return data


def make_features(data, weather=True, horizon=1):
    """At origin t, use information through t to forecast concentration at t+horizon."""
    x = pd.DataFrame(index=data.index)
    target_time = x.index + pd.Timedelta(hours=horizon)
    x['hour_sin'] = np.sin(2 * np.pi * target_time.hour / 24)
    x['hour_cos'] = np.cos(2 * np.pi * target_time.hour / 24)
    x['month_sin'] = np.sin(2 * np.pi * (target_time.month - 1) / 12)
    x['month_cos'] = np.cos(2 * np.pi * (target_time.month - 1) / 12)
    x['weekday'] = target_time.dayofweek
    x['weekend'] = (target_time.dayofweek >= 5).astype(int)
    for lag in [0, 1, 2, 3, 6, 12, 23, 24, 47, 167]:
        x[f'pm_lag_{lag}'] = data['pm2.5'].shift(lag)
    for hours in [3, 6, 24]:
        x[f'pm_mean_{hours}'] = data['pm2.5'].rolling(hours, min_periods=hours).mean()
        x[f'pm_std_{hours}'] = data['pm2.5'].rolling(hours, min_periods=hours).std()
    if weather:
        x[WEATHER] = data[WEATHER]
    y = data['pm2.5'].shift(-horizon).rename('target')
    # Evaluate all methods on the same origins; retain missing older lags for imputation.
    valid = y.notna() & data['pm2.5'].notna()
    return x.loc[valid], y.loc[valid], pd.Series(target_time, index=x.index).loc[valid]


def split_masks(target_time):
    # Split by TARGET timestamp so no training label comes from validation/test years.
    years = target_time.dt.year
    return {'train': years.between(2010, 2012), 'validation': years.eq(2013), 'test': years.eq(2014)}


def build_model(name, columns, params):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    numeric = [c for c in columns if c != 'cbwd']
    transformers = [('numeric', Pipeline([('impute', SimpleImputer(strategy='median')),
                                         ('scale', StandardScaler())]), numeric)]
    if 'cbwd' in columns:
        transformers.append(('wind', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                                               ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), ['cbwd']))
    estimator = Ridge(**params) if name == 'ridge' else RandomForestRegressor(
        random_state=42, n_jobs=-1, **params)
    return Pipeline([('preprocess', ColumnTransformer(transformers)), ('model', estimator)])


def metrics(y, prediction):
    error = np.asarray(prediction) - np.asarray(y)
    return {'n': len(error), 'MAE': float(np.abs(error).mean()),
            'RMSE': float(np.sqrt(np.mean(error ** 2))), 'bias': float(error.mean())}


def inspect(args):
    data = load_data(args.data)
    x, y, times = make_features(data)
    masks = split_masks(times)
    result = {'rows': len(data), 'missing': data.isna().sum().to_dict(),
              'features': list(x.columns), 'splits': {k: int(v.sum()) for k, v in masks.items()},
              'forecast': 'At time t predict t+1 using observations available through t.'}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    inspect(parser.parse_args())
