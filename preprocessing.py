from itertools import combinations_with_replacement

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler


NUM_COLS_FE = [
    'year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm'
]
POLY_TERMS_FE = {
    (f'{left}^2' if left == right else f'{left} * {right}'): (left, right)
    for left, right in combinations_with_replacement(NUM_COLS_FE, 2)
}
CAT_COLS_FE = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']
MISSING_COLS_FE = ['mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
OWNER_MAPPING = {
    'First Owner': 1,
    'Second Owner': 2,
    'Third Owner': 3,
    'Fourth & Above Owner': 4
}


def parse_num_from_str(df):
    df = df.copy()

    for col in ['mileage', 'engine', 'max_power']:
        df[col] = pd.to_numeric(
            df[col].str.split().str[0], errors='coerce'
        ).astype(float)

    torque_str = df['torque'].astype('string').str.lower()
    torque_str = torque_str.str.replace(',', '', regex=False)
    numbers = torque_str.str.findall(r'\d+(?:\.\d+)?')

    df['torque'] = pd.to_numeric(numbers.str[0], errors='coerce').astype(float)

    first_value_is_nm = torque_str.str.match(r'\D*\d+(?:\.\d+)?\s*nm\b', na=False)
    kgm_mask = torque_str.str.contains('kgm', na=False) & ~first_value_is_nm
    df.loc[kgm_mask, 'torque'] *= 9.80665

    rpm = numbers.str[1:].reset_index(drop=True).explode()
    df['max_torque_rpm'] = (
        pd.to_numeric(rpm, errors='coerce')
        .groupby(level=0).max().to_numpy(dtype=float)
    )

    return df


class RawCarTransformer(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = parse_num_from_str(X.astype({
            'mileage': 'string', 'engine': 'string', 'max_power': 'string'
        }))
        full_name = X['name'].fillna('Unknown').astype(str)
        X['name'] = full_name.str.strip().str.split().str[0]
        X['seats'] = pd.to_numeric(X['seats'], errors='coerce')
        for col in CAT_COLS_FE:
            if col != 'seats':
                X[col] = X[col].fillna('Unknown').astype(str)
        return X[NUM_COLS_FE + CAT_COLS_FE]


class MissingValuesTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, strategy='median', add_indicators=False, min_group_size=3):
        self.strategy = strategy
        self.add_indicators = add_indicators
        self.min_group_size = min_group_size

    def get_group_key(self, X):
        return X['name'] + '|' + X['fuel']

    def fit(self, X, y=None):
        self.medians_ = X[MISSING_COLS_FE].median()
        if self.strategy == 'group':
            grouped = X.groupby(self.get_group_key(X))[MISSING_COLS_FE]
            self.group_medians_ = grouped.median().where(
                grouped.count() >= self.min_group_size
            )
        return self

    def transform(self, X):
        X = X.copy()
        if self.add_indicators:
            for col in MISSING_COLS_FE:
                X[f'{col}_was_missing'] = X[col].isna()

        if self.strategy == 'group':
            key = self.get_group_key(X)
            for col in MISSING_COLS_FE:
                X[col] = X[col].fillna(key.map(self.group_medians_[col]))

        X[MISSING_COLS_FE] = X[MISSING_COLS_FE].fillna(self.medians_)
        return X.astype({'engine': int, 'seats': int})


class FeatureEngineeringTransformer(TransformerMixin, BaseEstimator):
    def __init__(self, groups=()):
        self.groups = groups

    def fit(self, X, y=None):
        self.groups_ = frozenset(self.groups)
        self.poly_terms_ = tuple(term for term in POLY_TERMS_FE if term in self.groups_)
        if self.poly_terms_:
            self.poly_scaler_ = StandardScaler().set_output(transform='pandas').fit(X[NUM_COLS_FE])
        if 'thresholds' in self.groups_ or 'combined' in self.groups_:
            self.q25_ = X[['year', 'km_driven']].quantile(0.25)
            self.q75_ = X[['year', 'km_driven', 'max_power', 'engine']].quantile(0.75)
        if 'interactions' in self.groups_:
            self.year_mean_ = X['year'].mean()
        if 'ordinal_owner' in self.groups_:
            self.owner_median_ = X['owner'].map(OWNER_MAPPING).median()
        return self

    def transform(self, X):
        X = X.copy()
        if 'generated' in self.groups_:
            engine_liters = X['engine'].where(X['engine'] > 0) / 1000
            X['power_per_liter'] = (X['max_power'] / engine_liters).fillna(0)
        if self.poly_terms_:
            scaled = self.poly_scaler_.transform(X[NUM_COLS_FE])
            for term in self.poly_terms_:
                left, right = POLY_TERMS_FE[term]
                X[term] = scaled[left] * scaled[right]

        if 'interactions' in self.groups_:
            X['year_automatic'] = (X['year'] - self.year_mean_) * X['transmission'].eq('Automatic')
            X['engine_diesel'] = X['engine'] * X['fuel'].eq('Diesel')
            X['engine_petrol'] = X['engine'] * X['fuel'].eq('Petrol')

        if 'ordinal_owner' in self.groups_:
            X['owner_number'] = X['owner'].map(OWNER_MAPPING).fillna(self.owner_median_)
            X['is_test_drive'] = X['owner'].eq('Test Drive Car')

        if 'thresholds' in self.groups_ or 'combined' in self.groups_:
            is_new = X['year'] >= self.q75_['year']
            is_old = X['year'] <= self.q25_['year']
            high_km = X['km_driven'] >= self.q75_['km_driven']
            low_km = X['km_driven'] <= self.q25_['km_driven']
            powerful = X['max_power'] >= self.q75_['max_power']
            if 'thresholds' in self.groups_:
                X = X.assign(
                    is_new_car=is_new,
                    is_old_car=is_old,
                    is_high_km=high_km,
                    is_low_km=low_km,
                    is_powerful=powerful,
                    is_large_engine=X['engine'] >= self.q75_['engine']
                )
            if 'combined' in self.groups_:
                X = X.assign(
                    is_new_automatic=is_new & X['transmission'].eq('Automatic'),
                    is_new_powerful=is_new & powerful,
                    is_old_high_km=is_old & high_km,
                    is_low_km_first_owner=low_km & X['owner'].eq('First Owner')
                )
        return X


def fe_numeric_columns(X):
    return [col for col in X.select_dtypes(include='number') if col != 'seats']


def make_fe_preprocessor(groups=()):
    cat_cols = CAT_COLS_FE.copy()
    if 'ordinal_owner' in groups:
        cat_cols.remove('owner')

    transformers = [
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False), cat_cols)
    ]
    transformers.append(('num', StandardScaler(), fe_numeric_columns))
    if 'bins' in groups:
        transformers.append(('bins', KBinsDiscretizer(
            n_bins=5, encode='onehot-dense', strategy='quantile'
        ), ['mileage']))
    transformers.append(('binary', 'passthrough', make_column_selector(dtype_include=bool)))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def make_fe_pipeline(groups):
    return Pipeline([
        ('raw', RawCarTransformer()),
        ('missing', MissingValuesTransformer(
            strategy='group' if 'group_imputation' in groups else 'median',
            add_indicators='missing_indicators' in groups
        )),
        ('features', FeatureEngineeringTransformer(groups=groups)),
        ('preprocessor', make_fe_preprocessor(groups)),
        ('model', Ridge())
    ])
