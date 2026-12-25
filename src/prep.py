"""Feature engineering and train-only preprocessing for hotel bookings."""

from calendar import month_name

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET = 'is_canceled'
DATE_PARTS = ('arrival_date_year', 'arrival_date_month', 'arrival_date_day_of_month')
NIGHT_PARTS = ('stays_in_week_nights', 'stays_in_weekend_nights')
GUEST_PARTS = ('adults', 'children', 'babies')
CATEGORICAL = ('hotel', 'market_segment', 'country', 'reserved_room_type')
NUMERIC = ('lead_time', 'adr', 'total_nights', 'total_guests')
SOURCE_COLUMNS = (TARGET, *CATEGORICAL, 'lead_time', 'adr', *DATE_PARTS, *NIGHT_PARTS, *GUEST_PARTS)


def add_features(df):
    """Select the agreed fields and derive arrival date and booking totals."""
    missing = sorted(set(SOURCE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {", ".join(missing)}')
    result = df.loc[:, list(SOURCE_COLUMNS)].copy()
    year, month, day = DATE_PARTS
    month_numbers = {name.casefold(): number for number, name in enumerate(month_name) if name}
    result['arrival_date'] = pd.to_datetime({
        'year': result[year],
        'month': result[month].astype('string').str.strip().str.lower().map(month_numbers),
        'day': result[day],
    }, errors='coerce')
    result['total_nights'] = result[list(NIGHT_PARTS)].sum(axis=1, min_count=len(NIGHT_PARTS))
    result['total_guests'] = result[list(GUEST_PARTS)].sum(axis=1, min_count=len(GUEST_PARTS))
    return result


def build_preprocessor():
    """Impute numeric features and encode nominal categories."""
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scale', RobustScaler()),
    ])
    categories = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='Unknown')),
        ('encode', OneHotEncoder(handle_unknown='ignore')),
    ])
    return ColumnTransformer([
        ('num', numeric, list(NUMERIC)),
        ('cat', categories, list(CATEGORICAL)),
    ])

