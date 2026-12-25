"""Cleaning, feature engineering and train-only preprocessing for hotel bookings."""

from calendar import month_name
from math import inf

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
COUNT_COLUMNS = ('lead_time', *NIGHT_PARTS, *GUEST_PARTS)
RAW_NUMERIC = (TARGET, 'adr', DATE_PARTS[0], DATE_PARTS[2], *COUNT_COLUMNS)


def load_bookings(source):
    return pd.read_csv(source, sep=',', encoding='utf-8', decimal='.', na_values=['NULL'])


def validate(df):
    """Check the schema and parse numeric fields, with clear errors for invalid values."""
    missing = sorted(set(SOURCE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {", ".join(missing)}')
    if df.empty:
        raise ValueError('The source has no bookings.')

    result = df.copy()
    for column in RAW_NUMERIC:
        try:
            values = pd.to_numeric(result[column], errors='raise')
        except (ValueError, TypeError) as error:
            raise ValueError(f'{column} contains a non-numeric value.') from error
        if values.isin([inf, -inf]).any():
            raise ValueError(f'{column} contains an infinite value.')
        result[column] = values

    if not result[TARGET].isin([0, 1]).all():
        raise ValueError(f'{TARGET} must contain only 0 and 1.')
    if result['lead_time'].isna().any():
        raise ValueError('lead_time is required to calculate the booking date.')
    for column in COUNT_COLUMNS:
        values = result[column].dropna()
        if (values.lt(0) | values.mod(1).ne(0)).any():
            raise ValueError(f'{column} must contain non-negative whole numbers.')
    return result


def fix_types(df):
    """Use integer types for the target, date parts and counts."""
    year, _, day = DATE_PARTS
    result = df.copy()
    for column in (year, day):
        values = result[column].dropna()
        if values.mod(1).ne(0).any():
            raise ValueError(f'{column} must contain whole numbers.')
    result[TARGET] = result[TARGET].astype('int8')
    result['lead_time'] = result['lead_time'].astype('int64')
    # Float retains NaN and works with the existing totals and imputer.
    for column in (*NIGHT_PARTS, *GUEST_PARTS, year, day):
        dtype = 'float64' if result[column].isna().any() else 'int64'
        result[column] = result[column].astype(dtype)
    return result


def clean_text(df):
    """Trim text, normalize country codes and recognize missing-value tokens."""
    result = df.copy()
    month = DATE_PARTS[1]
    for column in (*CATEGORICAL, month):
        values = result[column].astype('string').str.strip()
        values = values.mask(values.str.casefold().isin({'', 'null', 'n/a', 'nan'}))
        if column == 'country':
            values = values.str.upper()
        if column == month:
            values = values.str.title()
        result[column] = values.astype(object).where(values.notna(), float('nan'))
    return result


def arrival_dates(df):
    """Assemble a date from the source year, English month name and day."""
    year, month, day = DATE_PARTS
    month_numbers = {name.casefold(): number for number, name in enumerate(month_name) if name}
    return pd.to_datetime({
        'year': df[year],
        'month': df[month].astype('string').str.strip().str.casefold().map(month_numbers),
        'day': df[day],
    }, errors='coerce')


def validate_dates(df):
    """Require a valid arrival date for the chronological train/test split."""
    invalid = arrival_dates(df).isna()
    if invalid.any():
        raise ValueError(f'Invalid or missing arrival date in {invalid.sum()} bookings.')
    return df


def handle_duplicates(df):
    """Count matching full rows and retain them because the source has no booking ID."""
    result = df.copy()
    result.attrs['matching_full_rows'] = int(result.duplicated().sum())
    return result


def handle_missing(df):
    """Label an unknown country and leave numeric gaps for the train-fitted imputer."""
    result = df.copy()
    result['country'] = result['country'].fillna('Unknown')
    return result


def outlier_profile(df):
    """Compare 1.5 × IQR and three-sigma flags for ADR and lead time."""
    rows = []
    for column in ('adr', 'lead_time'):
        values = df[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_flags = values.lt(low) | values.gt(high)
        sigma_flags = values.sub(values.mean()).abs().gt(3 * values.std(ddof=0))
        rows.append({
            'column': column,
            'iqr_low': low,
            'iqr_high': high,
            'iqr_count': int(iqr_flags.sum()),
            'three_sigma_count': int(sigma_flags.sum()),
            'both_count': int((iqr_flags & sigma_flags).sum()),
        })
    return pd.DataFrame(rows).set_index('column')


def handle_outliers(df):
    """Mask negative ADR and preserve large plausible observations for RobustScaler."""
    result = df.copy()
    result['adr'] = result['adr'].mask(result['adr'].lt(0))
    return result


def clean(df):
    """Clean the full input and return the agreed 15 source columns."""
    cleaned = (
        df.pipe(validate)
        .pipe(fix_types)
        .pipe(clean_text)
        .pipe(validate_dates)
        .pipe(handle_duplicates)
        .pipe(handle_outliers)
        .pipe(handle_missing)
    )
    selected = cleaned.loc[:, list(SOURCE_COLUMNS)].copy()
    before = selected.memory_usage(deep=True).sum()
    selected = selected.astype(dict.fromkeys(CATEGORICAL, 'category'))
    selected.attrs['memory_before_category'] = int(before)
    return selected


def add_features(df):
    """Select the agreed fields and derive arrival date and booking totals."""
    missing = sorted(set(SOURCE_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError(f'Missing columns: {", ".join(missing)}')
    result = df.loc[:, list(SOURCE_COLUMNS)].copy()
    result['arrival_date'] = arrival_dates(result)
    result['total_nights'] = result[list(NIGHT_PARTS)].sum(axis=1, min_count=len(NIGHT_PARTS))
    result['children_missing'] = result['children'].isna().astype('int8')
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
        ('flag', 'passthrough', ['children_missing']),
        ('cat', categories, list(CATEGORICAL)),
    ])

