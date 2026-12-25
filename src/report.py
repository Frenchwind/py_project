"""Run with python src/report.py data/raw/hotel_bookings.csv reports."""

import sys
from pathlib import Path

import joblib
import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __package__:
    from . import prep
else:
    import prep


def quality_profile(df):
    """Summarize missing cells, duplicates and IQR flags."""
    metrics = {
        'rows': len(df),
        'columns': df.shape[1],
        'missing_cells_pct': 100 * df.isna().to_numpy().mean(),
        'duplicate_rows': int(df.duplicated().sum()),
    }
    for column in ('adr', 'lead_time'):
        values = pd.to_numeric(df[column], errors='coerce')
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        metrics[f'{column}_iqr_flags'] = int(
            (values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)).sum()
        )
    return pd.Series(metrics, name='value').rename_axis('metric').reset_index()


def make_report(source, target):
    """Export a quality report, chronological partitions and fitted transformers."""
    raw = pd.read_csv(source)
    if raw.empty:
        raise ValueError('The source has no bookings.')
    before = quality_profile(raw)
    cleaner = getattr(prep, 'clean', None)
    if cleaner is None:
        print('Preview: prep.clean is pending. The report uses raw bookings.')
    cleaned = cleaner(raw.copy()) if cleaner is not None else raw.copy()
    after = quality_profile(cleaned)
    featured = prep.add_features(cleaned)
    booking_date = featured['arrival_date'] - pd.to_timedelta(featured['lead_time'], unit='D')
    labels = featured[prep.TARGET]
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError('is_canceled must contain only 0 and 1.')
    if booking_date.isna().any():
        raise ValueError('A booking date could not be calculated from arrival and lead time.')
    order = booking_date.sort_values(kind='stable')
    cutoff = order.iloc[int(0.8 * len(order))]
    train = booking_date.lt(cutoff)
    test = ~train
    if not train.any() or not test.any():
        raise ValueError('At least two distinct booking dates are required for this split.')
    selected = featured[[*prep.NUMERIC, *prep.CATEGORICAL]]
    preprocessor = prep.build_preprocessor()
    x_train = preprocessor.fit_transform(selected.loc[train])
    x_test = preprocessor.transform(selected.loc[test])
    feature_names = preprocessor.get_feature_names_out()

    summary = featured.groupby(['hotel', 'market_segment'], dropna=False).agg(
        bookings=(prep.TARGET, 'size'),
        cancellation_rate=(prep.TARGET, 'mean'),
    ).reset_index()
    pivot = featured.pivot_table(index='hotel', columns=prep.TARGET, aggfunc='size', fill_value=0)
    features = pd.DataFrame({'feature': feature_names})
    split = pd.DataFrame({
        'partition': ['train', 'test'],
        'bookings': [int(train.sum()), int(test.sum())],
        'cancellation_rate': [labels.loc[train].mean(), labels.loc[test].mean()],
        'booking_date_cutoff': [cutoff, cutoff],
        'clean_applied': [cleaner is not None, cleaner is not None],
    })

    output = Path(target)
    output.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output / 'report.xlsx', engine='openpyxl') as writer:
        for name, table in {
            'quality_before': before, 'quality_after': after,
            'summary': summary, 'features': features, 'split': split,
        }.items():
            table.to_excel(writer, sheet_name=name, index=False, freeze_panes=(1, 0))
        pivot.to_excel(writer, sheet_name='target_by_hotel', freeze_panes=(1, 1))
    summary.to_csv(output / 'summary.csv', index=False, encoding='utf-8-sig')
    featured.to_csv(output / 'cleaned.csv', index=False, encoding='utf-8-sig')
    joblib.dump({
        'X_train': x_train, 'X_test': x_test,
        'y_train': labels.loc[train].to_numpy(), 'y_test': labels.loc[test].to_numpy(),
        'feature_names': feature_names,
    }, output / 'train_test.joblib')
    joblib.dump(preprocessor, output / 'preprocessor.joblib')

    fig, ax = plt.subplots(layout='constrained')
    by_hotel = featured.groupby('hotel')[prep.TARGET].mean() * 100
    by_hotel.plot.bar(ax=ax, rot=0, color='#3976a8')
    ax.set(title='Доля отмен по типам отелей', xlabel='Тип отеля', ylabel='Отмены, %')
    fig.savefig(output / 'cancellation_by_hotel.png', dpi=150, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(layout='constrained')
    ax.hist(featured['lead_time'].dropna(), bins=25, color='#3976a8')
    ax.set(title='За сколько дней бронируют отель?', xlabel='Дней до заезда',
           ylabel='Количество бронирований')
    fig.savefig(output / 'lead_time.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(split.to_string(index=False))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('Usage: python src/report.py data/raw/hotel_bookings.csv reports')
    make_report(sys.argv[1], sys.argv[2])

