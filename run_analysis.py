import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

pd.set_option('display.max_columns', None)

DATA_DIR = Path('.')
OUTPUT_DIR = Path('outputs')
OUTPUT_DIR.mkdir(exist_ok=True)

TRANSACTION_COLUMNS = [
    'gid', 'gnaf_pid', 'street', 'suburb', 'bedrooms', 'bathrooms',
    'garage_spaces', 'building_size', 'land_size', 'dat', 'price',
    'hedonic_price', 'yield', 'property_type', 'market', 'source'
]
transactions = pd.read_parquet(DATA_DIR / 'transactions.parquet', columns=TRANSACTION_COLUMNS)
addresses = pd.read_parquet(
    DATA_DIR / 'gnaf_prop.parquet',
    columns=['gnaf_pid', 'address', 'locality_name', 'postcode', 'latitude', 'longitude']
)

transactions = transactions.rename(columns={'suburb': 'raw_suburb'})
transactions['sale_date'] = pd.to_datetime(transactions['dat'])
transactions['suburb'] = transactions['raw_suburb'].str.title().str.strip()
transactions['sale_year'] = transactions['sale_date'].dt.year
transactions['sale_quarter'] = transactions['sale_date'].dt.to_period('Q')
transactions['price_per_sqm'] = np.where(
    transactions['land_size'] > 0,
    transactions['price'] / transactions['land_size'],
    np.nan
)
transactions['value_gap_pct'] = np.where(
    transactions['hedonic_price'] > 0,
    (transactions['hedonic_price'] - transactions['price']) / transactions['hedonic_price'],
    np.nan
)
transactions['suburb'] = transactions['suburb'].replace('', np.nan)
transactions = transactions.dropna(subset=['suburb', 'price', 'sale_date'])
addresses['suburb'] = addresses['locality_name'].str.title().str.strip()
addresses = addresses.drop_duplicates(subset='gnaf_pid')

analysis_end = transactions['sale_date'].max()
analysis_start = analysis_end - pd.DateOffset(years=3)
recent_transactions = transactions[transactions['sale_date'] >= analysis_start].copy()

current_window_start = analysis_end - pd.DateOffset(years=1)
previous_window_start = analysis_end - pd.DateOffset(years=2)

current_sales = recent_transactions[recent_transactions['sale_date'] >= current_window_start]
previous_sales = recent_transactions[
    (recent_transactions['sale_date'] >= previous_window_start) &
    (recent_transactions['sale_date'] < current_window_start)
]

suburb_current = current_sales.groupby('suburb').agg(
    median_price=('price', 'median'),
    sales_count=('price', 'size'),
    median_value_gap=('value_gap_pct', 'median'),
    median_land_size=('land_size', 'median'),
    median_yield=('yield', 'median'),
    price_per_sqm=('price_per_sqm', 'median')
).reset_index()

suburb_previous = previous_sales.groupby('suburb').agg(
    median_price_prev=('price', 'median')
).reset_index()

stock = addresses.groupby('suburb').agg(property_stock=('gnaf_pid', 'nunique')).reset_index()

def price_volatility(group: pd.DataFrame) -> float:
    series = (
        group.set_index('sale_date')
        .sort_index()['price']
        .resample('Q')
        .median()
    )
    return series.pct_change().std()

volatility = (
    recent_transactions.groupby('suburb').apply(price_volatility)
    .reset_index(name='price_volatility')
)

suburb_metrics = (suburb_current
    .merge(suburb_previous, on='suburb', how='left')
    .merge(stock, on='suburb', how='left')
    .merge(volatility, on='suburb', how='left')
)
suburb_metrics['yoy_growth'] = (
    (suburb_metrics['median_price'] - suburb_metrics['median_price_prev']) /
    suburb_metrics['median_price_prev']
)
suburb_metrics['turnover_ratio'] = suburb_metrics['sales_count'] / suburb_metrics['property_stock']

def min_max_scale(series: pd.Series) -> pd.Series:
    series = series.replace([np.inf, -np.inf], np.nan)
    if series.nunique(dropna=True) <= 1:
        return pd.Series(0.5, index=series.index)
    return (series - series.min()) / (series.max() - series.min())

score_df = suburb_metrics.copy()
score_df['growth_component'] = min_max_scale(score_df['yoy_growth'])
score_df['liquidity_component'] = min_max_scale(score_df['turnover_ratio'])
score_df['value_gap_component'] = min_max_scale(score_df['median_value_gap'])
score_df['land_component'] = min_max_scale(score_df['median_land_size'])
score_df['stability_component'] = 1 - min_max_scale(score_df['price_volatility'])
score_df['opportunity_yield_score'] = (
    0.35 * score_df['growth_component'] +
    0.25 * score_df['liquidity_component'] +
    0.20 * score_df['value_gap_component'] +
    0.10 * score_df['land_component'] +
    0.10 * score_df['stability_component']
)
leaderboard = score_df.sort_values('opportunity_yield_score', ascending=False).head(12)
leaderboard.to_csv(OUTPUT_DIR / 'suburb_leaderboard.csv', index=False)

recent_sales = current_sales.copy()
recent_sales = recent_sales.merge(
    score_df[['suburb', 'opportunity_yield_score', 'yoy_growth', 'turnover_ratio', 'median_value_gap']],
    on='suburb',
    how='left'
)
recent_sales = recent_sales.merge(
    addresses[['gnaf_pid', 'address', 'postcode', 'latitude', 'longitude']],
    on='gnaf_pid',
    how='left'
)
recent_sales['value_gap_pct'] = np.where(
    recent_sales['hedonic_price'] > 0,
    (recent_sales['hedonic_price'] - recent_sales['price']) / recent_sales['hedonic_price'],
    np.nan
)
recent_sales = recent_sales.drop_duplicates(subset=['gid', 'gnaf_pid', 'sale_date', 'price'])

top_properties = recent_sales.sort_values('opportunity_yield_score', ascending=False).head(15)
top_properties.to_csv(OUTPUT_DIR / 'top_properties.csv', index=False)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    score_df['yoy_growth'],
    score_df['turnover_ratio'],
    c=score_df['median_value_gap'],
    s=100 * score_df['opportunity_yield_score'].fillna(0.3),
    cmap='viridis',
    alpha=0.7
)
plt.axvline(0, color='grey', linestyle='--', linewidth=1)
plt.title('Suburb growth momentum vs liquidity')
plt.xlabel('YoY median price growth (current vs prior year)')
plt.ylabel('Turnover ratio (sales / dwelling stock)')
plt.colorbar(scatter, label='Median value gap (hedonic - price) %')
plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'growth_vs_liquidity.png', dpi=200)

print('Suburb leaderboard -> outputs/suburb_leaderboard.csv')
print('Top properties -> outputs/top_properties.csv')
print('Scatter plot -> outputs/growth_vs_liquidity.png')
