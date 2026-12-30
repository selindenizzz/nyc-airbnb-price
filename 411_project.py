#!/usr/bin/env python
# coding: utf-8
# STAT 411 term project - Python script exported from 411_project.ipynb.
# Run from the project folder:  python 411_project.py   (about 20-25 minutes; needs data/AB_NYC_2019.csv)

# # STAT 411 Term Project: Predicting NYC Airbnb Prices (AB_NYC_2019)
# 
# ## A. Introduction & Data Source
# 
# **Problem.** Hosts and guests in New York City need to know what a fair nightly price for a listing is.
# 
# **Aim.** Explain and predict the nightly `price` of an Airbnb listing from its location, room type,
# booking rules, review activity and availability, using the full data mining pipeline
# (cleaning → missing data → EDA → confirmatory tests → feature engineering → statistical models).
# 
# **Source.** Inside Airbnb, New York City listings 2019 (Kaggle: *New York City Airbnb Open Data*), file `data/AB_NYC_2019.csv`.



# A.1 Setup and data loading
import numpy as np
import pandas as pd
import matplotlib
if __name__ == '__main__' and 'ipykernel' not in __import__('sys').modules:
    matplotlib.use('Agg')         # run as a script: figures are saved to figures/, not shown on screen
import matplotlib.pyplot as plt
try:
    from IPython.display import display
except ImportError:              # plain Python without IPython: print tables instead
    display = print
import seaborn as sns

SEED = 411                        # one seed used everywhere for reproducibility
np.random.seed(SEED)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

df_raw = pd.read_csv('data/AB_NYC_2019.csv')
print('Rows x columns:', df_raw.shape)
display(df_raw.head())




# A.2 Variable description table (Table 1 in the report)
descriptions = {
    'id': 'Listing ID',
    'name': 'Listing title (free text)',
    'host_id': 'Host ID',
    'host_name': 'Host first name',
    'neighbourhood_group': 'Borough (5 levels)',
    'neighbourhood': 'Neighbourhood within borough',
    'latitude': 'Latitude of listing',
    'longitude': 'Longitude of listing',
    'room_type': 'Entire home/apt, Private room, Shared room',
    'price': 'Nightly price in USD (RESPONSE)',
    'minimum_nights': 'Minimum number of nights per booking',
    'number_of_reviews': 'Total number of reviews',
    'last_review': 'Date of the most recent review',
    'reviews_per_month': 'Average reviews per month',
    'calculated_host_listings_count': 'Number of listings the host has',
    'availability_365': 'Days available for booking in the next year',
}
role = {'id': 'Identifier', 'host_id': 'Identifier', 'name': 'Text', 'host_name': 'Text',
        'neighbourhood_group': 'Categorical', 'neighbourhood': 'Categorical', 'room_type': 'Categorical',
        'last_review': 'Date', 'price': 'Continuous (response)'}

var_table = pd.DataFrame({
    'Type': [role.get(c, 'Numeric') for c in df_raw.columns],
    'pandas dtype': df_raw.dtypes.astype(str).values,
    'Unique values': df_raw.nunique().values,
    'Missing (n)': df_raw.isna().sum().values,
    'Missing (%)': (df_raw.isna().mean() * 100).round(2).values,
    'Description': [descriptions[c] for c in df_raw.columns],
}, index=df_raw.columns)
display(var_table)




# A.3 Does the data set meet the guideline requirements (Section 2 of the project PDF)?
n_cat = sum(t == 'Categorical' for t in role.values())
checks = pd.DataFrame({
    'Requirement': ['>= 200 observations', '>= 10 variables', '2-5 qualitative variables',
                    'Clear response variable', 'Contains missing values', 'Not a time series'],
    'This data set': [f'{df_raw.shape[0]:,} rows', f'{df_raw.shape[1]} columns',
                      f'{n_cat} (borough, neighbourhood, room type)', 'price (continuous)',
                      f"{df_raw.isna().sum().sum():,} empty cells ({df_raw.isna().mean().mean()*100:.1f}% of all cells)",
                      'Cross-section of listings; last_review is only a date column'],
})
display(checks)


# ## B. Data Cleaning & Preprocessing – Part 1: Tidying the data
# 
# The identifier and text columns stay in the data for now, because they are needed to find
# duplicated listings. Every cleaning action is written to `clean_log`, which becomes the cleaning
# table in the report.



# B.1 Duplicate check (Table 2 in the report)
r = df_raw
clean_log = []                    # one entry per cleaning action: step, issue, action, rows affected

name_norm = r['name'].str.lower().str.strip()          # title without case / spacing differences
dup_checks = {
    'Identical rows (all 16 columns)':           r.duplicated(),
    'Repeated listing id':                       r['id'].duplicated(),
    'Identical rows except id':                  r.drop(columns='id').duplicated(),
    'Same host + location + title':              r.duplicated(['host_id', 'latitude', 'longitude', 'name']),
    'Same host + title (case-insensitive)':      pd.concat([r['host_id'], name_norm], axis=1).duplicated() & r['name'].notna(),
    'Same host + location + room type + price':  r.duplicated(['host_id', 'latitude', 'longitude',
                                                               'room_type', 'price']),
}
dup_table = pd.DataFrame({'Duplicated rows (n)': {k: int(v.sum()) for k, v in dup_checks.items()}})
dup_table['Share (%)'] = (dup_table['Duplicated rows (n)'] / len(r) * 100).round(3)
display(dup_table)




# B.1 (cont.) Inspect the near-duplicates
key = ['host_id', 'latitude', 'longitude', 'room_type', 'price']
near = r[r.duplicated(key, keep=False)].sort_values(key)
print('Same host + location + room type + price -> listings:', len(near), '| groups:', near.groupby(key).ngroups)
display(near[['id', 'host_id', 'name', 'neighbourhood', 'room_type', 'price',
              'minimum_nights', 'number_of_reviews', 'availability_365']])

same_title = pd.concat([r['host_id'], name_norm], axis=1).duplicated(keep=False) & r['name'].notna()
st = r[same_title].sort_values(['host_id', 'name'])
print('Same host + same title -> listings:', len(st), '| hosts:', st['host_id'].nunique())
# Do these listings differ in location / room type / price?  (if they do, they are separate units)
g = st.assign(name_n=name_norm[same_title]).groupby(['host_id', 'name_n'])
differs = pd.DataFrame({c: g[c].nunique().gt(1) for c in ['latitude', 'room_type', 'price', 'availability_365']})
print('Share of same-title groups whose members differ in ...')
print((differs.mean() * 100).round(1).astype(str) + ' %')
display(st[['id', 'host_id', 'name', 'neighbourhood', 'latitude', 'longitude', 'room_type', 'price']].head(8))


# **B.1 result.** There are no duplicated records: no repeated id and no rows that are identical on
# the other 15 columns. 468 listings (143 hosts) share a title with another listing of the same host,
# but every one of them has its own id and its own coordinates, and most differ in price or availability.
# They are separate rooms of hotels and apart-hotels (e.g. *Hillside Hotel*, *Aloft*, *Sonder*) that list
# each room on its own. All of them are kept.



# B.1 log entry
clean_log.append({'Step': 'B.1', 'Issue': 'Duplicated records', 'Rule': 'identical rows / repeated id',
                  'Rows affected': 0, 'Action': 'none (468 same-title listings are separate hotel rooms, kept)'})
display(pd.DataFrame(clean_log))


# ### B.2 Format and uniformity checks
# Are the values stored in the right type and in a single format? (lecture note 3: *corrupted entries*,
# *uniformity*)



# B.2a Data types: numeric columns must contain only numbers, the date column only valid dates
num_cols = ['latitude', 'longitude', 'price', 'minimum_nights', 'number_of_reviews',
            'reviews_per_month', 'calculated_host_listings_count', 'availability_365']
lr = pd.to_datetime(r['last_review'], format='%Y-%m-%d', errors='coerce')
type_check = pd.DataFrame({
    'Check': [f'{c} is numeric' for c in num_cols] +
             ['last_review: non-empty values that are not a valid YYYY-MM-DD date'],
    'Problems (n)': [int((~r[c].apply(lambda v: isinstance(v, (int, float, np.integer, np.floating)))).sum())
                     for c in num_cols] +
                    [int((lr.isna() & r['last_review'].notna()).sum())],
})
print('last_review range:', lr.min().date(), 'to', lr.max().date())
display(type_check)




# B.2b Spelling / spacing / case of the categorical levels
cat_cols = ['neighbourhood_group', 'neighbourhood', 'room_type']
level_check = pd.DataFrame({
    'Levels (raw)': [r[c].nunique() for c in cat_cols],
    'Levels after strip + lower-case': [r[c].str.strip().str.lower().nunique() for c in cat_cols],
    'Values with leading/trailing spaces': [int((r[c] != r[c].str.strip()).sum()) for c in cat_cols],
}, index=cat_cols)
display(level_check)
print('Boroughs  :', sorted(r['neighbourhood_group'].unique()))
print('Room types:', sorted(r['room_type'].unique()))
# Every neighbourhood must belong to exactly one borough
nb_per_hood = r.groupby('neighbourhood')['neighbourhood_group'].nunique()
print('Neighbourhoods that appear in more than one borough:', int((nb_per_hood > 1).sum()))




# B.2c Units and ranges: price in whole USD, counts are non-negative integers,
#      coordinates inside the New York City area (lat 40.49-40.92, lon -74.26 to -73.69)
int_cols = ['price', 'minimum_nights', 'number_of_reviews', 'calculated_host_listings_count', 'availability_365']
range_check = pd.DataFrame({'Min': r[num_cols].min(), 'Max': r[num_cols].max()})
range_check['Negative (n)'] = (r[num_cols] < 0).sum().where(~range_check.index.isin(['latitude', 'longitude']))
range_check['Non-integer (n)'] = pd.Series({c: int((r[c] % 1 != 0).sum()) for c in int_cols})
display(range_check)   # empty cell = check does not apply (coordinates are negative / decimal by nature)
outside = ~r['latitude'].between(40.49, 40.92) | ~r['longitude'].between(-74.26, -73.69)
print('Listings outside the NYC bounding box:', int(outside.sum()))


# **B.2 result.** No format problems: every numeric column holds only numbers, every `last_review` is a
# valid date (2011-03-28 to 2019-07-08, the scrape date), the categorical levels have no spelling,
# spacing or case variants, each neighbourhood belongs to exactly one borough, price is in whole US dollars,
# and all listings lie inside New York City. Two value problems are visible and are handled in B.3:
# `price` = 0 (min) and `minimum_nights` up to 1,250.



# B.2 log entry
clean_log.append({'Step': 'B.2', 'Issue': 'Format / uniformity (types, dates, spelling, units, coordinates)',
                  'Rule': 'type, level and range checks', 'Rows affected': 0, 'Action': 'none needed'})
display(pd.DataFrame(clean_log))


# ### B.3 Consistency rules
# Is every record internally logical? (lecture note 3: *consistency*, *accuracy*). Nothing is removed here;
# the rows that break a rule are only counted and inspected. The decision is taken in B.4.



# B.3a Consistency rules (Table 2 in the report)
SCRAPE_DATE = pd.Timestamp('2019-07-08')          # date the data were collected (= latest last_review)
host_n = r.groupby('host_id')['id'].transform('size')   # listings of the host that are in this file

rules = {
    'price = 0 (a listing cannot be free)':                      r['price'] == 0,
    'minimum_nights > 365 (more than one year)':                 r['minimum_nights'] > 365,
    'reviews = 0 but reviews_per_month is filled':               (r['number_of_reviews'] == 0) & r['reviews_per_month'].notna(),
    'reviews > 0 but reviews_per_month is empty':                (r['number_of_reviews'] > 0) & r['reviews_per_month'].isna(),
    'reviews = 0 but last_review is filled':                     (r['number_of_reviews'] == 0) & r['last_review'].notna(),
    'reviews > 0 but last_review is empty':                      (r['number_of_reviews'] > 0) & r['last_review'].isna(),
    'last_review after the scrape date':                         lr > SCRAPE_DATE,
    'reviews_per_month > number_of_reviews':                     r['reviews_per_month'] > r['number_of_reviews'],
    'availability_365 outside 0-365':                            ~r['availability_365'].between(0, 365),
    'host listings count < listings of that host in the file':   r['calculated_host_listings_count'] < host_n,
}
rule_table = pd.DataFrame({'Rows breaking the rule (n)': {k: int(v.sum()) for k, v in rules.items()}})
rule_table['Share (%)'] = (rule_table.iloc[:, 0] / len(r) * 100).round(3)
display(rule_table)




# B.3b The rows behind the rules that are broken
show = ['id', 'name', 'neighbourhood_group', 'room_type', 'price', 'minimum_nights',
        'number_of_reviews', 'reviews_per_month', 'last_review', 'availability_365']
for k, v in rules.items():
    if v.sum() > 0:
        print(f'\n=== {k}: {int(v.sum())} rows')
        display(r.loc[v, show].sort_values(show[4:6], ascending=False).head(15))

print('\nminimum_nights: how many listings sit at the common long-stay values?')
print(r['minimum_nights'].value_counts().loc[lambda s: s.index.isin([30, 31, 60, 90, 120, 180, 365])].sort_index())


# **B.3 result.** 8 of the 10 rules hold for every listing. The review columns agree with each other:
# `reviews_per_month` and `last_review` are empty exactly when `number_of_reviews` = 0, so their missingness
# is structural (handled in B.6). Two rules are broken:
# 
# * **price = 0 (11 listings).** 10 of them have reviews, so guests did stay and pay; the price was simply
#   not recorded. The true value of the response is unknown.
# * **minimum_nights > 365 (14 listings, 366 to 1,250 nights).** A minimum stay of more than a year does
#   not fit a short-term rental, and 999 (3 listings) looks like a placeholder. Values up to 365 are
#   plausible: 30 nights (3,760 listings) matches the NYC rule that restricts whole-apartment rentals shorter than 30 days, and 365
#   (29 listings) are one-year sublets.
# 
# These 25 rows are treated in B.4.

# ### B.4 Removing the invalid values
# Decision: both groups are deleted (25 rows, 0.05% of the data).
# 
# * **price = 0:** the response is unknown. Imputing the response would make the model learn our own
#   guesses, and log(price), needed later, is undefined at 0.
# * **minimum_nights > 365:** inconsistent with short-term renting, and 999 is a placeholder. Alternatives
#   considered: capping at 365 (would turn a placeholder into a real-looking value) and setting to missing
#   and imputing (would mix real missingness with the simulated missingness of B.9). With only 14 rows,
#   deletion is the simplest choice and does not change the data.



# B.4 Remove the invalid rows and log the step
df = df_raw.copy()
n0 = len(df)
for rule, step in [('price = 0 (a listing cannot be free)', 'B.4a'),
                   ('minimum_nights > 365 (more than one year)', 'B.4b')]:
    bad = rules[rule].reindex(df.index)
    df = df[~bad]
    clean_log.append({'Step': step, 'Issue': rule, 'Rule': 'consistency rule (B.3)',
                      'Rows affected': int(bad.sum()), 'Action': 'rows deleted'})
print(f'Rows: {n0:,} -> {len(df):,}  (removed {n0 - len(df)}, {(n0 - len(df)) / n0 * 100:.3f}%)')
print('price min:', df['price'].min(), '| minimum_nights max:', df['minimum_nights'].max())
display(pd.DataFrame(clean_log))


# ### B.5 Outlier audit
# Extreme but valid values are found here (lecture note 3: *data auditing*). Nothing is removed in this
# cell; the decision for each variable is taken after looking at the listings behind the extremes.



# B.5a IQR rule for every numeric variable (on the raw scale and, for price, on the log scale)
def iqr_flags(s):
    q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    return (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr), q1 - 1.5 * iqr, q3 + 1.5 * iqr

rows = []
for c in ['price', 'minimum_nights', 'number_of_reviews', 'reviews_per_month',
          'calculated_host_listings_count', 'availability_365']:
    s = df[c].dropna(); f, lo, hi = iqr_flags(s)
    rows.append({'Variable': c, 'Lower fence': round(lo, 2), 'Upper fence': round(hi, 2),
                 'Outliers (n)': int(f.sum()), 'Outliers (%)': round(f.mean() * 100, 2), 'Max': s.max(),
                 'Skewness': round(s.skew(), 2)})
f, lo, hi = iqr_flags(np.log(df['price']))
rows.append({'Variable': 'log(price)', 'Lower fence': round(np.exp(lo), 2), 'Upper fence': round(np.exp(hi), 2),
             'Outliers (n)': int(f.sum()), 'Outliers (%)': round(f.mean() * 100, 2),
             'Max': df['price'].max(), 'Skewness': round(np.log(df['price']).skew(), 2)})
outlier_table = pd.DataFrame(rows).set_index('Variable')
display(outlier_table)     # log(price) fences are shown back on the dollar scale




# B.5b Box plots: price on the raw and the log scale
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
sns.boxplot(x=df['price'], ax=ax[0], color='#257de0', fliersize=2)
ax[0].set_title('price (USD)')
sns.boxplot(x=np.log(df['price']), ax=ax[1], color='#257de0', fliersize=2)
ax[1].set_title('log(price)')
plt.tight_layout(); plt.show()




# B.5c Who are the expensive listings?
print('Listings by price band and room type')
bands = pd.cut(df['price'], [0, 500, 1000, 2000, 5000, 10000], right=True)
display(pd.crosstab(bands, df['room_type'], margins=True))

print('Top 25 prices')
display(df.sort_values('price', ascending=False)
          [['id', 'name', 'neighbourhood_group', 'room_type', 'price', 'minimum_nights',
            'number_of_reviews', 'availability_365', 'calculated_host_listings_count']].head(25))

print('Round "placeholder-like" prices (9,999 / 10,000) and listings >= $1,000 with no reviews and no availability')
print('price in {9999, 10000}:', int(df['price'].isin([9999, 10000]).sum()))
print('price >= 1000 & reviews = 0 & availability = 0:',
      int(((df['price'] >= 1000) & (df['number_of_reviews'] == 0) & (df['availability_365'] == 0)).sum()))


# **B.5 result and decision: all outliers are kept.**
# 
# * On the raw scale the IQR rule flags 5-14% of most variables, because they are strongly right-skewed
#   (price skewness 19.1). These are natural long tails (30-night rentals, hosts with many listings,
#   popular listings), not errors. On the log scale only 1.3% of prices are flagged (fences $17-$707).
# * 239 listings (0.49%) cost more than $1,000. Many are plausibly real (a yacht, townhouses, a mansion,
#   event and film spaces).
# * Six listings are priced at exactly $9,999 or $10,000: ordinary rooms and one-bedroom flats at 54-154
#   times the median of their neighbourhood and room type, some with long minimum stays or a closed
#   calendar. They look like entry errors or monthly prices, but this cannot be proven, so they are
#   **kept** and flagged (`price_flag`). Their influence is checked with Cook's distance in part F, and a
#   decision is taken there.
# * The skewness is handled by transformations in E/F, chosen from the assumption checks of the models.



# B.5 log entry + flag of the suspicious prices (used in F)
df['price_flag'] = df['price'].isin([9999, 10000])
clean_log.append({'Step': 'B.5', 'Issue': 'Outliers (IQR rule) incl. 6 listings at $9,999-10,000',
                  'Rule': '1.5 x IQR, raw and log scale', 'Rows affected': 0,
                  'Action': 'kept; skewness handled by transformation, influence checked in F'})
print('Flagged prices:', int(df['price_flag'].sum()))
display(pd.DataFrame(clean_log))


# ### B.6 Structural missingness
# `reviews_per_month` and `last_review` are empty exactly for the listings with `number_of_reviews` = 0
# (B.3). Nothing was lost: no review was ever written, so there is nothing to compute. This is
# *structural* missingness, not missing information, and it is not imputed with a model.
# 
# * `reviews_per_month` → 0. A listing without reviews has, by definition, 0 reviews per month (an exact
#   value, not an estimate). Imputing it with k-NN would invent a positive rate for listings that have none.
# * `last_review` is a date and cannot be set to 0. It is converted to a date type and left empty; how
#   listings without reviews enter the date-based feature is decided in part E.



# B.6 Fill the structural missingness of reviews_per_month and log the step
no_rev = df['number_of_reviews'] == 0
print('Listings with no reviews:', int(no_rev.sum()))
print('Empty reviews_per_month among them:', int(df.loc[no_rev, 'reviews_per_month'].isna().sum()),
      '| among listings with reviews:', int(df.loc[~no_rev, 'reviews_per_month'].isna().sum()))

df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
df['last_review'] = pd.to_datetime(df['last_review'])
clean_log.append({'Step': 'B.6', 'Issue': 'Structural NaN: reviews_per_month / last_review when reviews = 0',
                  'Rule': 'number_of_reviews = 0', 'Rows affected': int(no_rev.sum()),
                  'Action': 'reviews_per_month set to 0; last_review kept empty (handled in E)'})
print('\nMissing values now:')
print(df.isna().sum()[lambda s: s > 0])


# ### B.7 Columns and data types
# * Dropped: `id` (record identifier) and `host_name` (personal data, no information on price).
# * `host_id` is **not a predictor** (the host size is already in `calculated_host_listings_count`), but it is
#   kept aside as a grouping key: hotels list many identical rooms, and in part F listings of one host should
#   not be split between train and test (leakage check).
# * `name` is kept until part E to build text features (title length, keywords such as *luxury*).
# * `neighbourhood` (221 levels) and `last_review` are kept for EDA and feature engineering.
# * The three qualitative variables get the `category` type.



# B.7 Drop columns, set types, log the step
df = df.drop(columns=['id', 'host_name'])
for c in ['neighbourhood_group', 'neighbourhood', 'room_type']:
    df[c] = df[c].astype('category')
clean_log.append({'Step': 'B.7', 'Issue': 'Irrelevant columns (relevance)', 'Rule': 'identifier / personal data',
                  'Rows affected': 0, 'Action': 'dropped id, host_name; host_id kept only as grouping key'})
print('Shape:', df.shape)
display(df.dtypes.to_frame('dtype').T)


# ### B.8 Verification
# After cleaning, every rule from B.2-B.3 is run again on the cleaned data (lecture note 3: *data
# verification*).



# B.8 Re-run the checks on the cleaned data
verify = {
    'duplicated rows (excluding name)':        int(df.drop(columns='name').duplicated().sum()),
    'price <= 0':                              int((df['price'] <= 0).sum()),
    'minimum_nights outside 1-365':            int((~df['minimum_nights'].between(1, 365)).sum()),
    'availability_365 outside 0-365':          int((~df['availability_365'].between(0, 365)).sum()),
    'reviews_per_month empty':                 int(df['reviews_per_month'].isna().sum()),
    'reviews = 0 but reviews_per_month > 0':   int(((df['number_of_reviews'] == 0) & (df['reviews_per_month'] > 0)).sum()),
    'reviews > 0 but last_review empty':       int(((df['number_of_reviews'] > 0) & df['last_review'].isna()).sum()),
    'last_review after scrape date':           int((df['last_review'] > SCRAPE_DATE).sum()),
    'coordinates outside NYC':                 int((~df['latitude'].between(40.49, 40.92) | ~df['longitude'].between(-74.26, -73.69)).sum()),
}
verify_table = pd.Series(verify, name='Violations (n)').to_frame()
assert verify_table['Violations (n)'].sum() == 0, 'a rule is still broken'
print(f'All {len(verify)} checks pass. Clean data: {df.shape[0]:,} rows x {df.shape[1]} columns')
display(verify_table)




# B.8 Cleaning summary (Table 2 in the report)
clean_table = pd.DataFrame(clean_log)
display(clean_table)


# ### B.9 Creating artificial missing values
# After B.6 the data contain no real missing information (the empty review cells were structural), so,
# as the guideline requires, missingness is created at random (seed 411) in 5-10% of the values of three
# predictors. *5-10% of the data* is read **per variable**; the share of all cells and of rows is reported
# as well.
# 
# | Variable | Rate | Mechanism | How it is generated |
# |---|---|---|---|
# | `minimum_nights` | 6% | MCAR | every listing has the same probability |
# | `reviews_per_month` | 8% | MCAR | every listing has the same probability |
# | `availability_365` | ~8% | MAR | probability depends on the fully observed number of host listings: 5% (1 listing), 10% (2), 14% (3-5), 18% (6+) |
# 
# * The response `price` and the MAR driver `calculated_host_listings_count` stay fully observed: the
#   response must not be imputed, and under MAR the cause of missingness must be observed.
# * No MNAR variable is created: MAR and MNAR cannot be told apart from the observed data
#   (lecture note 4), so an MNAR mechanism could not be analysed, only asserted.
# * The three masks are drawn independently, so some rows miss more than one value (needed for the
#   pattern analysis in C.3).
# * `df_complete` keeps the true values. It is used **only** to check the accuracy of the imputation;
#   everything else (C-G) uses the incomplete data and, after imputation, the imputed data.



# B.9a Create the missingness (seed 411)
rng = np.random.default_rng(SEED)
df_complete = df.copy()                       # ground truth, used only to check the imputation
df_miss = df.copy()

host_group = pd.cut(df['calculated_host_listings_count'], [0, 1, 2, 5, np.inf],
                    labels=['1', '2', '3-5', '6+'])
p_avail = host_group.map({'1': .05, '2': .10, '3-5': .14, '6+': .18}).astype(float)

masks = {
    'minimum_nights':    rng.random(len(df)) < .06,
    'reviews_per_month': rng.random(len(df)) < .08,
    'availability_365':  rng.random(len(df)) < p_avail.values,
}
for c, m in masks.items():
    df_miss.loc[m, c] = np.nan

model_cols = ['neighbourhood_group', 'neighbourhood', 'latitude', 'longitude', 'room_type', 'price',
              'minimum_nights', 'number_of_reviews', 'reviews_per_month',
              'calculated_host_listings_count', 'availability_365']        # the analysis variables
miss_summary = pd.DataFrame({
    'Mechanism': ['MCAR', 'MCAR', 'MAR (host listings)'],
    'Missing (n)': [int(m.sum()) for m in masks.values()],
    'Missing (%)': [round(m.mean() * 100, 2) for m in masks.values()],
}, index=list(masks))
display(miss_summary)
print(f"Missing cells among the {len(model_cols)} analysis variables: "
      f"{df_miss[model_cols].isna().mean().mean() * 100:.2f}%")
print(f"Rows with at least one missing value: {df_miss[model_cols].isna().any(axis=1).mean() * 100:.2f}%")
print('\navailability_365 missing rate by host group:')
print((df_miss['availability_365'].isna().groupby(host_group, observed=True).mean() * 100).round(1).astype(str) + ' %')




# B.9b Effect of the missingness on the observed data (possible only because the truth is known)
eff = pd.DataFrame({
    'True mean (complete)': df_complete[list(masks)].mean(),
    'Observed mean (incomplete)': df_miss[list(masks)].mean(),
})
eff['Difference (%)'] = ((eff.iloc[:, 1] / eff.iloc[:, 0] - 1) * 100).round(2)
display(eff.round(2))

hidden_rpm0 = int((masks['reviews_per_month'] & (df['number_of_reviews'] == 0)).sum())
print(f'Hidden reviews_per_month values whose listing has 0 reviews (true value known to be 0): {hidden_rpm0}')

# Save both versions
df_complete.to_csv('data/AB_NYC_clean.csv')
df_miss.to_csv('data/AB_NYC_missing.csv')
clean_log.append({'Step': 'B.9', 'Issue': 'No real missing information left (guideline: create 5-10%)',
                  'Rule': 'MCAR 6% / MCAR 8% / MAR ~8%, seed 411',
                  'Rows affected': int(df_miss[list(masks)].isna().any(axis=1).sum()),
                  'Action': 'values set to NaN; truth kept in df_complete'})
print('Saved data/AB_NYC_clean.csv and data/AB_NYC_missing.csv')


# ## C. Exploratory Data Analysis (on the data WITH missing values)
# As the guideline requires, EDA is done before imputation, on `df_miss`. Each statistic uses the
# observed values of the variables involved (available-case analysis, lecture note 4).
# 
# ### C.1 Univariate analysis



# C.1 Plot style (used for every figure) and descriptive statistics of the numeric variables
from pathlib import Path
from scipy import stats

FIG = Path('figures'); FIG.mkdir(exist_ok=True)
BLUE, INK, MUTED, GRID = '#257de0', '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman'], 'font.size': 8,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'axes.titlesize': 8.5, 'axes.titleweight': 'bold',
    'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.grid': True, 'grid.color': GRID,
    'grid.linewidth': 0.6, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 200, 'savefig.bbox': 'tight',
})

# Print sizes for the IEEE two-column layout (inches): one column / full page width
HALF, FULL = 3.5, 7.16
# Readable names for figures and tables
LABELS = {'price': 'Price (USD)', 'minimum_nights': 'Minimum nights', 'number_of_reviews': 'Number of reviews',
          'reviews_per_month': 'Reviews per month', 'calculated_host_listings_count': 'Host listings',
          'availability_365': 'Availability (days/year)', 'latitude': 'Latitude', 'longitude': 'Longitude',
          'neighbourhood_group': 'Borough', 'room_type': 'Room type', 'neighbourhood': 'Neighbourhood'}
SHORT = {'price': 'Price', 'minimum_nights': 'Min. nights', 'number_of_reviews': 'Reviews',
         'reviews_per_month': 'Reviews/month', 'calculated_host_listings_count': 'Host listings',
         'availability_365': 'Availability', 'latitude': 'Latitude', 'longitude': 'Longitude'}

eda_cols = ['price', 'minimum_nights', 'number_of_reviews', 'reviews_per_month',
            'calculated_host_listings_count', 'availability_365', 'latitude', 'longitude']
x = df_miss[eda_cols]
desc = pd.DataFrame({
    'n (observed)': x.count(), 'Missing (%)': (x.isna().mean() * 100).round(1),
    'Mean': x.mean(), 'SD': x.std(), 'Min': x.min(), 'Q1': x.quantile(.25), 'Median': x.median(),
    'Q3': x.quantile(.75), 'Max': x.max(), 'Skewness': x.skew(), 'Kurtosis': x.kurt(),
    'Zeros (%)': ((x == 0).sum() / x.count() * 100).round(1),   # share of the observed values
})
display(desc.round(2))    # Table 4 in the report




# C.1 Histogram (top) + box plot (bottom) for every numeric variable  -> Figure 1
# Strongly skewed variables: histogram on a log(1 + x) axis labelled in original units, so the shape is
# readable; the box plot below stays on the raw scale to show the outliers.
LOG_VARS = ['price', 'minimum_nights', 'number_of_reviews', 'reviews_per_month', 'calculated_host_listings_count']
# tick values per variable, spaced so the labels do not collide at print size
TICKS = {'price': [10, 100, 1000, 10000], 'minimum_nights': [1, 3, 10, 30, 100, 365],
         'number_of_reviews': [0, 1, 3, 10, 30, 100, 600], 'reviews_per_month': [0, 1, 3, 10, 50],
         'calculated_host_listings_count': [1, 3, 10, 30, 100, 300]}

fig, axes = plt.subplots(4, 4, figsize=(FULL, 5.2), gridspec_kw={'height_ratios': [3, 1, 3, 1]})
for k, col in enumerate(eda_cols):
    r, c = 2 * (k // 4), k % 4
    v = df_miss[col].dropna()
    ax_h, ax_b = axes[r, c], axes[r + 1, c]
    if col in LOG_VARS:
        lv = np.log10(v + 1)
        ax_h.hist(lv, bins=40, color=BLUE, edgecolor='white', linewidth=0.3)
        t = np.array(TICKS[col])
        ax_h.set_xticks(np.log10(t + 1)); ax_h.set_xticklabels([f'{x:g}' for x in t])
        ax_h.set_title(f'{LABELS[col]}, log axis')
    else:
        ax_h.hist(v, bins=40, color=BLUE, edgecolor='white', linewidth=0.3)
        ax_h.set_title(LABELS[col])
    ax_h.set_ylabel('Listings' if c == 0 else '')
    ax_b.boxplot(v, orientation='horizontal', widths=0.6, patch_artist=True,
                 boxprops=dict(facecolor='#cce3fd', edgecolor=BLUE), medianprops=dict(color=INK),
                 whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE),
                 flierprops=dict(marker='o', markersize=1.5, markerfacecolor=MUTED, markeredgecolor='none', alpha=.4))
    ax_b.set_yticks([]); ax_b.grid(axis='y', visible=False)
    if col not in LOG_VARS:
        ax_b.set_xlim(ax_h.get_xlim())
    else:
        ax_b.set_xlabel('raw scale', color=MUTED, fontsize=7)
fig.tight_layout(h_pad=0.6, w_pad=0.8)
fig.savefig(FIG / 'fig_univariate_numeric.png')
plt.show()




# C.1 The response: price on the original and on the log scale  -> Figure 2
p = df_miss['price']
lp = np.log(p)
fig, axes = plt.subplots(1, 4, figsize=(FULL, 2.0))
axes[0].hist(p, bins=80, color=BLUE, edgecolor='white', linewidth=0.3)
axes[0].set_title(f'Price (USD), skewness {p.skew():.1f}'); axes[0].set_ylabel('Listings')
axes[1].hist(lp, bins=50, color=BLUE, edgecolor='white', linewidth=0.3)
axes[1].set_title(f'log(price), skewness {lp.skew():.2f}')
for ax, v, name in [(axes[2], p, 'price'), (axes[3], lp, 'log(price)')]:
    (osm, osr), (slope, icpt, _) = stats.probplot(v, dist='norm')
    ax.scatter(osm, osr, s=2, color=BLUE, alpha=.3, edgecolors='none')
    ax.plot(osm, slope * osm + icpt, color=INK, linewidth=1)
    ax.set_title(f'Normal Q-Q: {name}')
    ax.set_xlabel('Theoretical quantiles')
axes[2].set_ylabel('Sample quantiles')
fig.tight_layout(w_pad=0.6)
fig.savefig(FIG / 'fig_price_distribution.png')
plt.show()

print('Price quantiles (USD):')
print(p.quantile([.01, .05, .25, .5, .75, .95, .99, .999]).to_string())
print(f'Listings above 1,000 USD: {(p > 1000).sum()} ({(p > 1000).mean():.2%})')




# C.1 Qualitative variables: frequency tables and bar charts  -> Figure 3
def freq(col):
    t = df_miss[col].value_counts()
    return pd.DataFrame({'n': t, '%': (t / t.sum() * 100).round(2)})

display(freq('neighbourhood_group'))
display(freq('room_type'))

hood = df_miss['neighbourhood'].value_counts()
print(f"neighbourhood: {hood.size} levels | top 10 cover {hood.head(10).sum() / hood.sum():.1%} of listings | "
      f"{(hood < 30).sum()} levels have fewer than 30 listings | {(hood < 5).sum()} have fewer than 5")

fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), gridspec_kw={'width_ratios': [1, 0.8, 1.2]})
for ax, col, top in [(axes[0], 'neighbourhood_group', None), (axes[1], 'room_type', None),
                     (axes[2], 'neighbourhood', 10)]:
    t = df_miss[col].value_counts()
    t = (t.head(top) if top else t).sort_values()
    bars = ax.barh(t.index.astype(str), t.values, color=BLUE, height=0.6)
    ax.bar_label(bars, labels=[f'{v:,} ({v / len(df_miss):.1%})' for v in t.values],
                 padding=2, fontsize=7, color=INK)
    ax.set_title(LABELS[col] if top is None else f'{LABELS[col]} (top {top} of {hood.size})')
    ax.set_xlim(0, t.max() * 1.6); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Listings')
fig.tight_layout()
fig.savefig(FIG / 'fig_univariate_categorical.png')
plt.show()


# ### C.2 Bivariate and multivariate analysis



# C.2a Correlation matrix of the numeric variables  -> Figure 4
# Spearman (rank) correlation: the variables are very skewed and have outliers, so Pearson would be
# dominated by a few extreme values. Ranks do not change under log, so price and log(price) give the same value.
# Missing values: pairwise deletion (each pair uses the rows where both values are observed).
# Only the lower triangle WITHOUT the diagonal is drawn (the diagonal is always 1 and carries no information).
from matplotlib.colors import LinearSegmentedColormap
DIVERGING = LinearSegmentedColormap.from_list('blue_gray_red', ['#1757ac', '#84b9f3', '#efefef', '#f5a3a3', '#c62f30'])
SEQUENTIAL = LinearSegmentedColormap.from_list('blues', ['#cce3fd', '#6aabf1', '#257de0', '#1757ac', '#0e3d7e'])

corr = df_miss[eda_cols].corr(method='spearman')
sub = corr.rename(index=SHORT, columns=SHORT).iloc[1:, :-1]
mask = np.triu(np.ones_like(sub, dtype=bool), k=1)
fig, ax = plt.subplots(figsize=(HALF, 3.1))
sns.heatmap(sub, mask=mask, cmap=DIVERGING, vmin=-1, vmax=1, annot=True, fmt='.2f', annot_kws={'size': 6.5},
            linewidths=1.5, linecolor='white', square=True,
            cbar_kws={'label': 'Spearman ρ', 'shrink': .75, 'ticks': [-1, -.5, 0, .5, 1]}, ax=ax)
ax.grid(False); ax.tick_params(length=0)
fig.savefig(FIG / 'fig_correlation.png')
plt.show()

print('Correlation with price, strongest first:')
print(corr['price'].drop('price').sort_values(key=abs, ascending=False).round(3).to_string())




# C.2b Scatter plots: log(price) against each numeric predictor  -> Figure 5
# Hexagonal binning instead of single points: with ~49,000 listings, single points would overplot.
# Skewed predictors are drawn on a log(1 + x) axis labelled in original units; price on a log axis in USD.
# The black line is the median price in 20 bins of x.
plot_vars = [('minimum_nights', True), ('number_of_reviews', True), ('reviews_per_month', True),
             ('calculated_host_listings_count', True), ('availability_365', False), ('longitude', False)]
xt = np.array([0, 1, 3, 10, 30, 100, 300])
usd = [10, 30, 100, 300, 1000, 3000, 10000]
fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.3), layout='constrained')
for ax, (col, use_log) in zip(axes.flat, plot_vars):
    d = df_miss[[col, 'price']].dropna()
    xv = np.log1p(d[col]) if use_log else d[col]
    yv = np.log(d['price'])
    hb = ax.hexbin(xv, yv, gridsize=35, cmap=SEQUENTIAL, mincnt=1, bins='log', linewidths=0)
    med = yv.groupby(pd.qcut(xv, 20, duplicates='drop'), observed=True).median()
    ax.plot([iv.mid for iv in med.index], med.values, color=INK, linewidth=1.5)
    rho = d[col].corr(d['price'], method='spearman')
    ax.set_title(f'{LABELS[col]}   ρ = {rho:.2f}')
    if use_log:
        t = xt[(xt <= d[col].max()) & (xt >= d[col].min())]
        ax.set_xticks(np.log1p(t)); ax.set_xticklabels([f'{x:g}' for x in t])
        ax.set_xlabel('log axis', color=MUTED, fontsize=7)
    ax.set_yticks(np.log(usd)); ax.set_yticklabels(['$10', '$30', '$100', '$300', '$1k', '$3k', '$10k'])
for ax in axes[:, 0]:
    ax.set_ylabel('Price (log axis)')
fig.colorbar(hb, ax=axes, label='Listings per hexagon (log)', shrink=.6)
fig.savefig(FIG / 'fig_scatter_price.png')
plt.show()




# C.2c Where are the expensive listings? Location coloured by log(price)  -> Figure 6
d = df_miss.sort_values('price')                        # expensive listings drawn last (on top)
fig, ax = plt.subplots(figsize=(HALF, 3.4))
sc = ax.scatter(d['longitude'], d['latitude'], c=np.log(d['price']), cmap=SEQUENTIAL,
                vmin=np.log(30), vmax=np.log(800), s=0.6, linewidths=0)
cb = fig.colorbar(sc, ax=ax, shrink=.75, label='Nightly price (USD, log scale)')
usd = [30, 50, 100, 200, 400, 800]
cb.set_ticks(np.log(usd)); cb.set_ticklabels([f'${t}' for t in usd])
LABEL_POS = {'Manhattan': (-74.075, 40.80), 'Brooklyn': (-73.94, 40.64), 'Queens': (-73.80, 40.77),
             'Bronx': (-73.86, 40.885), 'Staten Island': (-74.15, 40.60)}   # placed beside the dense areas
for name, (x, y) in LABEL_POS.items():
    ax.text(x, y, name, fontsize=7, fontweight='bold', color=INK, ha='center',
            bbox=dict(facecolor='white', alpha=.85, edgecolor='none', pad=1))
ax.set_aspect(1 / np.cos(np.radians(40.7)))             # correct east-west distances at NYC's latitude
ax.set_xlabel('Longitude'); ax.set_ylabel('Latitude')
fig.savefig(FIG / 'fig_price_map.png')
plt.show()




# C.2d Price by room type and by borough: box plots with jittered points  -> Figure 7
# Boxes are computed on log(price) (price is very skewed), the axis is labelled in USD.
# Jitter: a random sample of 3,000 listings, so the points show where listings lie without hiding the boxes.
jit = df_miss.sample(3000, random_state=SEED)
jrng = np.random.default_rng(SEED)
usd_ticks = [10, 30, 100, 300, 1000, 3000, 10000]
fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.6), gridspec_kw={'width_ratios': [3, 5]})
for ax, col in zip(axes, ['room_type', 'neighbourhood_group']):
    order = df_miss.groupby(col, observed=True)['price'].median().sort_values(ascending=False).index
    data = [np.log(df_miss.loc[df_miss[col] == lvl, 'price']) for lvl in order]
    ax.boxplot(data, widths=.55, patch_artist=True, showfliers=False,
               boxprops=dict(facecolor='#cce3fd', edgecolor=BLUE), medianprops=dict(color=INK, linewidth=1.5),
               whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
    for i, lvl in enumerate(order, start=1):
        y = np.log(jit.loc[jit[col] == lvl, 'price'])
        ax.scatter(i + jrng.uniform(-.22, .22, len(y)), y, s=1.5, color=BLUE, alpha=.25, linewidths=0)
        ax.text(i + .3, data[i - 1].median(), f'${np.exp(data[i - 1].median()):.0f}', fontsize=7, color=INK, va='center')
    ax.set_yticks(np.log(usd_ticks)); ax.set_yticklabels(['$10', '$30', '$100', '$300', '$1k', '$3k', '$10k'])
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
    ax.set_title(LABELS[col]); ax.set_ylabel('Price (USD, log axis)' if col == 'room_type' else '')
    ax.grid(axis='x', visible=False)
fig.tight_layout()
fig.savefig(FIG / 'fig_price_by_category.png')
plt.show()

# Table: price summary per group
for col in ['room_type', 'neighbourhood_group']:
    display(df_miss.groupby(col, observed=True)['price']
                   .agg(n='size', median='median', mean='mean', Q1=lambda s: s.quantile(.25), Q3=lambda s: s.quantile(.75))
                   .sort_values('median', ascending=False).round(1))




# C.2e Association between the two qualitative variables: borough x room type  -> Table, Figure 8
from statsmodels.stats.contingency_tables import Table2x2

def fmt_p(p):
    return 'p < 0.001' if p < 0.001 else f'p = {p:.3f}'

ct = pd.crosstab(df_miss['neighbourhood_group'], df_miss['room_type'])
chi2, p_chi, dof, expected = stats.chi2_contingency(ct)
n_tot = ct.values.sum()
cramers_v = np.sqrt(chi2 / (n_tot * (min(ct.shape) - 1)))

print('Row percentages (room type mix within each borough):')
display((pd.crosstab(df_miss['neighbourhood_group'], df_miss['room_type'], normalize='index') * 100).round(1))
print(f'Assumption check: smallest expected count = {expected.min():.1f} (must be >= 5)  ->  '
      f"{'OK' if expected.min() >= 5 else 'violated'}")
print(f'Chi-square test of independence: chi2 = {chi2:,.1f}, df = {dof}, {fmt_p(p_chi)}')
print(f"Cramer's V = {cramers_v:.3f}   (0.1 small, 0.3 medium, 0.5 large)")

# Odds ratio: are listings in Manhattan more often entire homes than listings elsewhere?
t22 = pd.crosstab(df_miss['neighbourhood_group'] == 'Manhattan', df_miss['room_type'] == 'Entire home/apt')
t22 = t22.iloc[::-1, ::-1].values                           # reorder to rows: Manhattan / other, cols: entire / not
or_tab = Table2x2(t22)
lo, hi = or_tab.oddsratio_confint()
print(f'Odds ratio (entire home, Manhattan vs other boroughs) = {or_tab.oddsratio:.2f}, '
      f'95% CI [{lo:.2f}, {hi:.2f}], {fmt_p(or_tab.test_nominal_association().pvalue)}')

# Mosaic plot: column width = share of listings in the borough, tile height = room-type share within it.
# Room types are ordered by size of the space (entire > private > shared), so an ordinal blue ramp is used;
# its lightest step still contrasts with the white page. The Bronx (2.2%) and Staten Island (0.8%) are drawn
# as one column (3.0%), otherwise the Staten Island column would be too thin to see; the test uses all five.
tile = {'Entire home/apt': '#0f4a96', 'Private room': '#338ced', 'Shared room': '#84b9f3'}
text_on = {'Entire home/apt': 'white', 'Private room': 'white', 'Shared room': INK}
ct_plot = ct.copy()
ct_plot.loc['Bronx + Staten Island'] = ct_plot.loc['Bronx'] + ct_plot.loc['Staten Island']
ct_plot = ct_plot.drop(index=['Bronx', 'Staten Island'])
boroughs = ct_plot.sum(axis=1).sort_values(ascending=False).index
share = ct_plot.sum(axis=1)[boroughs] / n_tot
within = ct_plot.loc[boroughs].div(ct_plot.loc[boroughs].sum(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(HALF, 2.8))
x0, gap = 0.0, 0.006
for b in boroughs:
    w = share[b] - gap
    y0 = 0.0
    for room, color in tile.items():
        h = within.loc[b, room]
        ax.bar(x0, h, width=w, bottom=y0, align='edge', color=color, edgecolor='white', linewidth=1)
        if w > 0.08 and h > 0.08:
            ax.text(x0 + w / 2, y0 + h / 2, f'{h:.0%}', ha='center', va='center', fontsize=7, color=text_on[room])
        y0 += h
    if w >= 0.08:
        ax.text(x0 + w / 2, -0.03, f'{b}\n({share[b]:.1%})', ha='center', va='top', fontsize=7, color=INK)
    else:
        ax.annotate(f'{b}\n({share[b]:.1%})', xy=(x0 + w, 0.25), xytext=(1.03, 0.25), ha='left', va='center',
                    fontsize=7, color=INK, annotation_clip=False,
                    arrowprops=dict(arrowstyle='-', color=MUTED, linewidth=.6))
    x0 += share[b]
ax.set_xlim(0, 1); ax.set_ylim(0, 1)
ax.set_xticks([]); ax.set_yticks([0, .25, .5, .75, 1]); ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
ax.set_ylabel('Share within borough'); ax.grid(False)
ax.spines[['left', 'bottom']].set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in tile.values()]
ax.legend(handles, tile.keys(), loc='upper center', bbox_to_anchor=(.5, -.2), ncol=3, frameon=False,
          fontsize=7, handlelength=1, columnspacing=1)
fig.savefig(FIG / 'fig_mosaic.png')
plt.show()


# **C.2 findings**
# * **Location is the strongest numeric signal:** price falls from west to east (longitude ρ = −0.44); the map
#   shows the most expensive listings in Manhattan below Central Park and in western Brooklyn. Latitude is
#   next (ρ = 0.14).
# * **The other numeric predictors are weakly related to price** (|ρ| ≤ 0.11). The relation with host
#   listings is not monotone: price first falls (hosts with 2-5 listings, mostly private rooms) and then
#   rises for hosts with 30+ listings (apart-hotels).
# * `number_of_reviews` and `reviews_per_month` are strongly related to each other (ρ = 0.85) → possible
#   multicollinearity in part F.
# * **Room type:** median price $160 (entire home) vs $70 (private room) vs $45 (shared room).
# * **Borough:** median price $150 in Manhattan, $90 in Brooklyn, $65-75 in the other boroughs.
# * **Borough and room type are associated** (χ² = 1,558, df = 8, p < 0.001) but weakly (Cramér's V = 0.13).
#   Listings in Manhattan have 1.92 times the odds of being an entire home compared with other boroughs
#   (95% CI 1.85-1.99). Part of the Manhattan price premium may therefore come from its room-type mix.
# 
# **Questions for the confirmatory analysis (part D)**
# 1. Does price differ between room types?
# 2. Does price differ between boroughs?
# 3. Is Manhattan more expensive than Brooklyn **within the same room type**?
# 4. Do hosts with many listings charge different prices than single-listing hosts?

# ### C.3 Missing-data mechanism analysis
# For each variable with missing values we ask: **does the chance of being missing depend on other,
# observed variables?**
# * No → consistent with **MCAR**. Yes → **MAR** (missingness explained by observed data).
# * **MNAR** (missingness depends on the missing value itself) cannot be tested from observed data alone;
#   it is discussed at the end of this section.
# 
# Tools: missingness patterns, univariate tests (χ² for categorical, Mann–Whitney U for numeric variables),
# a logistic regression for each missingness indicator, and Little's MCAR test.
# With ~49,000 rows even tiny differences are "significant", so **effect sizes** are reported next to p-values.



miss_cols = list(masks)          # the three variables with simulated missingness
# C.3a Missingness patterns: which combinations of variables are missing together?
M = df_miss[miss_cols].isna()
patterns = (M.value_counts().rename('Rows (n)').to_frame()
              .assign(**{'Rows (%)': lambda t: (t['Rows (n)'] / len(M) * 100).round(2)}))
patterns.index = patterns.index.map(lambda t: ' + '.join(c for c, m in zip(miss_cols, t) if m) or '(complete)')
display(patterns)

# If the variables go missing independently of each other, "both missing" should occur about
# p_a * p_b * n times. Observed vs expected:
rows = []
for i, a in enumerate(miss_cols):
    for b in miss_cols[i + 1:]:
        obs = int((M[a] & M[b]).sum()); exp = M[a].mean() * M[b].mean() * len(M)
        rows.append({'Pair': f'{a} & {b}', 'Both missing (observed)': obs, 'Expected if independent': round(exp, 1)})
display(pd.DataFrame(rows))




# C.3b Univariate tests: missing vs observed rows of each variable, compared on every other variable
# rank-biserial r = 2U / (n_missing * n_observed) - 1:  r > 0 -> the rows with a missing value have higher values
host_group = pd.cut(df_miss['calculated_host_listings_count'], [0, 1, 2, 5, np.inf],
                    labels=['1', '2', '3-5', '6+'])
cat_checks = {'room_type': df_miss['room_type'], 'neighbourhood_group': df_miss['neighbourhood_group'],
              'host listings (grouped)': host_group}
num_checks = ['price', 'number_of_reviews', 'calculated_host_listings_count', 'latitude', 'longitude'] + miss_cols

res = []
for target in miss_cols:
    is_na = df_miss[target].isna()
    for name, g in cat_checks.items():                                   # chi-square + Cramer's V
        t = pd.crosstab(is_na, g)
        chi2_, p_, dof_, _ = stats.chi2_contingency(t)
        res.append({'Missing variable': target, 'Compared with': name, 'Test': 'Chi-square',
                    'Statistic': chi2_, 'p-value': p_, 'Effect size': np.sqrt(chi2_ / (t.values.sum() * (min(t.shape) - 1))),
                    'Effect measure': "Cramér's V"})
    for col in num_checks:                                               # Mann-Whitney U + rank-biserial r
        if col == target:
            continue
        a = df_miss.loc[is_na, col].dropna(); b = df_miss.loc[~is_na, col].dropna()
        u, p_ = stats.mannwhitneyu(a, b, alternative='two-sided')
        res.append({'Missing variable': target, 'Compared with': col, 'Test': 'Mann-Whitney U',
                    'Statistic': u, 'p-value': p_, 'Effect size': 2 * u / (len(a) * len(b)) - 1,
                    'Effect measure': 'rank-biserial r'})
res = pd.DataFrame(res)
n_tests = len(res)
res['Significant (Bonferroni)'] = res['p-value'] < 0.05 / n_tests
res['p-value'] = res['p-value'].map(lambda p: '< 0.001' if p < 0.001 else f'{p:.3f}')
print(f'{n_tests} tests; Bonferroni threshold = 0.05 / {n_tests} = {0.05 / n_tests:.5f}')
display(res.round({'Statistic': 1, 'Effect size': 3}))




# C.3c Logistic regression for each missingness indicator on the fully observed variables
# A likelihood-ratio (LR) test compares the model with an intercept-only model:
# p < 0.05 means that the observed variables predict missingness  ->  evidence against MCAR.
import statsmodels.formula.api as smf

d = df_miss.copy()
d['log_price'] = np.log(d['price'])
d['host_group'] = host_group
d['log_reviews'] = np.log1p(d['number_of_reviews'])
# host listings enter as the 4 groups (1 / 2 / 3-5 / 6+). A continuous log(host listings) term cannot follow a
# step-shaped effect; it then lets correlated variables (room type, reviews) pick up the rest -> spurious effects.
rhs = 'C(room_type) + C(neighbourhood_group) + log_price + C(host_group) + log_reviews + latitude + longitude'

lr_rows, coef_tabs = [], {}
for target in miss_cols:
    d['is_missing'] = d[target].isna().astype(int)
    fit = smf.logit(f'is_missing ~ {rhs}', data=d).fit(disp=0)
    lr_rows.append({'Missing variable': target, 'LR χ²': round(fit.llr, 1), 'df': int(fit.df_model),
                    'LR p-value': '< 0.001' if fit.llr_pvalue < 0.001 else f'{fit.llr_pvalue:.3f}',
                    'Significant (Bonferroni, 0.05/3)': fit.llr_pvalue < 0.05 / 3,
                    'McFadden pseudo-R²': round(fit.prsquared, 4)})
    coef_tabs[target] = pd.DataFrame({'Odds ratio': np.exp(fit.params), 'p-value': fit.pvalues}).round(4)
display(pd.DataFrame(lr_rows))

print('Odds ratios for availability_365 missingness (significant predictors only):')
ct_av = coef_tabs['availability_365']
display(ct_av[(ct_av['p-value'] < 0.05) & (ct_av.index != 'Intercept')])




# C.3d Little's MCAR test (Little, 1988)
# H0: the data are MCAR. Means and covariance are estimated by the EM algorithm (multivariate normal);
# for every missingness pattern, the mean of the observed variables is compared with the EM mean:
#   d2 = sum_j n_j (ybar_j - mu_j)' S_j^-1 (ybar_j - mu_j),  df = sum_j p_j - p,  d2 ~ chi2(df) under H0.
# Skewed variables are log-transformed first, because the test assumes approximate normality.

def em_mvn(X, max_iter=500, tol=1e-8):
    """EM estimates of the mean vector and covariance matrix of a multivariate normal with missing values."""
    n, p = X.shape
    obs = ~np.isnan(X)
    mu = np.nanmean(X, axis=0)
    S = np.diag(np.nanvar(X, axis=0))
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    for _ in range(max_iter):
        sum_x, sum_xx = np.zeros(p), np.zeros((p, p))
        for k, pat in enumerate(pats):
            rows = X[inv.ravel() == k]
            o, m = pat, ~pat
            Xk = np.tile(mu, (len(rows), 1)); Xk[:, o] = rows[:, o]
            C = np.zeros((p, p))
            if m.any():
                B = S[np.ix_(m, o)] @ np.linalg.inv(S[np.ix_(o, o)])
                Xk[:, m] = mu[m] + (rows[:, o] - mu[o]) @ B.T
                C[np.ix_(m, m)] = S[np.ix_(m, m)] - B @ S[np.ix_(o, m)]
            sum_x += Xk.sum(axis=0); sum_xx += Xk.T @ Xk + len(rows) * C
        mu_new = sum_x / n
        S_new = sum_xx / n - np.outer(mu_new, mu_new)
        done = np.max(np.abs(mu_new - mu)) < tol and np.max(np.abs(S_new - S)) < tol
        mu, S = mu_new, S_new
        if done:
            break
    return mu, S

def little_mcar_test(df_num):
    X = df_num.to_numpy(float)
    n, p = X.shape
    mu, S = em_mvn(X)
    obs = ~np.isnan(X)
    pats, inv = np.unique(obs, axis=0, return_inverse=True)
    d2, df_ = 0.0, 0
    for k, o in enumerate(pats):
        rows = X[inv.ravel() == k][:, o]
        diff = rows.mean(axis=0) - mu[o]
        d2 += len(rows) * diff @ np.linalg.inv(S[np.ix_(o, o)]) @ diff
        df_ += o.sum()
    df_ -= p
    return d2, df_, stats.chi2.sf(d2, df_)

lt = pd.DataFrame({
    'log_minimum_nights': np.log(df_miss['minimum_nights']),
    'log1p_reviews_per_month': np.log1p(df_miss['reviews_per_month']),
    'availability_365': df_miss['availability_365'],
    'log_price': np.log(df_miss['price']),
    'log1p_host_listings': np.log1p(df_miss['calculated_host_listings_count']),
    'log1p_number_of_reviews': np.log1p(df_miss['number_of_reviews']),
})
rows = []
for label, cols in [('All three variables with missing values', list(lt.columns)),
                    ('Without availability_365', [c for c in lt.columns if c != 'availability_365'])]:
    d2, df_, p_ = little_mcar_test(lt[cols])
    rows.append({'Variables tested': label, 'd²': round(d2, 1), 'df': df_,
                 'p-value': '< 0.001' if p_ < 0.001 else f'{p_:.3f}', 'Decision (α = 0.05)':
                 'reject MCAR' if p_ < 0.05 else 'MCAR not rejected'})
display(pd.DataFrame(rows))




# C.3e Missing rate by number of host listings and by room type  -> Figure 9
# Error bars: 95% Wilson confidence intervals. Grey line: overall missing rate of the variable.
from statsmodels.stats.proportion import proportion_confint
fig, axes = plt.subplots(2, 3, figsize=(FULL, 3.6), sharey='row')
for r, (gname, g) in enumerate([('Host listings', host_group), ('Room type', df_miss['room_type'])]):
    for c, col in enumerate(miss_cols):
        ax = axes[r, c]
        t = df_miss[col].isna().groupby(g, observed=True).agg(['sum', 'size'])
        rate = t['sum'] / t['size'] * 100
        lo, hi = proportion_confint(t['sum'], t['size'], method='wilson')
        ax.bar(range(len(t)), rate, color=BLUE, width=.6)
        ax.errorbar(range(len(t)), rate, yerr=[rate - lo * 100, hi * 100 - rate], fmt='none', ecolor=INK,
                    elinewidth=.8, capsize=2)
        overall = df_miss[col].isna().mean() * 100
        ax.axhline(overall, color=MUTED, linewidth=.8)
        labels = ['Entire home', 'Private', 'Shared'] if gname == 'Room type' else list(t.index.astype(str))
        ax.set_xticks(range(len(t))); ax.set_xticklabels(labels)
        ax.set_xlabel(gname); ax.grid(axis='x', visible=False)
        if r == 0:
            ax.set_title(LABELS[col])
        if c == 0:
            ax.set_ylabel('Missing (%)')
fig.tight_layout(h_pad=0.8)
fig.savefig(FIG / 'fig_missing_rates.png')
plt.show()




# C.3f Check with the ground truth (only possible because the missingness was simulated):
# are the TRUE values of the missing entries different from the observed ones?
rows = []
for col in miss_cols:
    is_na = df_miss[col].isna()
    true_missing, observed = df_complete.loc[is_na, col], df_complete.loc[~is_na, col]
    u, p_ = stats.mannwhitneyu(true_missing, observed)
    rows.append({'Variable': col, 'Median of missing (true)': true_missing.median(),
                 'Median of observed': observed.median(), 'Mean of missing (true)': round(true_missing.mean(), 2),
                 'Mean of observed': round(observed.mean(), 2),
                 'Mann-Whitney p': '< 0.001' if p_ < 0.001 else f'{p_:.3f}'})
display(pd.DataFrame(rows))

# Within each host-listing group, hidden and observed availability should not differ if the mechanism is MAR
# on host listings (and not MNAR):
within = []
na_av = df_miss['availability_365'].isna()
for grp in host_group.cat.categories:
    s = host_group == grp
    hid, obs_ = df_complete.loc[s & na_av, 'availability_365'], df_complete.loc[s & ~na_av, 'availability_365']
    within.append({'Host listings': grp, 'n missing': len(hid), 'Mean of missing (true)': round(hid.mean(), 1),
                   'Mean of observed': round(obs_.mean(), 1),
                   'Mann-Whitney p': fmt_p(stats.mannwhitneyu(hid, obs_).pvalue)})
display(pd.DataFrame(within))


# **C.3 conclusion: missingness mechanism**
# 
# | Variable | Evidence | Mechanism |
# |---|---|---|
# | `minimum_nights` | No univariate test significant after Bonferroni (all \|effect\| ≤ 0.02); logistic LR p = 0.12, pseudo-R² = 0.0009 | **MCAR** |
# | `reviews_per_month` | No univariate test significant after Bonferroni (all \|effect\| ≤ 0.02); logistic LR p = 0.65, pseudo-R² = 0.0004 | **MCAR** |
# | `availability_365` | Missing rate rises with host listings (5% → 18%; Cramér's V = 0.16, rank-biserial r = +0.28); logistic LR p < 0.001 and only the host-listing groups are significant (OR 2.1 / 3.0 / 4.1 vs single-listing hosts) | **MAR** (depends on host listings) |
# 
# * **Little's MCAR test** rejects MCAR for the full set (d² = 999.5, df = 30, p < 0.001) but not once
#   `availability_365` is left out (d² = 10.2, df = 11, p = 0.51): the departure from MCAR comes from that variable.
# * The small "significant" univariate links of `availability_365` with room type, price, minimum nights and
#   reviews per month (all |effect| ≤ 0.04) are indirect: these variables are related to the number of host
#   listings, and they are no longer significant once host listings are in the logistic model.
# * **Missing patterns are independent:** pairs of variables are missing together about as often as expected
#   if independent (e.g. 214 observed vs 235 expected).
# * **MNAR?** It cannot be tested from observed data. The ground truth shows that the hidden availability
#   values are higher than the observed ones (mean 143 vs 110 days). **Within each host-listing group the gap
#   disappears** (79 vs 79, 132 vs 127, 173 vs 175, 251 vs 256 days; all p ≥ 0.18), so the mechanism is MAR,
#   not MNAR.
# * **Consequence for imputation:** dropping incomplete rows would lose 20.6% of the listings and bias
#   `availability_365` downwards (−2.4%). The imputation model must **use host listings as a predictor**
#   (k-NN / model-based methods).

# ## B (part 2). Imputation of the missing values
# 
# C.3 showed that `minimum_nights` and `reviews_per_month` are MCAR and that `availability_365` is MAR on the
# number of listings of the host. The imputation therefore has to use the host listings as a predictor.
# 
# 1. **B.10 Deterministic filling.** A listing with no reviews has 0 reviews per month (B.6), so a masked
#    `reviews_per_month` with `number_of_reviews = 0` is set to 0: exact information, not an estimate.
# 2. **B.11 Imputation methods** for the remaining missing values (lecture note 4):
#    - *Median* (baseline): every missing value gets the median of the observed values.
#    - *k-NN* (k = 5): the mean of the 5 most similar listings (standardised predictors, NaN-aware distance).
#    - *Iterative random forest* (model-based, missForest-type): each incomplete variable is predicted from all
#      the others by a random forest, cycling until the imputations stabilise.
#    - *RF + predictive mean matching (PMM)*: the random-forest prediction is used only to find the k = 10
#      observed listings with the most similar prediction (k = 10 is recommended for large samples, lecture
#      note 4); the missing cell gets the real value of one of them, drawn at random.
# 3. **B.12 Checks:** accuracy against the ground truth (MAE, RMSE), whether the distribution is kept (KS test,
#    share of 0 and 365 days), whether the MAR bias is removed, whether correlations are kept, and the
#    guideline check **before vs after imputation**.
# 
# **Predictors used:** the three incomplete variables, `number_of_reviews`, `calculated_host_listings_count`,
# latitude, longitude, room type and borough; skewed counts on the log scale. **`price` is not used**: it is
# the response of the later models, and using it to fill the predictors would leak information about the
# response into them. The imputers are fitted on all rows here only to compare the methods; in part F the
# chosen imputer is re-fitted on the training set alone.



# B.10 Deterministic filling: no reviews -> 0 reviews per month (exact, not an estimate)
df_imp_base = df_miss.copy()
det = df_imp_base['reviews_per_month'].isna() & (df_imp_base['number_of_reviews'] == 0)
df_imp_base.loc[det, 'reviews_per_month'] = 0.0
print(f'reviews_per_month filled with 0: {det.sum()} of {df_miss["reviews_per_month"].isna().sum()} missing values')
print('All of them are 0 in the ground truth:', bool((df_complete.loc[det, 'reviews_per_month'] == 0).all()))
print('Still missing:'); display(df_imp_base[miss_cols].isna().sum().to_frame('n'))




# B.11 Imputation methods: median (baseline), k-NN, iterative random forest
import time
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (activates IterativeImputer)
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def to_model_space(d):
    """Predictor matrix for imputation: skewed counts on the log scale, categories as 0/1 dummies. No price."""
    X = pd.DataFrame({
        'log_min_nights':    np.log(d['minimum_nights']),           # minimum_nights >= 1
        'log_rpm':           np.log1p(d['reviews_per_month']),
        'availability_365':  d['availability_365'],
        'log_reviews':       np.log1p(d['number_of_reviews']),
        'log_host_listings': np.log1p(d['calculated_host_listings_count']),
        'latitude':          d['latitude'],
        'longitude':         d['longitude'],
    }, index=d.index)
    return X.join(pd.get_dummies(d[['room_type', 'neighbourhood_group']], drop_first=True, dtype=float))

def from_model_space(X):
    """Back to the original units, rounded/clipped to valid values."""
    return pd.DataFrame({
        'minimum_nights':    np.exp(X['log_min_nights']).round().clip(1, 365),
        'reviews_per_month': np.expm1(X['log_rpm']).clip(lower=0).round(2),
        'availability_365':  X['availability_365'].round().clip(0, 365),
    }, index=X.index)

X_miss = to_model_space(df_imp_base)
scaler = StandardScaler().fit(X_miss)                          # NaNs are ignored when fitting
Z = pd.DataFrame(scaler.transform(X_miss), index=X_miss.index, columns=X_miss.columns)

imputers = {
    'Median': SimpleImputer(strategy='median'),
    'k-NN':   KNNImputer(n_neighbors=5),
    'Iterative RF': IterativeImputer(
        estimator=RandomForestRegressor(n_estimators=50, min_samples_leaf=5, max_features=0.5,
                                        n_jobs=-1, random_state=SEED),
        max_iter=10, initial_strategy='median', random_state=SEED),
}
imputed = {}                                                   # method -> completed data frame (original units)
for name, imp in imputers.items():
    t0 = time.time()
    Z_imp = pd.DataFrame(imp.fit_transform(Z), index=Z.index, columns=Z.columns)
    X_imp = pd.DataFrame(scaler.inverse_transform(Z_imp), index=Z.index, columns=Z.columns)
    out = df_imp_base.copy()
    out[miss_cols] = from_model_space(X_imp)[miss_cols]
    out[miss_cols] = df_imp_base[miss_cols].fillna(out[miss_cols])          # observed values stay unchanged
    imputed[name] = out
    print(f'{name:13s} done in {time.time() - t0:5.1f} s   remaining NaN: {int(out[miss_cols].isna().sum().sum())}')




# B.11b Random forest + predictive mean matching (PMM): keeps the shape of the distribution
# 1) A random forest predicts the variable from all other predictors (other incomplete variables taken from
#    the iterative-RF completion). Observed rows get out-of-bag predictions, so they are not fitted to themselves.
# 2) For every missing cell, the 10 observed listings with the closest predictions are the donors.
# 3) One donor is drawn at random and its REAL observed value is copied -> only realistic values (0, 365, 30, ...).
from sklearn.neighbors import NearestNeighbors

pmm_rng = np.random.default_rng(SEED)
K_PMM = 10                                                  # donors per missing cell (lecture note 4)
X_rf = to_model_space(imputed['Iterative RF'])            # predictors without NaN
targets = {'minimum_nights': 'log_min_nights', 'reviews_per_month': 'log_rpm', 'availability_365': 'availability_365'}
out = df_imp_base.copy()
for col, tcol in targets.items():
    miss = df_imp_base[col].isna()
    donors_ok = ~miss
    if col == 'reviews_per_month':                          # remaining missing rpm all have reviews > 0,
        donors_ok &= df_imp_base['number_of_reviews'] > 0   # so the donors must have reviews > 0 too
    feats = X_rf.drop(columns=tcol)
    rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5, oob_score=True,
                               n_jobs=-1, random_state=SEED)
    rf.fit(feats[~miss], X_rf.loc[~miss, tcol])
    oob = pd.Series(rf.oob_prediction_, index=feats.index[~miss])[donors_ok[~miss]]
    pred_miss = rf.predict(feats[miss])
    nn = NearestNeighbors(n_neighbors=K_PMM).fit(oob.to_numpy().reshape(-1, 1))
    _, idx = nn.kneighbors(pred_miss.reshape(-1, 1))
    pick = idx[np.arange(len(idx)), pmm_rng.integers(0, K_PMM, size=len(idx))]
    out.loc[miss, col] = df_imp_base.loc[oob.index[pick], col].to_numpy()
    print(f'{col:18s} OOB R² = {rf.oob_score_:.3f}   cells filled: {miss.sum()}')
imputed['RF + PMM'] = out




# B.12a Accuracy on the masked cells (true value known from the ground truth)
# reviews_per_month: the deterministic zeros are left out, they are identical (and exact) for every method.
eval_masks = {c: df_miss[c].isna() for c in miss_cols}
eval_masks['reviews_per_month'] = eval_masks['reviews_per_month'] & ~det
rows = []
for col in miss_cols:
    m, truth = eval_masks[col], df_complete.loc[eval_masks[col], col]
    for name, out in imputed.items():
        err = out.loc[m, col] - truth
        rows.append({'Variable': col, 'Method': name, 'n': int(m.sum()),
                     'MAE': err.abs().mean(), 'RMSE': np.sqrt((err ** 2).mean()),
                     'Median abs. error': err.abs().median(),
                     'Mean imputed': out.loc[m, col].mean(), 'Mean true': truth.mean()})
acc = pd.DataFrame(rows).set_index(['Variable', 'Method'])
display(acc.round(3))    # Table: imputation accuracy




# B.12b Is the distribution preserved?  Imputed values vs the true hidden values
# KS test: H0 = both samples come from the same distribution.  Also the spikes of availability (0 and 365 days)
# and the full-data mean compared with the true mean (the MAR bias found in B.9 was -2.4% for availability).
rows = []
for col in miss_cols:
    m, truth = eval_masks[col], df_complete.loc[eval_masks[col], col]
    for name, out in [('Observed only (complete case)', None)] + list(imputed.items()):
        r = {'Variable': col, 'Method': name}
        if out is None:
            full_mean = df_miss[col].mean()
        else:
            ks = stats.ks_2samp(out.loc[m, col], truth)
            r.update({'KS D': round(ks.statistic, 3), 'KS p': fmt_p(ks.pvalue)})
            full_mean = out[col].mean()
            if col == 'availability_365':
                r.update({'Imputed = 0 (%)': round((out.loc[m, col] == 0).mean() * 100, 1),
                          'Imputed = 365 (%)': round((out.loc[m, col] == 365).mean() * 100, 1)})
        r.update({'Data mean': round(full_mean, 3),
                  'Bias vs true mean (%)': round((full_mean / df_complete[col].mean() - 1) * 100, 2)})
        rows.append(r)
dist = pd.DataFrame(rows).set_index(['Variable', 'Method'])
print('True hidden availability: = 0 ->', f"{(df_complete.loc[eval_masks['availability_365'], 'availability_365'] == 0).mean():.1%}",
      '  = 365 ->', f"{(df_complete.loc[eval_masks['availability_365'], 'availability_365'] == 365).mean():.1%}")
display(dist)




# B.12c ECDF of the imputed values vs the true hidden values  -> Figure 10
# The KS statistic is the largest vertical gap between a coloured curve and the black (true) curve.
METHOD_COLORS = {'Median': '#257de0', 'k-NN': '#f47230', 'Iterative RF': '#00b894', 'RF + PMM': '#f2a600'}
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.4))
for ax, col in zip(axes, miss_cols):
    m = eval_masks[col]
    t = np.sort(df_complete.loc[m, col].to_numpy())
    ax.step(t, np.arange(1, len(t) + 1) / len(t), where='post', color=INK, linewidth=2, label='True (hidden)')
    for name, out in imputed.items():
        v = np.sort(out.loc[m, col].to_numpy())
        ax.step(v, np.arange(1, len(v) + 1) / len(v), where='post', color=METHOD_COLORS[name], linewidth=1.3,
                label=name)
    if col == 'minimum_nights':
        ax.set_xscale('log'); ax.set_xticks([1, 3, 10, 30, 100, 365]); ax.set_xticklabels(['1', '3', '10', '30', '100', '365'])
    elif col == 'reviews_per_month':
        ax.set_xscale('symlog', linthresh=1); ax.set_xticks([0, 1, 3, 10, 30]); ax.set_xticklabels(['0', '1', '3', '10', '30'])
    ax.set_title(LABELS[col]); ax.set_ylim(0, 1.01)
    ax.set_xlabel('value of the hidden cells' + (' (log axis)' if col != 'availability_365' else ''))
axes[0].set_ylabel('Cumulative share')
axes[2].legend(frameon=False, loc='lower right', fontsize=6.5)
fig.tight_layout(w_pad=0.6)
fig.savefig(FIG / 'fig_imputation_ecdf.png')
plt.show()




# B.12d Are the relations with other variables kept?  Spearman correlation in the completed data vs the truth
pairs = [('availability_365', 'calculated_host_listings_count'), ('reviews_per_month', 'number_of_reviews'),
         ('minimum_nights', 'availability_365'), ('availability_365', 'price')]
imp_corr = pd.DataFrame({f'{a} ~ {b}': {'True (complete)': df_complete[a].corr(df_complete[b], method='spearman'),
                                    **{n: o[a].corr(o[b], method='spearman') for n, o in imputed.items()}}
                     for a, b in pairs}).T
display(imp_corr.round(3))




# B.12e Distribution BEFORE vs AFTER imputation (guideline requirement)  -> Table, Figure 11
# Before = the observed values of df_miss; after = the completed variable (observed + RF + PMM imputed values).
before_after = []
for col in miss_cols:
    for label, v in [('Before (observed)', df_miss[col].dropna()), ('After (imputed, RF + PMM)', imputed['RF + PMM'][col])]:
        before_after.append({'Variable': col, 'Data': label, 'n': len(v), 'Mean': v.mean(), 'SD': v.std(),
                             'Q1': v.quantile(.25), 'Median': v.median(), 'Q3': v.quantile(.75),
                             'Skewness': v.skew(), 'Zeros (%)': (v == 0).mean() * 100})
    ks = stats.ks_2samp(df_miss[col].dropna(), imputed['RF + PMM'][col])
    before_after[-1]['KS D (before vs after)'] = ks.statistic
ba = pd.DataFrame(before_after).set_index(['Variable', 'Data'])
display(ba.round(3))

# Figure: observed (before) vs completed (after) distribution, step histograms on a shared density scale
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3))
specs = {'minimum_nights':    (lambda s: np.log10(s),     [1, 3, 10, 30, 100, 365], 30),
         'reviews_per_month': (lambda s: np.log10(s + 1), [0, 1, 3, 10, 50], 40),
         'availability_365':  (lambda s: s,               None, 37)}
for ax, col in zip(axes, miss_cols):
    f, tks, nbins = specs[col]
    after = f(imputed['RF + PMM'][col]); before = f(df_miss[col].dropna())
    bins = np.histogram_bin_edges(after, bins=nbins)
    ax.hist(before, bins=bins, density=True, histtype='step', linewidth=1.6, color='#257de0', label='Before (observed)')
    ax.hist(after, bins=bins, density=True, histtype='step', linewidth=1.0, color='#f47230', label='After imputation')
    if tks is not None:
        pos = np.log10(np.array(tks) + (1 if col == 'reviews_per_month' else 0))
        ax.set_xticks(pos); ax.set_xticklabels([str(t) for t in tks]); ax.set_xlabel('log axis', color=MUTED, fontsize=7)
    else:
        ax.set_xlabel('days')
    ksd = ba.loc[(col, 'After (imputed, RF + PMM)'), 'KS D (before vs after)']
    ax.set_title(f'{LABELS[col]}   KS D = {ksd:.3f}')
axes[0].set_ylabel('Density')
axes[2].legend(frameon=False, fontsize=6.5, loc='upper center')
fig.tight_layout(w_pad=0.6)
fig.savefig(FIG / 'fig_imputation_before_after.png')
plt.show()




# B.12f Is RF + PMM the best PMM variant?  Lecture-note-4 MICE-PMM (linear model with a Bayesian draw of the
#       coefficients) vs RF + PMM, both run as chained equations from a median start, k = 10 donors,
#       each repeated with 3 seeds to see whether the result depends on the random draw.
def _design(d):
    X = pd.DataFrame({'minimum_nights': np.log(d['minimum_nights']), 'reviews_per_month': np.log1p(d['reviews_per_month']),
                      'availability_365': d['availability_365'], 'log_reviews': np.log1p(d['number_of_reviews']),
                      'log_host': np.log1p(d['calculated_host_listings_count']), 'lat': d['latitude'], 'lon': d['longitude']},
                     index=d.index)
    return X.join(pd.get_dummies(d[['room_type', 'neighbourhood_group']], drop_first=True, dtype=float))

M_ = {c: df_imp_base[c].isna() for c in miss_cols}
def _pmm(col, pred_obs, pred_mis, rng, k=K_PMM):
    ok = (~M_[col]) & ((df_imp_base['number_of_reviews'] > 0) if col == 'reviews_per_month' else True)
    ok_obs = ok[~M_[col]].to_numpy()
    nn = NearestNeighbors(n_neighbors=k).fit(pred_obs[ok_obs].reshape(-1, 1))
    _, idx = nn.kneighbors(pred_mis.reshape(-1, 1))
    pick = idx[np.arange(len(idx)), rng.integers(0, k, len(idx))]
    return df_imp_base.loc[df_imp_base.index[~M_[col]][ok_obs][pick], col].to_numpy()

def chained_pmm(kind, seed, cycles):
    rng = np.random.default_rng(seed); cur = df_imp_base.copy()
    for c in miss_cols:
        cur[c] = cur[c].fillna(cur[c].median())
    for _ in range(cycles):
        for col in miss_cols:
            X = _design(cur); y = X.pop(col); m = M_[col]
            if kind == 'linear':                                  # lecture note 4, steps 1-5
                X.insert(0, 'const', 1.0)
                Xo, yo, Xm = X[~m].to_numpy(), y[~m].to_numpy(), X[m].to_numpy()
                XtX_inv = np.linalg.inv(Xo.T @ Xo); b = XtX_inv @ Xo.T @ yo
                res = yo - Xo @ b
                sig2 = res @ res / rng.chisquare(len(yo) - Xo.shape[1])     # draw of the residual variance
                b_star = rng.multivariate_normal(b, sig2 * XtX_inv)         # draw of the coefficients
                cur.loc[m, col] = _pmm(col, Xo @ b, Xm @ b_star, rng)
            else:                                                 # random forest, out-of-bag predictions for donors
                rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5, oob_score=True,
                                           n_jobs=-1, random_state=seed).fit(X[~m], y[~m])
                cur.loc[m, col] = _pmm(col, rf.oob_prediction_, rf.predict(X[m]), rng)
    return cur

rows = []
for kind, cycles in [('linear', 5), ('rf', 2)]:
    for s in range(3):
        out = chained_pmm(kind, SEED + s, cycles)
        r = {'Method': 'Linear MICE-PMM' if kind == 'linear' else 'RF + PMM', 'Seed': SEED + s}
        for col in miss_cols:
            m = eval_masks[col]; t = df_complete.loc[m, col]; v = out.loc[m, col]
            r[f'MAE {SHORT[col]}'] = (v - t).abs().mean()
            r[f'KS p {SHORT[col]}'] = stats.ks_2samp(v, t).pvalue
        r['Availability = 0 (%)'] = (out.loc[eval_masks['availability_365'], 'availability_365'] == 0).mean() * 100
        rows.append(r)
pmm_cmp = pd.DataFrame(rows)
display(pmm_cmp.round(3))
display(pmm_cmp.groupby('Method').agg(['mean', 'min', 'max']).drop(columns='Seed').round(3).T)


# **B.12f result.** Both PMM variants keep the distribution (KS p > 0.05 against the truth for every variable
# and seed), but RF + PMM has a lower error for all three variables and all seeds (e.g. availability MAE
# about 105 vs 120 days). The relations in these data are not linear (location, the step-shaped effect of host
# listings), which a random forest captures and a linear model does not. The result does not depend on the seed.

# **B.12 findings and decision.**
# - **Median imputation fails:** every missing value gets one number (a vertical line in Figure 10), the MAR bias of
#   `availability_365` grows from −2.4% to −7.3%, and the relation with host listings weakens (ρ 0.407 → 0.369).
# - **k-NN and iterative RF** use host listings and remove the MAR bias (availability mean −0.2% and +0.2%), with
#   the lowest cell errors, but an average pulls values to the middle: 27.6% of the hidden availability values are
#   0 days, only 5.7% (k-NN) and 0.1% (RF) of the imputed ones are, and the KS test rejects them (p < 0.001).
# - **RF + PMM keeps the distribution:** zero spike 26.7% vs 27.6%, KS p = 0.32 / 0.78 / 0.60, correlation with
#   host listings 0.406 vs 0.407, MAR bias removed (+0.3%). Its larger cell error is the price of copying a real
#   value of a similar listing instead of an average guess; part F needs realistic distributions and relations.
# - **Notes.** The iterative RF imputer stopped after its 10 rounds without meeting its convergence tolerance
#   (ConvergenceWarning); it is only a comparison method, and RF + PMM uses it only to fill the other predictors.
#   Because `price` is not an imputation predictor, the correlation of availability with price is slightly
#   weakened (ρ 0.086 true vs 0.079 after RF + PMM, same for every method); this is the cost of keeping the
#   response out of the predictors.
# - **It is also the better PMM** (B.12f): lower error than the lecture's linear MICE-PMM, stable across seeds.
# - **Before vs after (guideline check, Figure 11):** KS D = 0.001, 0.001 and 0.010. The only visible change is the
#   availability mean (110.1 → 113.0 days), the intended removal of the MAR bias (true mean 112.7). The median of
#   minimum nights moves from 2 to 3 only because the share of listings with ≤ 2 nights is 50.03% before and
#   49.98% after.
# 
# **Decision: RF + PMM (k = 10).** In part F it is re-fitted on the training set only (no leakage). Because a
# single imputation understates uncertainty (lecture note 4), the main regression is also re-estimated on
# several imputed data sets and pooled with Rubin's rules as a sensitivity check.



# B.13 Final imputed data set (RF + PMM)
df_imputed = imputed['RF + PMM'].copy()
df_imputed['minimum_nights'] = df_imputed['minimum_nights'].astype(int)
df_imputed['availability_365'] = df_imputed['availability_365'].astype(int)
assert df_imputed[miss_cols].notna().all().all() and df_imputed.index.equals(df_complete.index)
df_imputed.to_csv('data/AB_NYC_imputed.csv', index_label='orig_index')
print(f'df_imputed: {df_imputed.shape[0]} rows x {df_imputed.shape[1]} columns, no missing values in {miss_cols}')
print('Saved -> data/AB_NYC_imputed.csv')


# ## D. Confirmatory Data Analysis
# The four questions raised in C.2 are tested on the imputed data (`df_imputed`). None of the variables involved
# (price, room type, borough, host listings) had missing values, so imputation does not affect this part.
# 
# **Procedure for every question**
# 1. **Check the assumptions of the parametric test** (one-way ANOVA / two-sample t-test on log(price)):
#    normality of the residuals (Q-Q plot, skewness, kurtosis, Anderson–Darling test) and equal variances
#    (Brown–Forsythe test). Price is analysed on the log scale because raw price is extremely skewed (C.1).
# 2. **If an assumption fails, use the non-parametric version:** Kruskal–Wallis instead of ANOVA,
#    Mann–Whitney U instead of the t-test, Spearman instead of Pearson correlation.
# 3. **Post-hoc comparisons** with Dunn's test and Holm correction for multiple testing.
# 4. **Effect sizes** next to every p-value: with about 49,000 listings even tiny differences are significant.
# 
# The rank-based tests are not affected by the six listings at USD 9,999–10,000 kept in B.5.



# D.0 Data and helper functions for the confirmatory tests
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

dd = df_imputed.copy()
dd['log_price'] = np.log(dd['price'])
dd['host_group'] = pd.cut(dd['calculated_host_listings_count'], [0, 1, 2, 5, np.inf], labels=['1', '2', '3-5', '6+'])
test_rng = np.random.default_rng(SEED)

def ad_pvalue(x):
    """Anderson-Darling test of normality (mean and SD estimated); p-value interpolated from tables (0.01-0.15)."""
    return stats.anderson(x, dist='norm', method='interpolate').pvalue

def assumption_table(data, factor, y='log_price'):
    """Normality of the one-way ANOVA residuals per group + Brown-Forsythe test of equal variances."""
    rows = []
    for lvl, g in data.groupby(factor, observed=True)[y]:
        res = g - g.mean()
        p = ad_pvalue(res)
        rows.append({factor: lvl, 'n': len(g), 'SD of log(price)': g.std(), 'Skewness': stats.skew(res),
                     'Excess kurtosis': stats.kurtosis(res),
                     'Anderson-Darling p': 'p ≤ 0.01' if p <= 0.01 else f'p = {p:.3f}'})
    groups = [g.to_numpy() for _, g in data.groupby(factor, observed=True)[y]]
    return pd.DataFrame(rows).set_index(factor), stats.levene(*groups, center='median')

def dunn_test(data, factor, y='price'):
    """Dunn's post-hoc test after Kruskal-Wallis (tie-corrected), Holm-adjusted p-values."""
    ranks, N = data[y].rank(), len(data)
    ties = data[y].value_counts().to_numpy()
    tie_term = (ties ** 3 - ties).sum() / (12 * (N - 1))
    grp = data.groupby(factor, observed=True)
    mean_rank, n, med = ranks.groupby(data[factor], observed=True).mean(), grp.size(), grp[y].median()
    levels = list(med.sort_values(ascending=False).index)
    rows = []
    for i, a in enumerate(levels):
        for b in levels[i + 1:]:
            se = np.sqrt((N * (N + 1) / 12 - tie_term) * (1 / n[a] + 1 / n[b]))
            z = (mean_rank[a] - mean_rank[b]) / se
            rows.append({'Comparison': f'{a} vs {b}', 'Median A': med[a], 'Median B': med[b],
                         'Median ratio A/B': med[a] / med[b], 'z': z, 'p': 2 * stats.norm.sf(abs(z))})
    out = pd.DataFrame(rows)
    out['p (Holm)'] = multipletests(out['p'], method='holm')[1]
    out['Significant'] = out['p (Holm)'] < 0.05
    out['p (Holm)'] = out['p (Holm)'].map(fmt_p)
    return out.drop(columns='p').round(3)

def kruskal_summary(data, factor, y='price'):
    groups = [g.to_numpy() for _, g in data.groupby(factor, observed=True)[y]]
    H, p = stats.kruskal(*groups)
    k, N = len(groups), sum(map(len, groups))
    return H, p, (H - k + 1) / (N - k)                     # eta²_H effect size (0.01 small, 0.06 medium, 0.14 large)

def rank_biserial(a, b):
    return 2 * stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)) - 1      # > 0: a tends to be larger

USD_TICKS = [10, 30, 100, 300, 1000, 3000, 10000]
USD_LAB = ['$10', '$30', '$100', '$300', '$1k', '$3k', '$10k']




# D.1 Assumption checks for one-way ANOVA of log(price) on room type (Q1) and borough (Q2)  -> Figure 12
for factor in ['room_type', 'neighbourhood_group']:
    tab, bf = assumption_table(dd, factor)
    print(f'--- {LABELS[factor]}:  Brown-Forsythe test of equal variances: W = {bf.statistic:.1f}, {fmt_p(bf.pvalue)}')
    display(tab.round(3))

fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3))
for ax, factor in zip(axes[:2], ['room_type', 'neighbourhood_group']):
    res = (dd['log_price'] - dd.groupby(factor, observed=True)['log_price'].transform('mean')).to_numpy()
    res = test_rng.choice(res, 5000, replace=False)            # 5,000 points keep the plot readable
    (osm, osr), (slope, icpt, _) = stats.probplot(res, dist='norm')
    ax.scatter(osm, osr, s=3, color=BLUE, alpha=.35, linewidths=0)
    ax.plot(osm, slope * osm + icpt, color=INK, linewidth=1)
    ax.set_title(f'Residuals, log(price) by {LABELS[factor].lower()}')
    ax.set_xlabel('Normal quantiles'); ax.set_ylabel('Residual quantiles' if factor == 'room_type' else '')
sd = pd.concat([dd.groupby(f, observed=True)['log_price'].std().sort_values(ascending=False)
                for f in ['room_type', 'neighbourhood_group']])
ypos = np.r_[np.arange(3), np.arange(5) + 3.8]
axes[2].barh(ypos, sd.values, color=BLUE, height=.6)
axes[2].set_yticks(ypos); axes[2].set_yticklabels(sd.index.astype(str)); axes[2].invert_yaxis()
for y_, v in zip(ypos, sd.values):
    axes[2].text(v + .01, y_, f'{v:.2f}', va='center', fontsize=7, color=INK)
axes[2].set_xlim(0, sd.max() * 1.2)
axes[2].set_title('SD of log(price) per group'); axes[2].set_xlabel('SD'); axes[2].grid(axis='y', visible=False)
fig.tight_layout()
fig.savefig(FIG / 'fig_anova_assumptions.png')
plt.show()




# D.2 Q1 (room type) and Q2 (borough): Kruskal-Wallis + Dunn post-hoc (Holm)
# Welch's ANOVA on log(price) (does not assume equal variances) is shown as a sensitivity check.
kw_results = {}
for q, factor in [('Q1', 'room_type'), ('Q2', 'neighbourhood_group')]:
    H, p, eta2 = kruskal_summary(dd, factor)
    welch = anova_oneway(dd['log_price'], dd[factor].astype(str), use_var='unequal')
    kw_results[factor] = (H, p, eta2)
    print(f'{q} {LABELS[factor]}: Kruskal-Wallis H = {H:,.1f}, df = {dd[factor].nunique() - 1}, {fmt_p(p)}, '
          f'eta²_H = {eta2:.3f}   |  Welch ANOVA on log(price): F = {welch.statistic:,.1f}, {fmt_p(welch.pvalue)}')
    display(dunn_test(dd, factor))




# D.3 Q3: Is Manhattan more expensive than Brooklyn WITHIN the same room type?
# Comparing within room type removes the confounding by room-type mix found in C.2 (OR = 1.92).
# Assumption check for the two-sample t-test on log(price), then a one-sided Mann-Whitney U test
# (H1: Manhattan prices tend to be higher), Holm correction over the 3 room types.
# Size of the difference: Hodges-Lehmann estimate (median of all Manhattan-Brooklyn differences in log(price),
# the estimate that belongs to the Mann-Whitney test), shown as a % premium with a 95% bootstrap CI.

def hodges_lehmann(x, y, n_pairs=200_000):
    """Median of x_i - y_j over random pairs (Monte Carlo approximation of the full pairwise median)."""
    return np.median(x[test_rng.integers(len(x), size=n_pairs)] - y[test_rng.integers(len(y), size=n_pairs)])

rows = []
for room in dd['room_type'].cat.categories:
    m = dd.loc[(dd['room_type'] == room) & (dd['neighbourhood_group'] == 'Manhattan'), 'price'].to_numpy()
    b = dd.loc[(dd['room_type'] == room) & (dd['neighbourhood_group'] == 'Brooklyn'), 'price'].to_numpy()
    lm, lb = np.log(m), np.log(b)
    normal_ok = all(ad_pvalue(v - v.mean()) >= 0.05 for v in (lm, lb))
    bf = stats.levene(lm, lb, center='median')
    mw = stats.mannwhitneyu(m, b, alternative='greater')
    hl = hodges_lehmann(lm, lb)
    boot = [hodges_lehmann(test_rng.choice(lm, len(lm)), test_rng.choice(lb, len(lb)), 20_000) for _ in range(500)]
    lo, hi = np.exp(np.percentile(boot, [2.5, 97.5])) - 1
    rows.append({'Room type': room, 'n Manhattan': len(m), 'n Brooklyn': len(b),
                 'Median Manhattan': np.median(m), 'Median Brooklyn': np.median(b),
                 'Premium HL (%)': (np.exp(hl) - 1) * 100, '95% CI (%)': f'[{lo * 100:.1f}, {hi * 100:.1f}]',
                 'Normality OK': normal_ok, 'Brown-Forsythe p': fmt_p(bf.pvalue),
                 'MW p (one-sided)': mw.pvalue, 'rank-biserial r': rank_biserial(m, b)})
q3 = pd.DataFrame(rows).set_index('Room type')
q3['MW p (Holm)'] = [fmt_p(p) for p in multipletests(q3['MW p (one-sided)'], method='holm')[1]]
raw_m = dd.loc[dd['neighbourhood_group'] == 'Manhattan', 'price'].median()
raw_b = dd.loc[dd['neighbourhood_group'] == 'Brooklyn', 'price'].median()
print(f'Without splitting by room type: median Manhattan ${raw_m:.0f} vs Brooklyn ${raw_b:.0f} (+{(raw_m / raw_b - 1) * 100:.0f}%)')
display(q3.drop(columns='MW p (one-sided)').round(3))




# D.4 Q4: Do hosts with many listings charge different prices?
# (a) Spearman correlation between host listings and price (Pearson would need bivariate normality).
# (b) Kruskal-Wallis across the host groups 1 / 2 / 3-5 / 6+ with Dunn post-hoc.
# (c) The same correlation WITHIN each room type: multi-listing hosts offer more private rooms, which are cheaper,
#     so the overall relation could be confounded by room type.
rho, p_rho = stats.spearmanr(dd['calculated_host_listings_count'], dd['price'])
print(f'(a) Spearman rho = {rho:.3f}, {fmt_p(p_rho)}')
H4, p4, eta4 = kruskal_summary(dd, 'host_group')
print(f'(b) Kruskal-Wallis across host groups: H = {H4:,.1f}, df = 3, {fmt_p(p4)}, eta²_H = {eta4:.3f}')
display(dunn_test(dd, 'host_group'))

print('Share of room types by host group (%):')
display((pd.crosstab(dd['host_group'], dd['room_type'], normalize='index') * 100).round(1))
rows = []
for room, g in dd.groupby('room_type', observed=True):
    r_, p_ = stats.spearmanr(g['calculated_host_listings_count'], g['price'])
    med = g.groupby('host_group', observed=True)['price'].median()
    rows.append({'Room type': room, 'n': len(g), 'Spearman rho': r_, 'p': fmt_p(p_),
                 **{f'Median ({k} listings)': v for k, v in med.items()}})
print('(c) Within room type:')
q4_within = pd.DataFrame(rows).set_index('Room type')
display(q4_within.round(3))




# D.5 The EDA box plots with the confirmatory results  -> Figure 13
# Boxes on log(price), axis labelled in USD; outliers not drawn (whiskers = 1.5 IQR).
def boxes(ax, data_by_level, positions=None, face='#cce3fd', edge=BLUE):
    ax.boxplot([np.log(v) for v in data_by_level], positions=positions, widths=.55, patch_artist=True,
               showfliers=False, boxprops=dict(facecolor=face, edgecolor=edge),
               medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=edge), capprops=dict(color=edge))
    ax.set_yticks(np.log(USD_TICKS)); ax.set_yticklabels(USD_LAB)
    ax.set_ylim(np.log(8), np.log(2500)); ax.grid(axis='x', visible=False)

fig, axes = plt.subplots(2, 2, figsize=(FULL, 4.8))
for ax, (q, factor) in zip(axes[0], [('Q1', 'room_type'), ('Q2', 'neighbourhood_group')]):
    order = dd.groupby(factor, observed=True)['price'].median().sort_values(ascending=False).index
    boxes(ax, [dd.loc[dd[factor] == l, 'price'] for l in order])
    ax.set_xticks(range(1, len(order) + 1)); ax.set_xticklabels(order)
    H, p, eta2 = kw_results[factor]
    ax.set_title(f'{q}: {LABELS[factor]}  (H = {H:,.0f}, {fmt_p(p)}, $\\eta^2_H$ = {eta2:.2f})')
    ax.set_ylabel('Price (USD, log axis)' if q == 'Q1' else '')

ax = axes[1, 0]
rooms = list(dd['room_type'].cat.categories)
BORO_STYLE = [('Manhattan', '#cce3fd', BLUE), ('Brooklyn', '#fde0cf', '#f47230')]
for k, (boro, face, edge) in enumerate(BORO_STYLE):
    data = [dd.loc[(dd['room_type'] == r) & (dd['neighbourhood_group'] == boro), 'price'] for r in rooms]
    boxes(ax, data, positions=np.arange(len(rooms)) * 2 + k * .7, face=face, edge=edge)
for i, r in enumerate(rooms):
    ax.text(i * 2 + .35, np.log(1300), f"+{q3.loc[r, 'Premium HL (%)']:.0f}%", ha='center', fontsize=7.5, color=INK)
ax.set_xticks(np.arange(len(rooms)) * 2 + .35); ax.set_xticklabels(rooms); ax.set_xlim(-.6, 5.3)
ax.legend([plt.Rectangle((0, 0), 1, 1, fc=f, ec=e) for _, f, e in BORO_STYLE], [b for b, _, _ in BORO_STYLE],
          frameon=False, loc='lower left', ncol=2)
ax.set_title('Q3: Manhattan vs Brooklyn within room type (HL premium)')
ax.set_ylabel('Price (USD, log axis)')

ax = axes[1, 1]
hg = list(dd['host_group'].cat.categories)
boxes(ax, [dd.loc[dd['host_group'] == g, 'price'] for g in hg])
ax.set_xticks(range(1, len(hg) + 1)); ax.set_xticklabels(hg)
ax.set_xlabel('Listings of the host')
ax.set_title(f'Q4: Host listings  (ρ = {rho:.2f}, $\\eta^2_H$ = {eta4:.3f})')
fig.tight_layout()
fig.savefig(FIG / 'fig_confirmatory.png')
plt.show()


# **D. Conclusions of the confirmatory analysis**
# 
# **Assumptions (Figure 12).** The parametric tests are not appropriate. The ANOVA residuals of log(price) are not
# normal in any group (Anderson–Darling p ≤ 0.01; excess kurtosis 1.6–5.9; the Q-Q plots show a heavy right tail,
# so this is not only the high power of the test with large n). Variances are unequal (Brown–Forsythe p < 0.001).
# The non-parametric tests are therefore used. Welch's ANOVA, which allows unequal variances, gives the same conclusions.
# 
# **Q1 – Room type.** Prices differ between room types (Kruskal–Wallis H = 22,409, df = 2, p < 0.001,
# η²_H = 0.46, a large effect). Every pair differs (Dunn, Holm-adjusted p < 0.001). Medians: entire home USD 160,
# private room USD 70, shared room USD 45. This confirms Figure 7.
# 
# **Q2 – Borough.** Prices differ between boroughs (H = 7,022, df = 4, p < 0.001, η²_H = 0.14, large).
# Manhattan (median USD 150) is more expensive than every other borough, followed by Brooklyn (USD 90)
# (all p < 0.001). Queens and Staten Island do not differ (both USD 75, p = 0.97); the Bronx is the cheapest (USD 65).
# 
# **Q3 – Manhattan vs Brooklyn within room type.** Manhattan is more expensive in every room type
# (one-sided Mann–Whitney, Holm p < 0.001). Hodges–Lehmann premiums: +33% for entire homes (95% CI 32–36%, r = 0.34),
# +40% for private rooms (38–42%, r = 0.43), +77% for shared rooms (67–88%, r = 0.57). Without the split the gap
# looks larger (USD 150 vs 90 = +67%), so part of the raw borough difference comes from Manhattan's larger share of
# entire homes (C.2, OR = 1.92). The regression model must contain both variables.
# 
# **Q4 – Host listings.** The overall relation is very weak (Spearman ρ = −0.11; η²_H = 0.028) and not monotone:
# medians USD 119 (1 listing), 90 (2), 79 (3–5), 129 (6+); 6+ and single-listing hosts do not differ (p = 0.82).
# The reason is room type: hosts with 2–5 listings mostly rent private rooms (60–68%). Within room type the
# direction differs: entire homes ρ = +0.10 (median USD 200 for 6+ vs 155 for 1), private rooms ρ = −0.06,
# shared rooms ρ = −0.41. This is a Simpson's-paradox type of confounding; a room type × host listings
# interaction is a candidate feature for part E.
# 
# **Consequences for modelling.** Room type and location are the main price drivers and must enter the model
# together, because they are associated. The host-listing effect is small and depends on room type.

# ## E. Feature Engineering & Dimension Reduction
# 
# **Order of the steps (leakage control).** Feature *selection* and the later models use `price`, so the
# train/test split is made **first** (E.0). Everything that learns from the data (imputation models, rare-level
# grouping, medians used for filling, selection, PCA) is fitted on the training set only and then applied to the
# test set. Features that are fixed formulas of one listing (logs, distances, flags) do not learn from the data
# and are computed the same way for both sets.
# 
# * **E.0** Train/test split by host (80/20, seed 411) and RF + PMM imputation re-fitted on the training set.
# * **E.1** Feature creation and transformation.
# * **E.2** EDA of the new features (training set).
# * **E.3** Feature selection: filter, wrapper and embedded methods.
# * **E.4** Dimension reduction: PCA, t-SNE and UMAP.



# E.0a Train/test split (80/20, seed 411), grouped by host
# Hotels list many near-identical rooms under one host (B.1). If such rooms were split between train and test,
# the test set would contain near-copies of training rows -> optimistic test error. GroupShuffleSplit keeps every
# host completely in one of the two sets.
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_idx, te_idx = next(gss.split(df_miss, groups=df_miss['host_id']))
train_ids, test_ids = df_miss.index[tr_idx], df_miss.index[te_idx]
assert not set(df_miss.loc[train_ids, 'host_id']) & set(df_miss.loc[test_ids, 'host_id'])
split_tab = pd.DataFrame({
    'Listings': [len(train_ids), len(test_ids)],
    'Share (%)': [len(train_ids) / len(df_miss) * 100, len(test_ids) / len(df_miss) * 100],
    'Hosts': [df_miss.loc[train_ids, 'host_id'].nunique(), df_miss.loc[test_ids, 'host_id'].nunique()],
    'Median price': [df_miss.loc[train_ids, 'price'].median(), df_miss.loc[test_ids, 'price'].median()],
    'Entire homes (%)': [(df_miss.loc[ids, 'room_type'] == 'Entire home/apt').mean() * 100 for ids in (train_ids, test_ids)],
    'Manhattan (%)': [(df_miss.loc[ids, 'neighbourhood_group'] == 'Manhattan').mean() * 100 for ids in (train_ids, test_ids)],
    'Missing cells (%)': [df_miss.loc[ids, miss_cols].isna().mean().mean() * 100 for ids in (train_ids, test_ids)],
}, index=['Train', 'Test'])
display(split_tab.round(2))




# E.0b RF + PMM imputation re-fitted on the TRAINING set only (same method as B.11b, chained over the three variables)
# - deterministic zeros first (reviews_per_month of listings without reviews), in both sets
# - each random forest is fitted on observed TRAINING rows; it predicts the missing cells of train and test
# - donors (the 10 closest predictions) come from observed TRAINING rows only -> no information from the test set
def rf_pmm_train_test(tr, te, seed=SEED, cycles=2, k=K_PMM):
    rng_ = np.random.default_rng(seed)
    tr, te = tr.copy(), te.copy()
    for d_ in (tr, te):
        d_.loc[d_['reviews_per_month'].isna() & (d_['number_of_reviews'] == 0), 'reviews_per_month'] = 0.0
    M_tr = {c: tr[c].isna() for c in miss_cols}; M_te = {c: te[c].isna() for c in miss_cols}
    med = {c: tr[c].median() for c in miss_cols}                       # start values: training medians
    cur_tr = tr.fillna(med); cur_te = te.fillna(med)
    for _ in range(cycles):
        for col in miss_cols:
            X_tr, X_te = _design(cur_tr), _design(cur_te).reindex(columns=_design(cur_tr).columns, fill_value=0)
            y_tr = X_tr.pop(col); X_te = X_te.drop(columns=col)
            m_tr, m_te = M_tr[col], M_te[col]
            rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.5, oob_score=True,
                                       n_jobs=-1, random_state=seed).fit(X_tr[~m_tr], y_tr[~m_tr])
            ok = np.ones((~m_tr).sum(), bool)
            if col == 'reviews_per_month':
                ok = (tr.loc[~m_tr, 'number_of_reviews'] > 0).to_numpy()
            donor_pred, donor_val = rf.oob_prediction_[ok], tr.loc[~m_tr, col].to_numpy()[ok]
            nn = NearestNeighbors(n_neighbors=k).fit(donor_pred.reshape(-1, 1))
            for cur, m, X in ((cur_tr, m_tr, X_tr), (cur_te, m_te, X_te)):
                if m.any():
                    _, idx = nn.kneighbors(rf.predict(X[m]).reshape(-1, 1))
                    cur.loc[m, col] = donor_val[idx[np.arange(len(idx)), rng_.integers(0, k, len(idx))]]
    return cur_tr, cur_te

train_imp, test_imp = rf_pmm_train_test(df_miss.loc[train_ids], df_miss.loc[test_ids])
for d_ in (train_imp, test_imp):
    d_['minimum_nights'] = d_['minimum_nights'].astype(int); d_['availability_365'] = d_['availability_365'].astype(int)
assert train_imp[miss_cols].notna().all().all() and test_imp[miss_cols].notna().all().all()

# Same checks as B.12 (truth known): KS against the hidden true values and before-vs-after KS distance
rows = []
for name, d_, ids in [('Train', train_imp, train_ids), ('Test', test_imp, test_ids)]:
    for col in miss_cols:
        m = df_miss.loc[ids, col].isna() & ~((col == 'reviews_per_month') & (df_miss.loc[ids, 'number_of_reviews'] == 0))
        rows.append({'Set': name, 'Variable': col, 'Imputed cells': int(m.sum()),
                     'KS p vs truth': stats.ks_2samp(d_.loc[m[m].index, col], df_complete.loc[m[m].index, col]).pvalue,
                     'KS D before vs after': stats.ks_2samp(df_miss.loc[ids, col].dropna(), d_[col]).statistic,
                     'Mean after': d_[col].mean(), 'True mean': df_complete.loc[ids, col].mean()})
display(pd.DataFrame(rows).set_index(['Set', 'Variable']).round(3))




# E.1 Feature creation and transformation (fixed formulas per listing -> same code for train and test)
# Values learned from data (median fill, rare neighbourhoods) come from the TRAINING set only.
import re
CENTER = (40.7580, -73.9855)                               # Times Square, the commercial centre of Manhattan
KEYWORDS = {                                               # chosen from their meaning, not from their price effect
    'kw_luxury':   r'luxury|luxurious|penthouse|townhouse',
    'kw_spacious': r'spacious|huge|large',
    'kw_small':    r'cozy|cosy|small|tiny',
    'kw_budget':   r'cheap|budget|hostel|affordable',
    'kw_studio':   r'studio',
    'kw_loft':     r'loft',
    'kw_view':     r'view|views',
}

def haversine_km(lat, lon, lat0, lon0):
    p = np.radians
    a = np.sin(p(lat - lat0) / 2) ** 2 + np.cos(p(lat)) * np.cos(p(lat0)) * np.sin(p(lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def make_features(d):
    f = pd.DataFrame(index=d.index)
    f['log_price'] = np.log(d['price'])                                       # response (C.1: skewness 19.1 -> 0.61)
    # transformations of skewed predictors
    f['log_min_nights'] = np.log(d['minimum_nights'])
    f['log_reviews'] = np.log1p(d['number_of_reviews'])
    f['log_rpm'] = np.log1p(d['reviews_per_month'])
    f['log_host_listings'] = np.log1p(d['calculated_host_listings_count'])
    f['availability_365'] = d['availability_365']
    f['latitude'], f['longitude'] = d['latitude'], d['longitude']
    # new numeric features
    f['dist_center_km'] = haversine_km(d['latitude'], d['longitude'], *CENTER)
    f['log_dist_center'] = np.log(f['dist_center_km'])
    days = (SCRAPE_DATE - d['last_review']).dt.days                            # NaN when never reviewed
    f['has_reviews'] = d['number_of_reviews'].gt(0).astype(int)
    f['log_days_since_review'] = np.log1p(days)                                 # filled below with the train median
    # booking-rule flags
    f['monthly_rental'] = d['minimum_nights'].ge(30).astype(int)               # NYC 30-day rule (B.3)
    f['not_available'] = d['availability_365'].eq(0).astype(int)              # 36.6% spike at 0 days (C.1)
    # listing title (15 titles are empty -> no keyword)
    name = d['name'].fillna('').str.lower()
    f['title_length'] = name.str.len()
    for k, pat in KEYWORDS.items():
        f[k] = name.str.contains(rf'\b(?:{pat})\b').astype(int)
    br = name.str.extract(r'\b([1-6])\s*(?:br|bd|bdr|bdrm|bed|beds|bedroom|bedrooms)\b')[0]
    f['title_bedrooms'] = br.astype(float).fillna(0)                          # 0 = not stated in the title
    # categorical features
    f['room_type'] = d['room_type'].astype(str)
    f['borough'] = d['neighbourhood_group'].astype(str)
    f['neighbourhood'] = d['neighbourhood'].astype(str)
    f['host_group'] = pd.cut(d['calculated_host_listings_count'], [0, 1, 2, 5, np.inf],
                             labels=['1', '2', '3-5', '6+']).astype(str)
    return f

feat_tr, feat_te = make_features(train_imp), make_features(test_imp)

# learned from the training set only
med_days = feat_tr['log_days_since_review'].median()
for f in (feat_tr, feat_te):
    f['log_days_since_review'] = f['log_days_since_review'].fillna(med_days)    # has_reviews = 0 marks these rows
hood_n = feat_tr['neighbourhood'].value_counts()
RARE_MIN = 30                                                                    # C.1: 106 of 221 have < 30 listings
keep_hoods = set(hood_n[hood_n >= RARE_MIN].index)
for f in (feat_tr, feat_te):
    f['neighbourhood_g'] = np.where(f['neighbourhood'].isin(keep_hoods), f['neighbourhood'], 'Other ' + f['borough'])
# interaction suggested by Q4 (Simpson-type reversal of host listings within room type)
for f in (feat_tr, feat_te):
    f['entire_x_log_host'] = (f['room_type'] == 'Entire home/apt') * f['log_host_listings']
    f['shared_x_log_host'] = (f['room_type'] == 'Shared room') * f['log_host_listings']

print(f'Neighbourhoods: {feat_tr["neighbourhood"].nunique()} -> {feat_tr["neighbourhood_g"].nunique()} levels '
      f'(< {RARE_MIN} training listings merged into "Other <borough>")')
print('Test listings in a merged level:', int(feat_te['neighbourhood_g'].str.startswith('Other').sum()))
NEW_FEATS = ['dist_center_km', 'log_dist_center', 'has_reviews', 'log_days_since_review', 'monthly_rental',
             'not_available', 'title_length', *KEYWORDS, 'title_bedrooms', 'entire_x_log_host', 'shared_x_log_host']
feature_table = pd.DataFrame({
    'Mean (train)': feat_tr[NEW_FEATS].mean(), 'Share > 0 (%)': (feat_tr[NEW_FEATS] > 0).mean() * 100,
    'Spearman ρ with log(price) (train)': [feat_tr[c].corr(feat_tr['log_price'], method='spearman') for c in NEW_FEATS],
})
display(feature_table.round(3))




# E.2 EDA of the new features (training set)  -> Figure 14
# (a) log(price) against distance to the centre, (b) price by bedrooms stated in the title,
# (c) median-price ratio with vs without each title keyword (within room type, so the keyword is not just a
#     proxy for entire homes), (d) collinearity: strongest Spearman correlations among the numeric features.
ft = feat_tr
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.4), gridspec_kw={'width_ratios': [1.1, 1, 1.1]})
ax = axes[0]
hb = ax.hexbin(ft['dist_center_km'], ft['log_price'], gridsize=35, cmap=SEQUENTIAL, mincnt=1, bins='log', linewidths=0)
med = ft['log_price'].groupby(pd.qcut(ft['dist_center_km'], 20), observed=True).median()
ax.plot([iv.mid for iv in med.index], med.values, color=INK, linewidth=1.5)
ax.set_yticks(np.log(USD_TICKS)); ax.set_yticklabels(USD_LAB); ax.set_ylim(np.log(10), np.log(10000))
ax.set_xlabel('Distance to Times Square (km)'); ax.set_ylabel('Price (USD, log axis)')
rho_d = ft['dist_center_km'].corr(ft['log_price'], method='spearman')
ax.set_title(f'Distance to centre   ρ = {rho_d:.2f}')

ax = axes[1]
bed = ft['title_bedrooms'].clip(upper=4).astype(int)
lv = [0, 1, 2, 3, 4]
ax.boxplot([ft.loc[(bed == b) & (ft['room_type'] == 'Entire home/apt'), 'log_price'] for b in lv], widths=.55,
           patch_artist=True, showfliers=False, boxprops=dict(facecolor='#cce3fd', edgecolor=BLUE),
           medianprops=dict(color=INK, linewidth=1.5), whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
ax.set_xticks(range(1, 6)); ax.set_xticklabels(['not stated', '1', '2', '3', '4+'])
ax.set_yticks(np.log(USD_TICKS)); ax.set_yticklabels(USD_LAB); ax.set_ylim(np.log(10), np.log(3000))
ax.set_xlabel('Bedrooms in the title'); ax.grid(axis='x', visible=False)
ax.set_title('Entire homes: bedrooms in title')

ax = axes[2]
kw_rows = []
for k in KEYWORDS:
    ratios = []
    for room in ['Entire home/apt', 'Private room']:
        g = ft[ft['room_type'] == room]
        ratios.append(np.exp(g.loc[g[k] == 1, 'log_price'].median() - g.loc[g[k] == 0, 'log_price'].median()))
    kw_rows.append({'Keyword': k.replace('kw_', ''), 'Entire home': ratios[0], 'Private room': ratios[1],
                    'Listings (%)': ft[k].mean() * 100})
kw_tab = pd.DataFrame(kw_rows).set_index('Keyword').sort_values('Entire home')
y = np.arange(len(kw_tab))
ax.barh(y + .18, (kw_tab['Entire home'] - 1) * 100, height=.34, color=BLUE, label='Entire home')
ax.barh(y - .18, (kw_tab['Private room'] - 1) * 100, height=.34, color='#f47230', label='Private room')
ax.axvline(0, color=INK, linewidth=.8)
ax.set_yticks(y); ax.set_yticklabels(kw_tab.index); ax.grid(axis='y', visible=False)
ax.set_xlabel('Median price difference (%)'); ax.set_title('Title keyword: with vs without')
ax.legend(frameon=False, loc='lower right', fontsize=6.5)
fig.tight_layout(w_pad=0.8)
fig.savefig(FIG / 'fig_new_features.png')
plt.show()
display(kw_tab.round(2))

# Collinearity among the numeric features (input for the selection in E.3 and the VIF check in F)
num_feats = ['log_min_nights', 'log_reviews', 'log_rpm', 'log_host_listings', 'availability_365', 'latitude',
             'longitude', 'dist_center_km', 'log_days_since_review', 'title_length', 'title_bedrooms']
cm = ft[num_feats].corr(method='spearman')
pairs_ = (cm.where(np.triu(np.ones(cm.shape, bool), k=1)).stack().rename('Spearman ρ')
            .sort_values(key=abs, ascending=False).head(6))
print('Strongest correlations between numeric features (train):')
display(pairs_.round(3).to_frame())


# **E.0–E.2 findings**
# * **Split (E.0):** 38,865 training and 10,005 test listings; no host appears in both sets. The sets are alike
#   (entire homes 51.6% vs 53.6%, Manhattan 44.1% vs 45.3%). Re-fitted on the training set alone, RF + PMM still
#   keeps the distributions (KS p ≥ 0.63 against the truth, before-vs-after KS D ≤ 0.011, also in the test set).
# * **Distance to Times Square** is the strongest numeric feature (ρ = −0.46, stronger than longitude −0.44):
#   the median price falls quickly over the first ~8 km and is flat beyond ~12 km (Figure 14a) → used on the
#   log scale (`log_dist_center`).
# * **Bedrooms stated in the title** (18% of listings) separate prices of entire homes: median rises from about
#   USD 150 (1 bedroom) to over USD 300 (4+) (Figure 14b; ρ = 0.30 overall).
# * **Title keywords** act as expected within room type: *luxury* +46% / +33%, *view* +38%, *budget* −36% / −24%,
#   *small/cozy* −21% / −11%; *studio* is cheaper as an entire home but dearer than a typical private room;
#   *spacious* makes no difference (Figure 14c).
# * **Reviews:** `has_reviews` and the days since the last review are only weakly related to price (|ρ| ≤ 0.07).
# * **Collinearity:** log reviews vs log reviews per month ρ = 0.85; days since last review vs reviews per month
#   −0.56; distance vs longitude/latitude 0.56 / −0.52. These pairs are handled by the selection (E.3) and checked
#   with VIF in F.
# * **Interaction** room type × host listings: within entire homes larger hosts are dearer, within shared rooms
#   cheaper (Q4); the ρ = 0.66 of `entire_x_log_host` mostly reflects the entire-home indicator itself, so its own
#   value is judged in the model.

# ### E.3 Feature selection (training set only)
# Candidates: 27 feature *groups* (a categorical variable with its dummies counts as one group). Target: log(price)
# (C.1: the log removes most of the skewness; the final choice is checked with the model diagnostics in F).
# * **Filter:** relevance = |Spearman ρ| with log(price) for numeric/binary features, η²_H (Kruskal–Wallis) for
#   categorical ones; kept if |ρ| ≥ 0.05 or η²_H ≥ 0.01. Redundancy: of two features with |ρ| > 0.8, the less
#   relevant one is dropped.
# * **Wrapper:** forward selection of groups with an OLS model, scored by 5-fold cross-validated RMSE. The folds
#   are grouped by host (GroupKFold), as in the train/test split. A group is added only if it lowers the CV RMSE by
#   at least 0.1%.
# * **Embedded:** Lasso on standardised features, penalty chosen by the same 5-fold grouped CV; the *one-standard-
#   error* penalty (largest penalty within 1 SE of the best CV error) is used for selection, because with
#   39,000 rows the minimum-error penalty keeps almost every feature.
# * **Final set:** groups chosen by **all three** methods. (With 39,000 rows the filter and the Lasso keep almost
#   every group, so a 2-of-3 vote would keep 25 of 27 groups and the selection would remove nothing.)



# E.3a Candidate feature groups, design matrix and grouped CV folds (all built on the training set)
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.linear_model import LinearRegression, LassoCV, Lasso
from sklearn.pipeline import make_pipeline

NUM_FEATS = ['log_min_nights', 'log_reviews', 'log_rpm', 'log_host_listings', 'availability_365', 'latitude',
             'longitude', 'log_dist_center', 'log_days_since_review', 'title_length', 'title_bedrooms',
             'entire_x_log_host', 'shared_x_log_host']
BIN_FEATS = ['has_reviews', 'monthly_rental', 'not_available', *KEYWORDS]
CAT_FEATS = ['room_type', 'borough', 'neighbourhood_g', 'host_group']
GROUPS = NUM_FEATS + BIN_FEATS + CAT_FEATS

def design(f, groups, ref_cols=None):
    """0/1 dummies for categorical groups (first level dropped); columns aligned to the training design."""
    cats = [g for g in groups if g in CAT_FEATS]
    parts = [f[[g for g in groups if g not in CAT_FEATS]].astype(float)]
    if cats:
        parts.append(pd.get_dummies(f[cats], prefix=cats, prefix_sep='=', drop_first=True, dtype=float))
    X = pd.concat(parts, axis=1)
    return X if ref_cols is None else X.reindex(columns=ref_cols, fill_value=0.0)

def col_group(col):
    return col.split('=')[0]

y_tr = feat_tr['log_price']
host_tr = df_miss.loc[feat_tr.index, 'host_id']
cv5 = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv5.split(feat_tr, y_tr, groups=host_tr))

def cv_rmse(groups):
    if not groups:                                     # intercept-only model: predict the training-fold mean
        return np.mean([np.sqrt(((y_tr.iloc[te] - y_tr.iloc[tr].mean()) ** 2).mean()) for tr, te in folds])
    X = X_all_tr.loc[:, X_all_tr.columns.map(col_group).isin(groups)].to_numpy()
    s = cross_val_score(LinearRegression(), X, y_tr, cv=folds, scoring='neg_root_mean_squared_error')
    return -s.mean()

X_all_tr = design(feat_tr, GROUPS)
print(f'{len(GROUPS)} feature groups -> {X_all_tr.shape[1]} columns in the design matrix; '
      f'CV RMSE of log(price): no features {cv_rmse([]):.4f}, all features {cv_rmse(GROUPS):.4f}')




# E.3b Filter method: relevance (Spearman / eta²_H) and redundancy (|rho| > 0.8)
filt = []
for g in GROUPS:
    if g in CAT_FEATS:
        H, p, eta2 = kruskal_summary(feat_tr.assign(price=feat_tr['log_price']), g, y='log_price')
        filt.append({'Group': g, 'Measure': 'η²_H', 'Relevance': eta2, 'Relevant': eta2 >= 0.01})
    else:
        r_ = feat_tr[g].corr(feat_tr['log_price'], method='spearman')
        filt.append({'Group': g, 'Measure': 'Spearman ρ', 'Relevance': r_, 'Relevant': abs(r_) >= 0.05})
filt = pd.DataFrame(filt).set_index('Group')
cand = [g for g in filt.index if filt.loc[g, 'Relevant'] and g not in CAT_FEATS]
cm_ = feat_tr[cand].corr(method='spearman').abs()
redundant = set()
for i, a in enumerate(cand):
    for b in cand[i + 1:]:
        if cm_.loc[a, b] > 0.8 and a not in redundant and b not in redundant:
            weaker = a if abs(filt.loc[a, 'Relevance']) < abs(filt.loc[b, 'Relevance']) else b
            redundant.add(weaker)
            print(f'redundant pair: {a} / {b} (ρ = {cm_.loc[a, b]:.2f}) -> drop {weaker}')
filt['Filter'] = filt['Relevant'] & ~filt.index.isin(redundant)
sel_filter = list(filt.index[filt['Filter']])
print(f'Filter keeps {len(sel_filter)} of {len(GROUPS)} groups')
display(filt.round(3))




# E.3c Wrapper method: forward selection of feature groups, OLS, 5-fold grouped CV RMSE
t0 = time.time()
selected, path = [], [{'Step': 0, 'Added': '(none)', 'CV RMSE': cv_rmse([])}]
remaining = list(GROUPS)
while remaining:
    scores = {g: cv_rmse(selected + [g]) for g in remaining}
    best = min(scores, key=scores.get)
    if scores[best] > path[-1]['CV RMSE'] * (1 - 0.001):              # gain < 0.1% -> stop
        break
    selected.append(best); remaining.remove(best)
    path.append({'Step': len(selected), 'Added': best, 'CV RMSE': scores[best]})
sel_wrapper = list(selected)
wrap_path = pd.DataFrame(path).set_index('Step')
wrap_path['Gain (%)'] = (1 - wrap_path['CV RMSE'] / wrap_path['CV RMSE'].shift()) * 100
print(f'Wrapper keeps {len(sel_wrapper)} groups ({time.time() - t0:.0f} s)')
display(wrap_path.round(4))




# E.3d Embedded method: Lasso with grouped CV; selection at the 1-SE penalty  -> Figure 15
Xs_tr = X_all_tr.to_numpy()
sc_sel = StandardScaler().fit(Xs_tr)
Zs_tr = sc_sel.transform(Xs_tr)
lasso_cv = LassoCV(alphas=60, cv=folds, random_state=SEED, n_jobs=-1, max_iter=5000).fit(Zs_tr, y_tr)
mse_mean = lasso_cv.mse_path_.mean(axis=1)
mse_se = lasso_cv.mse_path_.std(axis=1) / np.sqrt(len(folds))
i_min = mse_mean.argmin()
alpha_1se = lasso_cv.alphas_[mse_mean <= mse_mean[i_min] + mse_se[i_min]].max()
lasso_1se = Lasso(alpha=alpha_1se, max_iter=5000).fit(Zs_tr, y_tr)
coef_ = pd.Series(lasso_1se.coef_, index=X_all_tr.columns)
grp_nonzero = coef_.ne(0).groupby(coef_.index.map(col_group)).any()
sel_embedded = [g for g in GROUPS if grp_nonzero.get(g, False)]
print(f'alpha_min = {lasso_cv.alpha_:.5f} (non-zero columns: {(lasso_cv.coef_ != 0).sum()} of {len(coef_)}), '
      f'alpha_1se = {alpha_1se:.5f} (non-zero columns: {(coef_ != 0).sum()})')
print(f'Embedded (Lasso, 1-SE) keeps {len(sel_embedded)} groups; dropped: {[g for g in GROUPS if g not in sel_embedded]}')

fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.4))
ax = axes[0]
la = np.log10(lasso_cv.alphas_)
ax.fill_between(la, np.sqrt(mse_mean - mse_se), np.sqrt(mse_mean + mse_se), color='#cce3fd', linewidth=0)
ax.plot(la, np.sqrt(mse_mean), color=BLUE, linewidth=1.5)
for a, lab in [(lasso_cv.alpha_, 'min'), (alpha_1se, '1-SE')]:
    ax.axvline(np.log10(a), color=INK, linewidth=.8)
    ax.text(np.log10(a), ax.get_ylim()[1], f' {lab}', fontsize=7, va='top')
ax.set_xlabel('log10(penalty α)'); ax.set_ylabel('CV RMSE of log(price)'); ax.set_title('Lasso: grouped 5-fold CV')
ax = axes[1]
ax.plot(wrap_path.index, wrap_path['CV RMSE'], marker='o', markersize=3, color=BLUE, linewidth=1.3)
NICE = {'room_type': 'room type', 'neighbourhood_g': 'neighbourhood', 'title_bedrooms': 'bedrooms in title'}
for (s_, row), off in zip(wrap_path.iloc[1:4].iterrows(), [(6, 4), (6, 6), (4, -12)]):
    ax.annotate(f'+ {NICE[row["Added"]]}', (s_, row['CV RMSE']), xytext=off, textcoords='offset points', fontsize=7)
ax.set_xlabel('Feature groups added'); ax.set_title('Forward selection (OLS, grouped 5-fold CV)')
fig.tight_layout(w_pad=1)
fig.savefig(FIG / 'fig_feature_selection.png')
plt.show()




# E.3e Agreement of the three methods and the final feature set (chosen by all three)
agree = pd.DataFrame({'Filter': [g in sel_filter for g in GROUPS], 'Wrapper': [g in sel_wrapper for g in GROUPS],
                      'Embedded (Lasso 1-SE)': [g in sel_embedded for g in GROUPS]}, index=GROUPS)
agree['Votes'] = agree.sum(axis=1)
agree['Wrapper step'] = [sel_wrapper.index(g) + 1 if g in sel_wrapper else np.nan for g in GROUPS]
SELECTED = [g for g in GROUPS if agree.loc[g, 'Votes'] == 3]
print(f'Final feature set: {len(SELECTED)} of {len(GROUPS)} groups; CV RMSE all = {cv_rmse(GROUPS):.4f}, '
      f'selected = {cv_rmse(SELECTED):.4f}, wrapper set = {cv_rmse(sel_wrapper):.4f}, '
      f'2-of-3 vote ({int((agree["Votes"] >= 2).sum())} groups) = {cv_rmse([g for g in GROUPS if agree.loc[g, "Votes"] >= 2]):.4f}')
print('Selected groups:', SELECTED)
display(agree.sort_values(['Votes', 'Wrapper step'], ascending=[False, True]))


# **E.3 findings.** Room type and neighbourhood carry most of the information: alone they lower the grouped-CV
# RMSE of log(price) from 0.698 to 0.484 (−31%), and all 27 groups reach 0.446. The filter drops two irrelevant
# groups (*spacious*, days since the last review) and two redundant ones (number of reviews, ρ = 0.85 with reviews
# per month; not available, ρ = 0.85 with availability). Forward selection stops after 15 groups, and the Lasso at
# the 1-SE penalty keeps 25 groups (75 of 142 columns). The final set holds the 13 groups chosen by all three
# methods (see the table and the CV RMSE above). Location enters through neighbourhood and distance to the centre;
# latitude, longitude and borough add almost nothing on top of them.

# ### E.4 Dimension reduction
# * **PCA** on the standardised full design matrix of the training set (142 columns). The components are
#   linear, can be applied to new data, and are used as features for the PCA model in F (principal-component
#   regression); the number of components is chosen there by CV.
# * **t-SNE and UMAP** (non-linear, for visualisation) on a random sample of 5,000 training listings, input = the
#   standardised numeric, binary, room-type and borough features (the 110 neighbourhood dummies are left out so
#   that they do not dominate the distances). Hyperparameters tuned: t-SNE perplexity 5 / 30 / 100, UMAP
#   n_neighbors 5 / 30 / 100 (min_dist 0.1). Each embedding is scored by its **trustworthiness** (share of the
#   2-D neighbours that are also neighbours in the original space, k = 10) and coloured by log(price).



# E.4a PCA (fitted on the training set)  -> Figure 16
from sklearn.decomposition import PCA
pca_scaler = StandardScaler().fit(X_all_tr)
Z_pca_tr = pca_scaler.transform(X_all_tr)
pca = PCA(random_state=SEED).fit(Z_pca_tr)
cumvar = np.cumsum(pca.explained_variance_ratio_)
k80, k90 = int(np.searchsorted(cumvar, .80) + 1), int(np.searchsorted(cumvar, .90) + 1)
print(f'PC1 {pca.explained_variance_ratio_[0]:.1%}, PC2 {pca.explained_variance_ratio_[1]:.1%}; '
      f'components for 80% of the variance: {k80}, for 90%: {k90} (of {Z_pca_tr.shape[1]})')
scores_tr = pca.transform(Z_pca_tr)
print('Spearman ρ of the first five components with log(price):',
      [round(pd.Series(scores_tr[:, j]).corr(pd.Series(y_tr.to_numpy()), method='spearman'), 3) for j in range(5)])
load = pd.DataFrame(pca.components_[:2].T, index=X_all_tr.columns, columns=['PC1', 'PC2'])
for pc in ['PC1', 'PC2']:
    print(f'Largest loadings on {pc}:', load[pc].abs().sort_values(ascending=False).head(6).index.tolist())

fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.4))
ax = axes[0]
ax.plot(np.arange(1, len(cumvar) + 1), cumvar * 100, color=BLUE, linewidth=1.5)
for k_, lvl in [(k80, 80), (k90, 90)]:
    ax.plot([k_, k_], [0, lvl], color=MUTED, linewidth=.8); ax.plot([0, k_], [lvl, lvl], color=MUTED, linewidth=.8)
    ax.text(k_ + 2, lvl - 6, f'{lvl}%: {k_} PCs', fontsize=7, color=INK)
ax.set_xlim(0, len(cumvar) + 1); ax.set_ylim(0, 101)
ax.set_xlabel('Number of components'); ax.set_ylabel('Cumulative variance explained (%)')
ax.set_title(f'PCA: cumulative variance (PC1 {pca.explained_variance_ratio_[0]:.1%})')
ax = axes[1]
sub_i = np.random.default_rng(SEED).choice(len(scores_tr), 5000, replace=False)
sc_ = ax.scatter(scores_tr[sub_i, 0], scores_tr[sub_i, 1], c=y_tr.to_numpy()[sub_i], cmap=SEQUENTIAL, s=2, linewidths=0,
                 vmin=np.log(30), vmax=np.log(500))
cb = fig.colorbar(sc_, ax=ax, shrink=.8); cb.set_ticks(np.log([30, 100, 300])); cb.set_ticklabels(['$30', '$100', '$300'])
ax.set_xlabel('PC1'); ax.set_ylabel('PC2'); ax.set_title('PC1 vs PC2, coloured by price')
fig.tight_layout(w_pad=1)
fig.savefig(FIG / 'fig_pca.png')
plt.show()




# E.4b t-SNE and UMAP with hyperparameter tuning (sample of 5,000 training listings)  -> Figure 17
from sklearn.manifold import TSNE, trustworthiness
import umap

vis_groups = [g for g in GROUPS if g != 'neighbourhood_g']
X_vis = design(feat_tr, vis_groups)
vis_i = np.random.default_rng(SEED).choice(len(X_vis), 5000, replace=False)
Z_vis = StandardScaler().fit_transform(X_vis.to_numpy()[vis_i])
col_vis = y_tr.to_numpy()[vis_i]

embeds, trust = {}, []
for perp in [5, 30, 100]:
    t0 = time.time()
    E = TSNE(n_components=2, perplexity=perp, init='pca', random_state=SEED).fit_transform(Z_vis)
    embeds[('t-SNE', perp)] = E
    trust.append({'Method': 't-SNE', 'Setting': f'perplexity = {perp}',
                  'Trustworthiness (k = 10)': trustworthiness(Z_vis, E, n_neighbors=10), 'Time (s)': time.time() - t0})
for nn_ in [5, 30, 100]:
    t0 = time.time()
    E = umap.UMAP(n_neighbors=nn_, min_dist=0.1, random_state=SEED, n_jobs=1, compatibility_layout=True).fit_transform(Z_vis)
    embeds[('UMAP', nn_)] = E
    trust.append({'Method': 'UMAP', 'Setting': f'n_neighbors = {nn_}',
                  'Trustworthiness (k = 10)': trustworthiness(Z_vis, E, n_neighbors=10), 'Time (s)': time.time() - t0})
E = PCA(n_components=2, random_state=SEED).fit_transform(Z_vis)          # same input as t-SNE / UMAP
trust.append({'Method': 'PCA', 'Setting': 'PC1-PC2 (same input)',
              'Trustworthiness (k = 10)': trustworthiness(Z_vis, E, n_neighbors=10), 'Time (s)': np.nan})
trust_tab = pd.DataFrame(trust)
display(trust_tab.round(3))

room_vis = feat_tr['room_type'].to_numpy()[vis_i]
fig, axes = plt.subplots(2, 3, figsize=(FULL, 4.6))
for ax, key in zip(axes.flat, embeds):
    E = embeds[key]
    sc_ = ax.scatter(E[:, 0], E[:, 1], c=col_vis, cmap=SEQUENTIAL, s=1.5, linewidths=0, vmin=np.log(30), vmax=np.log(500))
    tw = trust_tab.loc[(trust_tab['Method'] == key[0]) & trust_tab['Setting'].str.endswith(f'= {key[1]}'),
                       'Trustworthiness (k = 10)'].iloc[0]
    lab = 'perplexity' if key[0] == 't-SNE' else 'n_neighbors'
    ax.set_title(f'{key[0]}, {lab} = {key[1]}\ntrustworthiness {tw:.3f}', fontsize=8)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
cb = fig.colorbar(sc_, ax=axes, shrink=.6, label='Nightly price (log scale)')
cb.set_ticks(np.log([30, 100, 300])); cb.set_ticklabels(['$30', '$100', '$300'])
fig.savefig(FIG / 'fig_tsne_umap.png')
plt.show()

# Which structure do the clusters follow? Share of the dominant room type within 2-D neighbourhoods
from sklearn.neighbors import NearestNeighbors as _NN
purity = {}
for key, E in embeds.items():
    _, idx = _NN(n_neighbors=11).fit(E).kneighbors(E)
    purity[f'{key[0]} {key[1]}'] = (room_vis[idx[:, 1:]] == room_vis[:, None]).mean()
print('Share of the 10 nearest 2-D neighbours with the same room type:', {k: round(v, 3) for k, v in purity.items()})


# **E.4 findings and plausibility as model features**
# * **PCA.** The variance is spread over many components: PC1 explains only 3.3% and 98 of 142 components are
#   needed for 80% of the variance, because most columns are nearly unrelated 0/1 dummies (110 neighbourhood
#   levels). PC1 is a location axis (Manhattan, distance to the centre, entire homes of large hosts) and is the only
#   component clearly related to price (ρ = 0.49); PC2 is an activity axis (availability, host size, reviews).
#   **Plausible as features:** PCA is linear and can be applied to the test set with the training loadings, so a
#   principal-component regression is fitted in F and compared in G. The price is interpretability (each PC mixes
#   many variables) and, judging by the scree curve, many components will be needed.
# * **t-SNE and UMAP.** All six embeddings keep the local structure well (trustworthiness 0.98–1.00, against 0.73
#   for the first two PCs of the same input). Small settings (perplexity 5, n_neighbors 5) break the data into many tiny clusters;
#   large settings (100) merge them; perplexity 30 and n_neighbors 30 give the clearest picture. The clusters are
#   formed by the 0/1 features: about 90% of each listing's 2-D neighbours have the same room type. Price changes
#   within clusters but no separate price structure appears beyond what room type and location already explain.
# * **Not used as model features.** t-SNE has no mapping for new listings, so it cannot be applied to the test
#   set without leakage; UMAP coordinates depend on the seed and the hyperparameters, have no meaning, and would
#   only repeat room type and location. They are used here for visualisation only, as the guideline suggests.

# ## F. Statistical Modeling (continuous target → linear regression)
# * **Setup:** training/test split from E.0 (by host, seed 411); 5-fold cross-validation grouped by host on the
#   training set; every scaler, PCA and penalty is fitted inside the training data only. The test set is used
#   once, in part G.
# * **Models:** OLS with (1) all features, (2) the selected features (E.3), (3) principal components (E.4);
#   Ridge, Lasso and Elastic Net with tuned penalties. No machine-learning model is used.
# * **Assumption checks for OLS:** linearity and constant variance (residuals vs fitted values, Breusch–Pagan
#   test), normality of the residuals (Q-Q plot, skewness, kurtosis, Jarque–Bera), multicollinearity (VIF),
#   influential points (Cook's distance), and the choice of the response transformation (Box–Cox).
# * The target is not a class, so the imbalanced-data methods of the guideline (SMOTE, ROSE) do not apply.



# F.0 Response transformation: Box-Cox on the training prices (lambda = 0 means log)
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import jarque_bera

price_tr = df_miss.loc[feat_tr.index, 'price']
bc_vals, bc_lambda = stats.boxcox(price_tr)
_, _, bc_ci = stats.boxcox(price_tr, alpha=0.05)
print(f'Box-Cox lambda = {bc_lambda:.3f} (95% CI {bc_ci[0]:.3f} to {bc_ci[1]:.3f}); '
      f'skewness: price {price_tr.skew():.2f}, log(price) {np.log(price_tr).skew():.2f}, Box-Cox {pd.Series(bc_vals).skew():.2f}')




# F.1 OLS with all features on the training set: assumption checks
def ols_fit(X, y):
    return sm.OLS(y, sm.add_constant(X, has_constant='add')).fit()

def ols_diagnostics(fit, name):
    r = fit.resid
    jb, jb_p, sk, ku = jarque_bera(r)
    bp = het_breuschpagan(r, fit.model.exog)
    return {'Model': name, 'n': int(fit.nobs), 'Columns': int(fit.df_model), 'R²': fit.rsquared, 'Adj. R²': fit.rsquared_adj,
            'Residual skewness': sk, 'Residual excess kurtosis': ku - 3, 'Jarque-Bera p': fmt_p(jb_p),
            'Breusch-Pagan LM': bp[0], 'Breusch-Pagan p': fmt_p(bp[1])}

# Every neighbourhood lies in one borough, so the borough dummies are an exact linear combination of the
# neighbourhood dummies (VIF = infinity). Borough is therefore left out of the all-features model; no information is lost.
ALL_MODEL = [g for g in GROUPS if g != 'borough']
X_all_m = design(feat_tr, ALL_MODEL)
ols_all = ols_fit(X_all_m, y_tr)
diag_rows = [ols_diagnostics(ols_all, 'OLS all features')]
display(pd.DataFrame(diag_rows).set_index('Model').round(3))

# Multicollinearity: VIF of every non-neighbourhood column (neighbourhood dummies are one categorical variable)
exog_all = ols_all.model.exog
vif_cols = [c for c in X_all_m.columns if not c.startswith('neighbourhood_g=')]
vif = pd.Series({c: variance_inflation_factor(exog_all, list(X_all_m.columns).index(c) + 1) for c in vif_cols},
                name='VIF').sort_values(ascending=False)
print('Columns with VIF > 5:'); display(vif[vif > 5].round(1).to_frame())

# Influence: Cook's distance; the six listings at USD 9,999-10,000 flagged in B.5
infl = ols_all.get_influence()
cooks = pd.Series(infl.cooks_distance[0], index=X_all_m.index)
stud = pd.Series(infl.resid_studentized_internal, index=X_all_m.index)
cut = 4 / len(cooks)
flag_tr = df_miss.loc[X_all_m.index, 'price_flag']
print(f"Cook's distance > 4/n ({cut:.1e}): {int((cooks > cut).sum())} listings ({(cooks > cut).mean():.1%}); "
      f'max = {cooks.max():.4f}')
flag_tab = pd.DataFrame({'price': price_tr[flag_tr], "Cook's D": cooks[flag_tr], 'Rank of Cook D': cooks.rank(ascending=False)[flag_tr],
                         'Studentized residual': stud[flag_tr], 'Room type': feat_tr.loc[flag_tr, 'room_type'],
                         'Neighbourhood': feat_tr.loc[flag_tr, 'neighbourhood']})
print(f'Flagged USD 9,999-10,000 listings in the training set: {int(flag_tr.sum())}')
display(flag_tab.round(4))




# F.2 Decision on the flagged prices and refit
# Rule fixed in B.5: a flagged price is removed from the TRAINING data if it is influential (Cook's D > 4/n) and an
# outlier (|studentized residual| > 3). The test set is never changed, so the test error stays honest.
drop_ids = flag_tab.index[(flag_tab["Cook's D"] > cut) & (flag_tab['Studentized residual'].abs() > 3)]
print(f'Removed from the training data: {len(drop_ids)} of {int(flag_tr.sum())} flagged listings')
keep = ~X_all_m.index.isin(drop_ids)
Xtr_all, ytr = X_all_m[keep], y_tr[keep]
host_k = host_tr[keep]
folds_k = list(GroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xtr_all, ytr, groups=host_k))

ols_all2 = ols_fit(Xtr_all, ytr)
# (the intercept moves together with the latitude/longitude slopes, so the change is measured on the fitted values)
fv_change = (ols_all2.predict(sm.add_constant(X_all_m, has_constant='add')) - ols_all.fittedvalues).abs()
print(f'Change of the fitted log prices after removal: mean {fv_change.mean():.4f}, max {fv_change.max():.4f}')
diag_rows = [ols_diagnostics(ols_all2, 'OLS all features')]

# Robust (HC3) standard errors, because Breusch-Pagan rejects constant variance (see F.1)
ols_all_hc3 = ols_all2.get_robustcov_results(cov_type='HC3')
se_ratio = pd.Series(ols_all_hc3.bse / ols_all2.bse, index=ols_all2.params.index)
print(f'HC3 / classical standard error: median {se_ratio.median():.2f}, max {se_ratio.max():.2f}')




# F.3 OLS with the selected features (E.3) and principal-component regression (E.4)
Xtr_sel = design(feat_tr, SELECTED)[keep]
ols_sel = ols_fit(Xtr_sel, ytr)
diag_rows.append(ols_diagnostics(ols_sel, 'OLS selected features'))

# PCR: number of components chosen by grouped CV (scaler and PCA refitted inside every fold)
def cv_rmse_model(model, X, y=ytr, folds=folds_k):
    return -cross_val_score(model, X, y, cv=folds, scoring='neg_root_mean_squared_error').mean()

pcr_grid = [5, 10, 20, 40, 60, 80, 100, 120, Xtr_all.shape[1]]
pcr_cv = pd.Series({k: cv_rmse_model(make_pipeline(StandardScaler(), PCA(n_components=k, random_state=SEED), LinearRegression()),
                                     Xtr_all.to_numpy()) for k in pcr_grid}, name='CV RMSE')
# The CV minimum is at all components (= plain OLS, no reduction). Rule for a real reduction: the smallest k for which
# doubling the number of components lowers the CV RMSE by less than 1%.
K_PCR = next(k for k in pcr_grid[:-1] if (2 * k in pcr_cv.index) and (1 - pcr_cv[2 * k] / pcr_cv[k]) < 0.01)
print(f'CV minimum at {int(pcr_cv.idxmin())} components; chosen by the doubling rule: {K_PCR} components '
      f'(CV RMSE {pcr_cv[K_PCR]:.4f} vs {pcr_cv.min():.4f})')
print('PCR: grouped CV RMSE by number of components'); display(pcr_cv.round(4).to_frame().T)
pcr_scaler = StandardScaler().fit(Xtr_all)
pcr_pca = PCA(n_components=K_PCR, random_state=SEED).fit(pcr_scaler.transform(Xtr_all))
Ptr = pd.DataFrame(pcr_pca.transform(pcr_scaler.transform(Xtr_all)), index=Xtr_all.index,
                   columns=[f'PC{i + 1}' for i in range(K_PCR)])
ols_pcr = ols_fit(Ptr, ytr)
diag_rows.append(ols_diagnostics(ols_pcr, f'OLS on {K_PCR} principal components'))
diag_tab = pd.DataFrame(diag_rows).set_index('Model')
display(diag_tab.round(3))




# F.4 Diagnostic plots of the selected-feature OLS  -> Figure 18
fit_, res_ = ols_sel.fittedvalues, ols_sel.resid
infl_sel = ols_sel.get_influence()
cooks_sel = infl_sel.cooks_distance[0]
fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.4))
ax = axes[0]
ax.hexbin(fit_, res_, gridsize=40, cmap=SEQUENTIAL, mincnt=1, bins='log', linewidths=0)
med_ = res_.groupby(pd.qcut(fit_, 20), observed=True).median()
ax.plot([iv.mid for iv in med_.index], med_.values, color=INK, linewidth=1.3)
ax.axhline(0, color=MUTED, linewidth=.8)
ax.set_xlabel('Fitted log(price)'); ax.set_ylabel('Residual'); ax.set_title('Residuals vs fitted')
ax = axes[1]
smp = np.random.default_rng(SEED).choice(len(res_), 5000, replace=False)
(osm, osr), (slope, icpt, _) = stats.probplot(res_.to_numpy()[smp], dist='norm')
ax.scatter(osm, osr, s=3, color=BLUE, alpha=.35, linewidths=0)
ax.plot(osm, slope * osm + icpt, color=INK, linewidth=1)
ax.set_xlabel('Normal quantiles'); ax.set_ylabel('Residual quantiles'); ax.set_title('Normal Q-Q of residuals')
ax = axes[2]
ax.scatter(np.arange(len(cooks_sel)), cooks_sel, s=2, color=BLUE, linewidths=0)
ax.axhline(4 / len(cooks_sel), color=INK, linewidth=.8)
ax.text(len(cooks_sel) * .02, 4 / len(cooks_sel), ' 4/n', fontsize=7, va='bottom')
ax.set_yscale('log'); ax.set_xlabel('Training listing'); ax.set_ylabel("Cook's distance (log axis)")
ax.set_title("Influence (Cook's distance)")
fig.tight_layout(w_pad=0.8)
fig.savefig(FIG / 'fig_ols_diagnostics.png')
plt.show()
print(f"Selected OLS: Cook's D > 4/n for {(cooks_sel > 4 / len(cooks_sel)).mean():.1%} of the listings, max {cooks_sel.max():.4f}")




# F.5 Ridge, Lasso and Elastic Net on all standardised features, penalties tuned by grouped 5-fold CV
from sklearn.linear_model import RidgeCV, ElasticNetCV, Ridge, ElasticNet
t0 = time.time()
Ztr = StandardScaler().fit(Xtr_all)
Ztr_all = Ztr.transform(Xtr_all)
ridge_cv = RidgeCV(alphas=np.logspace(-2, 4, 40), cv=folds_k, scoring='neg_root_mean_squared_error').fit(Ztr_all, ytr)
lasso_f = LassoCV(alphas=60, cv=folds_k, random_state=SEED, n_jobs=-1, max_iter=5000).fit(Ztr_all, ytr)
enet_f = ElasticNetCV(l1_ratio=[.1, .3, .5, .7, .9, .95], alphas=40, cv=folds_k, random_state=SEED, n_jobs=-1,
                      max_iter=5000).fit(Ztr_all, ytr)
print(f'tuning done in {time.time() - t0:.0f} s')
reg_models = {
    'Ridge':       make_pipeline(StandardScaler(), Ridge(alpha=ridge_cv.alpha_)),
    'Lasso':       make_pipeline(StandardScaler(), Lasso(alpha=lasso_f.alpha_, max_iter=5000)),
    'Elastic Net': make_pipeline(StandardScaler(), ElasticNet(alpha=enet_f.alpha_, l1_ratio=enet_f.l1_ratio_, max_iter=5000)),
}
tune_tab = pd.DataFrame({
    'Penalty α': [ridge_cv.alpha_, lasso_f.alpha_, enet_f.alpha_],
    'l1_ratio': [0, 1, enet_f.l1_ratio_],
    'Non-zero coefficients': [Xtr_all.shape[1], int((lasso_f.coef_ != 0).sum()), int((enet_f.coef_ != 0).sum())],
}, index=list(reg_models))

# grouped CV RMSE of every model (same folds) -> model choice before the test set is touched
cv_tab = pd.Series({
    'OLS all features':      cv_rmse_model(LinearRegression(), Xtr_all.to_numpy()),
    'OLS selected features': cv_rmse_model(LinearRegression(), Xtr_sel.to_numpy()),
    f'OLS on {K_PCR} PCs':   pcr_cv[K_PCR],
    **{k: cv_rmse_model(m, Xtr_all.to_numpy()) for k, m in reg_models.items()},
}, name='Grouped 5-fold CV RMSE of log(price)')
display(tune_tab.round(5))
display(cv_tab.round(4).to_frame())




# F.6 Sensitivity to the imputation: multiple imputation (m = 5) + Rubin's rules for the selected-feature OLS
# Each imputation re-runs RF + PMM on the training data with another seed; coefficients are pooled:
# Qbar = mean estimate, W = mean within-imputation variance (HC3), B = between-imputation variance,
# T = W + (1 + 1/m) B; fraction of missing information ~ (1 + 1/m) B / T.
def finish_features(f):
    f = f.copy()
    f['log_days_since_review'] = f['log_days_since_review'].fillna(med_days)
    f['neighbourhood_g'] = np.where(f['neighbourhood'].isin(keep_hoods), f['neighbourhood'], 'Other ' + f['borough'])
    f['entire_x_log_host'] = (f['room_type'] == 'Entire home/apt') * f['log_host_listings']
    f['shared_x_log_host'] = (f['room_type'] == 'Shared room') * f['log_host_listings']
    return f

M_IMP = 5
t0 = time.time()
est, var = [], []
cols_sel = Xtr_sel.columns
for j in range(M_IMP):
    tr_j, _ = rf_pmm_train_test(df_miss.loc[train_ids], df_miss.loc[test_ids].iloc[:50], seed=SEED + 100 + j)
    f_j = finish_features(make_features(tr_j))
    X_j = design(f_j, SELECTED, ref_cols=cols_sel)[keep]
    fit_j = ols_fit(X_j, ytr).get_robustcov_results(cov_type='HC3')
    est.append(pd.Series(fit_j.params, index=['const', *cols_sel])); var.append(pd.Series(fit_j.bse ** 2, index=['const', *cols_sel]))
est, var = pd.concat(est, axis=1), pd.concat(var, axis=1)
Qbar, W, B = est.mean(axis=1), var.mean(axis=1), est.var(axis=1, ddof=1)
T = W + (1 + 1 / M_IMP) * B
single = ols_sel.get_robustcov_results(cov_type='HC3')
mi_tab = pd.DataFrame({'Single imputation': pd.Series(single.params, index=['const', *cols_sel]),
                       'MI pooled (m = 5)': Qbar, 'Pooled SE': np.sqrt(T),
                       'Fraction of missing info': (1 + 1 / M_IMP) * B / T})
print(f'{M_IMP} imputations in {time.time() - t0:.0f} s')
num_terms = [c for c in cols_sel if not c.startswith('neighbourhood_g=')]
display(mi_tab.loc[num_terms].round(4))


# **F. Findings**
# * **Response.** Box–Cox gives λ = −0.25 (95% CI −0.26 to −0.24), close to the log (λ = 0) but not equal to it.
#   The log is kept: it removes most of the skewness (19.6 → 0.63) and gives coefficients that read as % price
#   effects; the remaining right skew of the residuals is reported as a limitation.
# * **Assumptions of OLS.** Linearity holds on average (the median residual is flat around 0 over the fitted values,
#   Figure 18). The residuals are not normal (skewness 1.26, excess kurtosis 6.2, heavy right tail in the Q-Q plot) and
#   the variance is not constant (Breusch–Pagan p < 0.001). With 38,859 training listings the coefficient estimates
#   are still approximately normal (central limit theorem), and **HC3 heteroscedasticity-robust standard errors** are
#   used for all inference (they are 19% larger than the classical ones on median). Multicollinearity is limited to
#   location (VIF: latitude 36, distance 27, longitude 27) and host size (15); the selected model contains only
#   distance and neighbourhood, and the penalised models handle the rest. Independence: listings of one host are kept
#   in one fold / one set.
# * **Influence.** 5% of the listings exceed Cook's D = 4/n, but the largest Cook's D is 0.006, so no single listing
#   dominates the fit. The six flagged prices (USD 9,999–10,000) are outliers (studentized residuals 8.6–12.0) and
#   influential (Cook's D ranks 22–94); following the rule of B.5 they are removed from the training data only.
# * **Models (grouped CV RMSE of log price).** OLS all features 0.4433, selected 0.4452, PCR 0.4831, Ridge 0.4430,
#   Lasso 0.4431, Elastic Net 0.4430. With 38,859 rows and 138 columns the penalties barely shrink the fit
#   (Lasso keeps 133 columns), so regularisation adds little over OLS here. PCR needs all components to match OLS;
#   with 20 components (doubling rule) it loses 9% accuracy.
# * **Imputation sensitivity.** Pooling five RF + PMM imputations with Rubin's rules gives the same coefficients as
#   the single imputation (largest change 0.003 for monthly rental); the fraction of missing information is at most
#   0.11, so the single imputed data set is adequate.

# ## G. Model Evaluation & Conclusion
# All models are fitted on the training set (without the removed flagged prices) and evaluated **once** on the
# untouched test set (10,005 listings of other hosts). Metrics on the model scale (log price: RMSE, MAE, R²) and in
# US dollars. Predictions in USD use Duan's smearing estimate, exp(prediction) × mean(exp(training residual)),
# because exp of a mean log price underestimates the mean price.



# G.1 Test-set performance of all models
Xte_all = design(feat_te, ALL_MODEL, ref_cols=Xtr_all.columns)
Xte_sel = design(feat_te, SELECTED, ref_cols=Xtr_sel.columns)
y_te = feat_te['log_price']; price_te = np.exp(y_te)

models_g = {
    'OLS all features':      (LinearRegression(), Xtr_all, Xte_all),
    'OLS selected features': (LinearRegression(), Xtr_sel, Xte_sel),
    f'OLS on {K_PCR} PCs':   (make_pipeline(StandardScaler(), PCA(n_components=K_PCR, random_state=SEED), LinearRegression()), Xtr_all, Xte_all),
    **{k: (m, Xtr_all, Xte_all) for k, m in reg_models.items()},
}
cv_g = {'OLS all features': cv_tab['OLS all features'], 'OLS selected features': cv_tab['OLS selected features'],
        f'OLS on {K_PCR} PCs': pcr_cv[K_PCR], **{k: cv_tab[k] for k in reg_models}}
rows, preds = [], {}
for name, (m, Xa, Xb) in models_g.items():
    m.fit(Xa.to_numpy(), ytr)
    p_tr, p_te = m.predict(Xa.to_numpy()), m.predict(Xb.to_numpy())
    smear = np.mean(np.exp(ytr - p_tr))
    usd = np.exp(p_te) * smear
    preds[name] = p_te
    n_coef = int(np.sum(np.abs(m[-1].coef_ if hasattr(m, 'steps') else m.coef_) > 0))
    rows.append({'Model': name, 'Coefficients ≠ 0': n_coef, 'CV RMSE (train)': cv_g[name],
                 'Test RMSE (log)': np.sqrt(np.mean((y_te - p_te) ** 2)), 'Test MAE (log)': np.mean(np.abs(y_te - p_te)),
                 'Test R² (log)': 1 - np.sum((y_te - p_te) ** 2) / np.sum((y_te - y_te.mean()) ** 2),
                 'Test MAE (USD)': np.mean(np.abs(price_te - usd)), 'Test median AE (USD)': np.median(np.abs(price_te - usd)),
                 'Test RMSE (USD)': np.sqrt(np.mean((price_te - usd) ** 2))})
perf = pd.DataFrame(rows).set_index('Model')
display(perf.round(4))




# G.2 Coefficients of the selected-feature OLS (HC3 standard errors) as % price effects, compared with EDA / part D
sel_hc3 = ols_sel.get_robustcov_results(cov_type='HC3')
coef_tab = pd.DataFrame({'b': sel_hc3.params, 'SE (HC3)': sel_hc3.bse, 'p': sel_hc3.pvalues},
                        index=['const', *Xtr_sel.columns])
ci = sel_hc3.conf_int()
coef_tab['Effect (%)'] = (np.exp(coef_tab['b']) - 1) * 100
coef_tab['95% CI low (%)'] = (np.exp(ci[:, 0]) - 1) * 100
coef_tab['95% CI high (%)'] = (np.exp(ci[:, 1]) - 1) * 100
coef_tab['p'] = coef_tab['p'].map(fmt_p)
# The shared-room dummy alone is the effect at log(1 + host listings) = 0, i.e. a host with 0 listings, which does not
# exist. The meaningful effect is the combination for a single-listing host: b_shared + log(2) * b_shared_x_host.
names_ = ['const', *Xtr_sel.columns]
L = np.zeros(len(names_))
L[names_.index('room_type=Shared room')] = 1; L[names_.index('shared_x_log_host')] = np.log(2)
b_comb = L @ sel_hc3.params; se_comb = np.sqrt(L @ sel_hc3.cov_params() @ L)
coef_tab.loc['shared_1_listing'] = {'b': b_comb, 'SE (HC3)': se_comb, 'p': fmt_p(2 * stats.norm.sf(abs(b_comb / se_comb))),
                                    'Effect (%)': (np.exp(b_comb) - 1) * 100,
                                    '95% CI low (%)': (np.exp(b_comb - 1.96 * se_comb) - 1) * 100,
                                    '95% CI high (%)': (np.exp(b_comb + 1.96 * se_comb) - 1) * 100}
main_terms = [c for c in coef_tab.index if c not in ('const', 'room_type=Shared room') and not c.startswith('neighbourhood_g=')]
display(coef_tab.loc[main_terms].round(4))
hood_eff = coef_tab.loc[[c for c in coef_tab.index if c.startswith('neighbourhood_g=')], 'Effect (%)']
ref_level = sorted(feat_tr['neighbourhood_g'].unique())[0]
print(f'Neighbourhood effects (vs reference level "{ref_level}"), most expensive and cheapest:')
display(pd.concat([hood_eff.sort_values().tail(5), hood_eff.sort_values().head(5)]).round(1).to_frame())

# Effect of 1 standard deviation for continuous terms (comparable sizes)
sd_eff = pd.Series({c: (np.exp(coef_tab.loc[c, 'b'] * Xtr_sel[c].std()) - 1) * 100
                    for c in ['log_dist_center', 'log_min_nights', 'availability_365', 'title_bedrooms']}, name='Effect of +1 SD (%)')
display(sd_eff.round(1).to_frame())




# G.3 Coefficient plot and test-set predictions  -> Figure 19
NICE_T = {'room_type=Private room': 'Private room (vs entire)', 'shared_1_listing': 'Shared room, 1-listing host (vs entire)',
          'kw_luxury': 'Title: luxury', 'kw_loft': 'Title: loft', 'kw_small': 'Title: small/cozy', 'kw_studio': 'Title: studio',
          'has_reviews': 'Has reviews', 'monthly_rental': 'Monthly rental (30+ nights)',
          'shared_x_log_host': 'Shared room × log host listings', 'title_bedrooms': 'Bedrooms in title (+1)',
          'log_dist_center': 'log distance to centre (+1)', 'log_min_nights': 'log minimum nights (+1)',
          'availability_365': 'Availability (+100 days)'}
ct = coef_tab.loc[main_terms].copy()
for c_ in ['Effect (%)', '95% CI low (%)', '95% CI high (%)']:
    ct.loc['availability_365', c_] = ((1 + ct.loc['availability_365', c_] / 100) ** 100 - 1) * 100   # per 100 days
ct = ct.sort_values('Effect (%)')
fig, axes = plt.subplots(1, 2, figsize=(FULL, 3.0), gridspec_kw={'width_ratios': [1.25, 1]})
ax = axes[0]
yy = np.arange(len(ct))
ax.errorbar(ct['Effect (%)'], yy, xerr=[ct['Effect (%)'] - ct['95% CI low (%)'], ct['95% CI high (%)'] - ct['Effect (%)']],
            fmt='o', color=BLUE, markersize=4, elinewidth=1, capsize=2)
ax.axvline(0, color=INK, linewidth=.8)
ax.set_yticks(yy); ax.set_yticklabels([NICE_T.get(i, i) for i in ct.index]); ax.grid(axis='y', visible=False)
ax.set_xlabel('Effect on price (%), 95% CI (HC3)'); ax.set_title('Selected-feature OLS: price effects')
ax = axes[1]
best = perf['Test RMSE (log)'].idxmin()
ax.hexbin(preds['OLS selected features'], y_te, gridsize=40, cmap=SEQUENTIAL, mincnt=1, bins='log', linewidths=0)
lim = [np.log(10), np.log(3000)]
ax.plot(lim, lim, color=INK, linewidth=1)
ax.set_xlim(lim); ax.set_ylim(np.log(10), np.log(10000))
ax.set_xticks(np.log([10, 30, 100, 300, 1000, 3000])); ax.set_xticklabels(['$10', '$30', '$100', '$300', '$1k', '$3k'])
ax.set_yticks(np.log(USD_TICKS)); ax.set_yticklabels(USD_LAB)
r2_sel = perf.loc['OLS selected features', 'Test R² (log)']
ax.set_xlabel('Predicted price (log axis)'); ax.set_ylabel('Actual price (log axis)')
ax.set_title(f'Test set, selected OLS (R² = {r2_sel:.2f})')
fig.tight_layout(w_pad=1)
fig.savefig(FIG / 'fig_coefficients_test.png')
plt.show()
print('Best test RMSE (log):', best)


# **G. Comparison and interpretation**
# * **Performance.** On the test set all OLS-type models perform almost the same: RMSE of log price 0.457 (all
#   features, Lasso, Ridge, Elastic Net) and 0.459 (selected features), R² 0.57, median absolute error about USD 32
#   and mean absolute error USD 62. PCR with 20 components is clearly worse (R² 0.49). The test error is close to the
#   CV error (0.457 vs 0.443), so the grouped CV gave an honest estimate. The **selected-feature OLS** reaches the same
#   accuracy with 13 interpretable groups and is chosen as the final model; Lasso is marginally best numerically.
# * **Coefficients agree with the EDA and part D.** Holding location fixed, a private room costs 51% less than an
#   entire home (raw medians: −56%) and a shared room of a single-listing host 58% less (56–61%), falling further with host size (shared × host
#   listings −26% per log unit; Q4: ρ = −0.41 within shared rooms). Each +1 in log distance to Times Square lowers the
#   price by 19% (+1 SD: −15%; EDA ρ = −0.46). Tribeca, NoHo and SoHo are the most expensive neighbourhoods (+81% to
#   +138% vs the reference Allerton), as on the price map. Title words act as in Figure 14: *luxury* +30%,
#   *loft* +18%, each stated bedroom +9%, *studio* −20%, *small/cozy* −10%.
# * **One sign differs from the raw correlation.** Minimum nights is positively correlated with price in the EDA
#   (ρ = +0.10) but has a negative effect in the model (−5.5% per log unit; monthly rentals −12%). The raw
#   correlation reflects that long stays are more common for entire homes in Manhattan; for the same listing type and
#   place, longer required stays come with lower nightly prices (monthly discounts). Listings with reviews are 14%
#   cheaper, in line with the weak negative ρ of reviews: cheaper listings are booked and reviewed more often.
# * **Assumptions:** see F — linear mean structure adequate, non-normal heavy-tailed and heteroscedastic residuals
#   handled with HC3 standard errors and a large sample; ~43% of the variance of log price stays unexplained
#   (size of the flat, amenities and photos are not in the data).
