# Module-4-Assignment-Business-Analytics-Model
airtel-kenya-project/

#Step 1: Review and clean your data to make it ready for analysis.

#Importing Libraries 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
# Loading the dataset 
df = pd.read_csv('airtel_kenya_customer_data_raw.csv')
print(df.head())
     customer_id  tenure_in_days  account_age_days   primary_plan  \
0  AIRTEL_000001             890               199  UnlimitedLite   
1  AIRTEL_000002            1074               187    SuperMinute   
2  AIRTEL_000003             151               354        DataMax   
3  AIRTEL_000004             496               347       Standard   
4  AIRTEL_000005             360               231       Standard   

   days_since_last_recharge  total_recharges_90d  avg_recharge_amount_kes  \
0                        26                    8                       98   
1                        11                    4                      145   
2                        14                   11                      126   
3                        21                    6                       23   
4                        16                    7                       63   

   total_call_minutes_30d  total_sms_30d  total_data_mb_30d usage_trend  \
0                     314              9              279.0      steady   
1                     249             12             3909.0      steady   
2                      26             15             1666.0      steady   
3                     456             18             2027.0  increasing   
4                     182             15             1265.0   declining   

   is_airtel_money_user  amt_transactions_30d  amt_balance_kes  \
0                     1                     6              165   
1                     0                     0                0   
2                     0                     0                0   
3                     0                     0                0   
4                     0                     0                0   

   num_customer_care_calls_90d  churn_label  
0                            0            0  
1                            1            0  
2                            1            0  
3                            1            0  
4                            1            0  
# Data structure

print(df.info())
print(df.describe())
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 50000 entries, 0 to 49999
Data columns (total 16 columns):
 #   Column                       Non-Null Count  Dtype  
---  ------                       --------------  -----  
 0   customer_id                  50000 non-null  object 
 1   tenure_in_days               50000 non-null  int64  
 2   account_age_days             50000 non-null  int64  
 3   primary_plan                 49000 non-null  object 
 4   days_since_last_recharge     50000 non-null  int64  
 5   total_recharges_90d          50000 non-null  int64  
 6   avg_recharge_amount_kes      50000 non-null  int64  
 7   total_call_minutes_30d       50000 non-null  int64  
 8   total_sms_30d                50000 non-null  int64  
 9   total_data_mb_30d            47500 non-null  float64
 10  usage_trend                  50000 non-null  object 
 11  is_airtel_money_user         50000 non-null  int64  
 12  amt_transactions_30d         50000 non-null  int64  
 13  amt_balance_kes              50000 non-null  int64  
 14  num_customer_care_calls_90d  50000 non-null  int64  
 15  churn_label                  50000 non-null  int64  
dtypes: float64(1), int64(12), object(3)
memory usage: 6.1+ MB
None
       tenure_in_days  account_age_days  days_since_last_recharge  \
count    50000.000000      50000.000000               50000.00000   
mean       562.963720        186.661140                  18.55112   
std        307.369857        102.151753                  15.84978   
min         30.000000         10.000000                   1.00000   
25%        296.000000         99.000000                   8.00000   
50%        564.000000        186.000000                  16.00000   
75%        830.000000        274.250000                  24.00000   
max       1094.000000        364.000000                  89.00000   

       total_recharges_90d  avg_recharge_amount_kes  total_call_minutes_30d  \
count         50000.000000             50000.000000            50000.000000   
mean              8.002740                96.723260             1209.442080   
std               2.826852                42.676071             9929.684422   
min               0.000000                -1.000000                0.000000   
25%               6.000000                69.000000              108.000000   
50%               8.000000                98.000000              203.000000   
75%              10.000000               126.000000              304.000000   
max              26.000000               266.000000            99999.000000   

       total_sms_30d  total_data_mb_30d  is_airtel_money_user  \
count   50000.000000       47500.000000          50000.000000   
mean       14.981000        1618.446042              0.650320   
std         3.867177        1028.296761              0.476874   
min         1.000000           0.000000              0.000000   
25%        12.000000         792.000000              0.000000   
50%        15.000000        1510.000000              1.000000   
75%        17.000000        2310.000000              1.000000   
max        33.000000        6287.000000              1.000000   

       amt_transactions_30d  amt_balance_kes  num_customer_care_calls_90d  \
count          50000.000000     50000.000000                 50000.000000   
mean               3.253100       331.641120                     0.799420   
std                2.991892       331.710126                     0.897465   
min                0.000000         0.000000                     0.000000   
25%                0.000000         0.000000                     0.000000   
50%                3.000000       281.000000                     1.000000   
75%                6.000000       586.000000                     1.000000   
max               16.000000      1694.000000                     6.000000   

        churn_label  
count  50000.000000  
mean       0.134700  
std        0.341406  
min        0.000000  
25%        0.000000  
50%        0.000000  
75%        0.000000  
max        1.000000  
print(f"\nColumn names: {list(df.columns)}")
Column names: ['customer_id', 'tenure_in_days', 'account_age_days', 'primary_plan', 'days_since_last_recharge', 'total_recharges_90d', 'avg_recharge_amount_kes', 'total_call_minutes_30d', 'total_sms_30d', 'total_data_mb_30d', 'usage_trend', 'is_airtel_money_user', 'amt_transactions_30d', 'amt_balance_kes', 'num_customer_care_calls_90d', 'churn_label']
# Checking for misssing values 
missing_values = df.isnull().sum()
print("Missing values in each column:")
print(missing_values)
Missing values in each column:
customer_id                       0
tenure_in_days                    0
account_age_days                  0
primary_plan                   1000
days_since_last_recharge          0
total_recharges_90d               0
avg_recharge_amount_kes           0
total_call_minutes_30d            0
total_sms_30d                     0
total_data_mb_30d              2500
usage_trend                       0
is_airtel_money_user              0
amt_transactions_30d              0
amt_balance_kes                   0
num_customer_care_calls_90d       0
churn_label                       0
dtype: int64
plt.figure(figsize=(10, 6))
missing_values[missing_values > 0].plot(kind='bar')
plt.title('Missing Values by Column')
plt.ylabel('Number of Missing Values')
plt.show()

#Handiling missing values 
df_clean = df.copy()

for column in df_clean.columns:
    if df_clean[column].isnull().sum() > 0:
        if df_clean[column].dtype in ['int64', 'float64']:
            # Fill numeric columns with median
            median_value = df_clean[column].median()
            df_clean[column].fillna(median_value, inplace=True)
            print(f"✅ Filled missing values in {column} with median: {median_value}")
        else:
            # Fill text columns with 'Unknown'
            df_clean[column].fillna('Unknown', inplace=True)
            print(f"✅ Filled missing values in {column} with 'Unknown'")

# Verify no more missing values
print(f"\n✅ Remaining missing values: {df_clean.isnull().sum().sum()}")
✅ Filled missing values in primary_plan with 'Unknown'
✅ Filled missing values in total_data_mb_30d with median: 1510.0

✅ Remaining missing values: 0
#Check for duplicates 

# Cell 6: Check for Duplicates
print("🔍 Step 5: Checking for duplicate rows...")

# Check for duplicate rows
duplicate_rows = df_clean.duplicated().sum()
print(f"Number of duplicate rows: {duplicate_rows}")

# Check for duplicate customer IDs
if 'customer_id' in df_clean.columns:
    duplicate_ids = df_clean['customer_id'].duplicated().sum()
    print(f"Number of duplicate customer IDs: {duplicate_ids}")

# Remove duplicates if any
if duplicate_rows > 0:
    df_clean = df_clean.drop_duplicates()
    print(f"✅ Removed {duplicate_rows} duplicate rows")
else:
    print("✅ No duplicate rows found")
🔍 Step 5: Checking for duplicate rows...
Number of duplicate rows: 0
Number of duplicate customer IDs: 0
✅ No duplicate rows found
# Cell 7: Fix Data Types
print("📊 Step 6: Fixing data types...")

# Check current data types
print("Current data types:")
print(df_clean.dtypes)

# Convert appropriate columns to categorical to save memory
categorical_columns = []

for column in df_clean.columns:
    # If column has text and less than 50 unique values, make it categorical
    if df_clean[column].dtype == 'object' and df_clean[column].nunique() < 50:
        df_clean[column] = df_clean[column].astype('category')
        categorical_columns.append(column)
        print(f"✅ Converted {column} to categorical")

print(f"\nConverted {len(categorical_columns)} columns to categorical")
📊 Step 6: Fixing data types...
Current data types:
customer_id                     object
tenure_in_days                   int64
account_age_days                 int64
primary_plan                    object
days_since_last_recharge         int64
total_recharges_90d              int64
avg_recharge_amount_kes          int64
total_call_minutes_30d           int64
total_sms_30d                    int64
total_data_mb_30d              float64
usage_trend                     object
is_airtel_money_user             int64
amt_transactions_30d             int64
amt_balance_kes                  int64
num_customer_care_calls_90d      int64
churn_label                      int64
dtype: object
✅ Converted primary_plan to categorical
✅ Converted usage_trend to categorical

Converted 2 columns to categorical
# Cell 8: Handle Invalid Values
print("🚫 Step 7: Handling invalid values...")

# Check for negative values in numeric columns
numeric_columns = df_clean.select_dtypes(include=[np.number]).columns

print("Checking for negative values...")
for column in numeric_columns:
    negative_count = (df_clean[column] < 0).sum()
    if negative_count > 0:
        print(f"❌ Found {negative_count} negative values in {column}")
        # Replace negative values with 0
        df_clean[column] = df_clean[column].apply(lambda x: 0 if x < 0 else x)
        print(f"✅ Fixed negative values in {column}")

# Check for extreme outliers
print("\nChecking for extreme values...")
for column in numeric_columns:
    Q1 = df_clean[column].quantile(0.25)
    Q3 = df_clean[column].quantile(0.75)
    IQR = Q3 - Q1
    upper_bound = Q3 + 3 * IQR
    
    extreme_count = (df_clean[column] > upper_bound).sum()
    if extreme_count > 0:
        print(f"⚠️ Found {extreme_count} extreme values in {column}")
        # Cap extreme values at upper_bound
        df_clean[column] = np.where(df_clean[column] > upper_bound, upper_bound, df_clean[column])
        print(f"✅ Capped extreme values in {column}")
🚫 Step 7: Handling invalid values...
Checking for negative values...
❌ Found 1500 negative values in avg_recharge_amount_kes
✅ Fixed negative values in avg_recharge_amount_kes

Checking for extreme values...
⚠️ Found 1303 extreme values in days_since_last_recharge
✅ Capped extreme values in days_since_last_recharge
⚠️ Found 1 extreme values in total_recharges_90d
✅ Capped extreme values in total_recharges_90d
⚠️ Found 501 extreme values in total_call_minutes_30d
✅ Capped extreme values in total_call_minutes_30d
⚠️ Found 2 extreme values in total_sms_30d
✅ Capped extreme values in total_sms_30d
⚠️ Found 73 extreme values in num_customer_care_calls_90d
✅ Capped extreme values in num_customer_care_calls_90d
⚠️ Found 6735 extreme values in churn_label
✅ Capped extreme values in churn_label
# Cell 9: Create Simple New Features
print("🎯 Step 8: Creating simple new features...")

# Example: Create a simple engagement score
if all(col in df_clean.columns for col in ['total_call_minutes_30d', 'total_data_mb_30d', 'total_sms_30d']):
    # Normalize each feature to 0-1 scale
    call_normalized = df_clean['total_call_minutes_30d'] / df_clean['total_call_minutes_30d'].max()
    data_normalized = df_clean['total_data_mb_30d'] / df_clean['total_data_mb_30d'].max()
    sms_normalized = df_clean['total_sms_30d'] / df_clean['total_sms_30d'].max()
    
    # Create simple engagement score (average of normalized features)
    df_clean['simple_engagement_score'] = (call_normalized + data_normalized + sms_normalized) / 3
    print("✅ Created simple_engagement_score")

# Example: Create risk flag based on days since last recharge
if 'days_since_last_recharge' in df_clean.columns:
    df_clean['high_risk_flag'] = (df_clean['days_since_last_recharge'] > 30).astype(int)
    print("✅ Created high_risk_flag")

print(f"\nNew dataset shape: {df_clean.shape}")
print(f"New columns added: {[col for col in df_clean.columns if col not in df.columns]}")
🎯 Step 8: Creating simple new features...
✅ Created simple_engagement_score
✅ Created high_risk_flag

New dataset shape: (50000, 18)
New columns added: ['simple_engagement_score', 'high_risk_flag']
# Cell 10: Final Data Quality Check
print("✅ Step 9: Final data quality check...")

print("Final Dataset Summary:")
print(f"• Rows: {df_clean.shape[0]}")
print(f"• Columns: {df_clean.shape[1]}")
print(f"• Missing values: {df_clean.isnull().sum().sum()}")
print(f"• Duplicate rows: {df_clean.duplicated().sum()}")

if 'churn_label' in df_clean.columns:
    churn_rate = df_clean['churn_label'].mean() * 100
    print(f"• Churn rate: {churn_rate:.1f}%")

print("\nFirst 5 rows of cleaned data:")
print(df_clean.head())
✅ Step 9: Final data quality check...
Final Dataset Summary:
• Rows: 50000
• Columns: 18
• Missing values: 0
• Duplicate rows: 0
• Churn rate: 0.0%

First 5 rows of cleaned data:
     customer_id  tenure_in_days  account_age_days   primary_plan  \
0  AIRTEL_000001             890               199  UnlimitedLite   
1  AIRTEL_000002            1074               187    SuperMinute   
2  AIRTEL_000003             151               354        DataMax   
3  AIRTEL_000004             496               347       Standard   
4  AIRTEL_000005             360               231       Standard   

   days_since_last_recharge  total_recharges_90d  avg_recharge_amount_kes  \
0                      26.0                  8.0                       98   
1                      11.0                  4.0                      145   
2                      14.0                 11.0                      126   
3                      21.0                  6.0                       23   
4                      16.0                  7.0                       63   

   total_call_minutes_30d  total_sms_30d  total_data_mb_30d usage_trend  \
0                   314.0            9.0              279.0      steady   
1                   249.0           12.0             3909.0      steady   
2                    26.0           15.0             1666.0      steady   
3                   456.0           18.0             2027.0  increasing   
4                   182.0           15.0             1265.0   declining   

   is_airtel_money_user  amt_transactions_30d  amt_balance_kes  \
0                     1                     6              165   
1                     0                     0                0   
2                     0                     0                0   
3                     0                     0                0   
4                     0                     0                0   

   num_customer_care_calls_90d  churn_label  simple_engagement_score  \
0                          0.0          0.0                 0.225882   
1                          1.0          0.0                 0.425302   
2                          1.0          0.0                 0.254296   
3                          1.0          0.0                 0.465374   
4                          1.0          0.0                 0.291332   

   high_risk_flag  
0               0  
1               0  
2               0  
3               0  
4               0  
# Cell 11: Save Cleaned Data
print("💾 Step 10: Saving cleaned data...")

# Save the cleaned dataset
df_clean.to_csv('airtel_kenya_data_cleaned.csv', index=False)
print("✅ Cleaned data saved as 'airtel_kenya_data_cleaned.csv'")

# Also save a simple version for modeling
modeling_columns = []
for col in df_clean.columns:
    if df_clean[col].dtype in ['int64', 'float64']:  # Only numeric columns for simple modeling
        modeling_columns.append(col)

if modeling_columns:
    df_modeling = df_clean[modeling_columns]
    df_modeling.to_csv('airtel_kenya_data_for_modeling.csv', index=False)
    print("✅ Modeling data saved as 'airtel_kenya_data_for_modeling.csv'")
💾 Step 10: Saving cleaned data...
✅ Cleaned data saved as 'airtel_kenya_data_cleaned.csv'
✅ Modeling data saved as 'airtel_kenya_data_for_modeling.csv'

# Import Basic Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("✅ All libraries imported successfully!")
✅ All libraries imported successfully!
# Load the dataset 
df = pd.read_csv('airtel_kenya_data_for_modeling.csv')

print(f"✅ Data loaded successfully!")
print(f"Dataset has {df.shape[0]} rows and {df.shape[1]} columns")

# To show first few rows
print("\nFirst look at the data:")
print(df.head())

# Checking for the target variable
if 'churn_label' in df.columns:
    print(f"\n✅ Target variable 'churn_label' found!")
    print(f"Churn distribution: {df['churn_label'].value_counts().to_dict()}")
else:
    print("❌ Target variable 'churn_label' not found!")
📁 Step 1: Loading the cleaned data...
✅ Data loaded successfully!
Dataset has 50000 rows and 14 columns

First look at the data:
   tenure_in_days  account_age_days  days_since_last_recharge  \
0             890               199                      26.0   
1            1074               187                      11.0   
2             151               354                      14.0   
3             496               347                      21.0   
4             360               231                      16.0   

   total_recharges_90d  avg_recharge_amount_kes  total_call_minutes_30d  \
0                  8.0                       98                   314.0   
1                  4.0                      145                   249.0   
2                 11.0                      126                    26.0   
3                  6.0                       23                   456.0   
4                  7.0                       63                   182.0   

   total_sms_30d  total_data_mb_30d  is_airtel_money_user  \
0            9.0              279.0                     1   
1           12.0             3909.0                     0   
2           15.0             1666.0                     0   
3           18.0             2027.0                     0   
4           15.0             1265.0                     0   

   amt_transactions_30d  amt_balance_kes  num_customer_care_calls_90d  \
0                     6              165                          0.0   
1                     0                0                          1.0   
2                     0                0                          1.0   
3                     0                0                          1.0   
4                     0                0                          1.0   

   churn_label  simple_engagement_score  
0          0.0                 0.225882  
1          0.0                 0.425302  
2          0.0                 0.254296  
3          0.0                 0.465374  
4          0.0                 0.291332  

✅ Target variable 'churn_label' found!
Churn distribution: {0.0: 50000}
# Basic Data information
print("Dataset Info:")
print(df.info())

print("\nBasic Statistics:")
print(df.describe())

# Check for missing values 
missing_values = df.isnull().sum()
print(f"\nMissing values: {missing_values.sum()}")
if missing_values.sum() > 0:
    print("There are still missing values that need to be handled")
else:
    print("✅ No missing values")
Dataset Info:
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 50000 entries, 0 to 49999
Data columns (total 14 columns):
 #   Column                       Non-Null Count  Dtype  
---  ------                       --------------  -----  
 0   tenure_in_days               50000 non-null  int64  
 1   account_age_days             50000 non-null  int64  
 2   days_since_last_recharge     50000 non-null  float64
 3   total_recharges_90d          50000 non-null  float64
 4   avg_recharge_amount_kes      50000 non-null  int64  
 5   total_call_minutes_30d       50000 non-null  float64
 6   total_sms_30d                50000 non-null  float64
 7   total_data_mb_30d            50000 non-null  float64
 8   is_airtel_money_user         50000 non-null  int64  
 9   amt_transactions_30d         50000 non-null  int64  
 10  amt_balance_kes              50000 non-null  int64  
 11  num_customer_care_calls_90d  50000 non-null  float64
 12  churn_label                  50000 non-null  float64
 13  simple_engagement_score      50000 non-null  float64
dtypes: float64(8), int64(6)
memory usage: 5.3 MB
None

Basic Statistics:
       tenure_in_days  account_age_days  days_since_last_recharge  \
count    50000.000000      50000.000000              50000.000000   
mean       562.963720        186.661140                 18.316680   
std        307.369857        102.151753                 14.945888   
min         30.000000         10.000000                  1.000000   
25%        296.000000         99.000000                  8.000000   
50%        564.000000        186.000000                 16.000000   
75%        830.000000        274.250000                 24.000000   
max       1094.000000        364.000000                 72.000000   

       total_recharges_90d  avg_recharge_amount_kes  total_call_minutes_30d  \
count         50000.000000             50000.000000            50000.000000   
mean              8.002660                96.753260              218.371900   
std               2.826399                42.607659              147.245847   
min               0.000000                 0.000000                0.000000   
25%               6.000000                69.000000              108.000000   
50%               8.000000                98.000000              203.000000   
75%              10.000000               126.000000              304.000000   
max              22.000000               266.000000              892.000000   

       total_sms_30d  total_data_mb_30d  is_airtel_money_user  \
count   50000.000000       50000.000000          50000.000000   
mean       14.980960        1613.023740              0.650320   
std         3.866996        1002.537828              0.476874   
min         1.000000           0.000000              0.000000   
25%        12.000000         832.000000              0.000000   
50%        15.000000        1510.000000              1.000000   
75%        17.000000        2263.000000              1.000000   
max        32.000000        6287.000000              1.000000   

       amt_transactions_30d  amt_balance_kes  num_customer_care_calls_90d  \
count          50000.000000     50000.000000                 50000.000000   
mean               3.253100       331.641120                     0.797800   
std                2.991892       331.710126                     0.890579   
min                0.000000         0.000000                     0.000000   
25%                0.000000         0.000000                     0.000000   
50%                3.000000       281.000000                     1.000000   
75%                6.000000       586.000000                     1.000000   
max               16.000000      1694.000000                     4.000000   

       churn_label  simple_engagement_score  
count      50000.0             50000.000000  
mean           0.0                 0.323177  
std            0.0                 0.086541  
min            0.0                 0.054389  
25%            0.0                 0.262151  
50%            0.0                 0.317759  
75%            0.0                 0.377026  
max            0.0                 0.882229  

Missing values: 0
✅ No missing values
# Data Visualization

plt.style.use('default')

# Plot 1: Churn distribution
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
df['churn_label'].value_counts().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Churn vs Non-Churn Customers')
plt.xlabel('Churn Label (0=No, 1=Yes)')
plt.ylabel('Number of Customers')

# Plot 2: Correlation with churn 
plt.subplot(1, 3, 2)

important_features = []
for feature in ['days_since_last_recharge', 'total_call_minutes_30d', 'engagement_score', 'avg_recharge_amount_kes']:
    if feature in df.columns:
        important_features.append(feature)

if important_features:
    # Calculating correlation with churn
    correlations = df[important_features + ['churn_label']].corr()['churn_label'].drop('churn_label')
    correlations.plot(kind='bar', color='lightgreen')
    plt.title('Feature Correlation with Churn')
    plt.xticks(rotation=45)

# Plot 3: Feature distributions
plt.subplot(1, 3, 3)
if 'days_since_last_recharge' in df.columns:
    plt.hist(df['days_since_last_recharge'], bins=30, alpha=0.7, color='orange')
    plt.title('Days Since Last Recharge')
    plt.xlabel('Days')
    plt.ylabel('Frequency')

plt.tight_layout()
plt.show()

# Data Preparation for Modeling 


# Step 4.1: Separate features (X) and target (y)
if 'churn_label' in df.columns:
    # Remove columns that shouldn't be used as features
    columns_to_drop = ['customer_id', 'churn_label']  # Remove ID and target
    features_to_use = [col for col in df.columns if col not in columns_to_drop]
    
    X = df[features_to_use]  # Features
    y = df['churn_label']    # Target variable
    
    print(f"✅ Features prepared: {len(features_to_use)} columns")
    print(f"Features used: {features_to_use}")
    print(f"Target variable: churn_label")
else:
    print("❌ Cannot proceed - target variable 'churn_label' not found")
    X, y = None, None

# Step 4.2: Split data into training and testing sets
if X is not None:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2,      # 20% for testing, 80% for training
        random_state=42,    # For reproducible results
        stratify=y          # Keep same churn ratio in both sets
    )
    
    print(f"✅ Data split successfully!")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    print(f"Training churn rate: {y_train.mean():.2%}")
    print(f"Testing churn rate: {y_test.mean():.2%}")
🛠️ Step 4: Preparing data for modeling...
✅ Features prepared: 13 columns
Features used: ['tenure_in_days', 'account_age_days', 'days_since_last_recharge', 'total_recharges_90d', 'avg_recharge_amount_kes', 'total_call_minutes_30d', 'total_sms_30d', 'total_data_mb_30d', 'is_airtel_money_user', 'amt_transactions_30d', 'amt_balance_kes', 'num_customer_care_calls_90d', 'simple_engagement_score']
Target variable: churn_label
✅ Data split successfully!
Training set: 40000 samples
Testing set: 10000 samples
Training churn rate: 0.00%
Testing churn rate: 0.00%
# Cell 6: Building  a Simple Model
print("🤖 Step 5: Building our first machine learning model...")

# We'll use Random Forest - it's good for beginners because:
# 1. It works well out of the box
# 2. It handles different types of features well
# 3. It's less likely to overfit than single decision trees

if X_train is not None:
    # Create the model
    model = RandomForestClassifier(
        n_estimators=100,    # Number of trees in the forest
        random_state=42,     # For reproducible results
        max_depth=10         # Limit tree depth to prevent overfitting
    )
    
    # Train the model
    print("Training the model...")
    model.fit(X_train, y_train)
    print("✅ Model trained successfully!")
    
    # Make predictions on training data (to check if learning happened)
    y_train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f"Training accuracy: {train_accuracy:.2%}")
else:
    model = None
    print("❌ Cannot build model - data not prepared properly")
🤖 Step 5: Building our first machine learning model...
Training the model...
✅ Model trained successfully!
Training accuracy: 100.00%
# Testing  the Model


if model is not None:
    # Make predictions on the test set 
    y_pred = model.predict(X_test)
    
    # Calculate accuracy
    test_accuracy = accuracy_score(y_test, y_pred)
    print(f"✅ Test accuracy: {test_accuracy:.2%}")
    
    # Show what the predictions look like
    print(f"\nFirst 10 predictions vs actual:")
    results = pd.DataFrame({
        'Actual': y_test.head(10).values,
        'Predicted': y_pred[:10]
    })
    print(results)
    
    # Count correct and wrong predictions
    correct_predictions = (y_test == y_pred).sum()
    wrong_predictions = (y_test != y_pred).sum()
    print(f"\nCorrect predictions: {correct_predictions} ({correct_predictions/len(y_test):.1%})")
    print(f"Wrong predictions: {wrong_predictions} ({wrong_predictions/len(y_test):.1%})")
🧪 Step 6: Testing the model on unseen data...
✅ Test accuracy: 100.00%

First 10 predictions vs actual:
   Actual  Predicted
0     0.0        0.0
1     0.0        0.0
2     0.0        0.0
3     0.0        0.0
4     0.0        0.0
5     0.0        0.0
6     0.0        0.0
7     0.0        0.0
8     0.0        0.0
9     0.0        0.0

Correct predictions: 10000 (100.0%)
Wrong predictions: 0 (0.0%)
# Evaluating the Model Performance
print("📈 Step 7: Evaluating model performance...")

if model is not None:
    # 1. Confusion Matrix
    print("1. Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    # visualization
    plt.figure(figsize=(15, 5))
    
    plt.subplot(1, 3, 1)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    
    # 2. Classification 
    print("\n2. Classification Report:")
    report = classification_report(y_test, y_pred)
    print(report)
    
    # 3. Feature Importance 
    plt.subplot(1, 3, 2)
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=True)
    
    
    top_features = feature_importance.tail(10)
    plt.barh(top_features['feature'], top_features['importance'])
    plt.title('Top 10 Most Important Features')
    plt.xlabel('Importance')
    
    # 4. Actual vs Predicted comparison
    plt.subplot(1, 3, 3)
    comparison = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred})
    comparison.head(20).plot(kind='bar', alpha=0.7)
    plt.title('Actual vs Predicted (First 20 Samples)')
    plt.xlabel('Sample Index')
    plt.ylabel('Churn (0=No, 1=Yes)')
    plt.legend()
    
    plt.tight_layout()
    plt.show()
    
 
    print("\n3. Top 5 Most Important Features:")
    print(feature_importance.tail(5))
📈 Step 7: Evaluating model performance...
1. Confusion Matrix:
[[10000]]

2. Classification Report:
              precision    recall  f1-score   support

         0.0       1.00      1.00      1.00     10000

    accuracy                           1.00     10000
   macro avg       1.00      1.00      1.00     10000
weighted avg       1.00      1.00      1.00     10000



3. Top 5 Most Important Features:
                        feature  importance
8          is_airtel_money_user         0.0
9          amt_transactions_30d         0.0
10              amt_balance_kes         0.0
11  num_customer_care_calls_90d         0.0
12      simple_engagement_score         0.0
 
 
Exploratory Data Analysis/

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')
# Set up visualization style
plt.style.use('default')
sns.set_palette("husl")
print("✅ Libraries imported successfully!")
✅ Libraries imported successfully!
df = pd.read_csv('airtel_kenya_data_cleaned.csv')
print(f"✅ Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"📊 First look at the data:")
display(df.head())
✅ Data loaded: 50000 rows, 18 columns
📊 First look at the data:
customer_id	tenure_in_days	account_age_days	primary_plan	days_since_last_recharge	total_recharges_90d	avg_recharge_amount_kes	total_call_minutes_30d	total_sms_30d	total_data_mb_30d	usage_trend	is_airtel_money_user	amt_transactions_30d	amt_balance_kes	num_customer_care_calls_90d	churn_label	simple_engagement_score	high_risk_flag
0	AIRTEL_000001	890	199	UnlimitedLite	26.0	8.0	98	314.0	9.0	279.0	steady	1	6	165	0.0	0.0	0.225882	0
1	AIRTEL_000002	1074	187	SuperMinute	11.0	4.0	145	249.0	12.0	3909.0	steady	0	0	0	1.0	0.0	0.425302	0
2	AIRTEL_000003	151	354	DataMax	14.0	11.0	126	26.0	15.0	1666.0	steady	0	0	0	1.0	0.0	0.254296	0
3	AIRTEL_000004	496	347	Standard	21.0	6.0	23	456.0	18.0	2027.0	increasing	0	0	0	1.0	0.0	0.465374	0
4	AIRTEL_000005	360	231	Standard	16.0	7.0	63	182.0	15.0	1265.0	declining	0	0	0	1.0	0.0	0.291332	0
# Basic Statistics
print("📈 STEP 1: DATASET OVERVIEW AND BASIC STATISTICS")
print("=" * 60)

print("🔍 Basic Information:")
print(f"• Total customers: {len(df):,}")
print(f"• Total features: {len(df.columns)}")
print(f"• Churn rate: {df['churn_label'].mean():.2%}")

# summary
print("\n📊 Data Types Summary:")
print(df.dtypes.value_counts())

# Basic statistics 
print("\n📈 Descriptive Statistics:")
numerical_cols = df.select_dtypes(include=[np.number]).columns
display(df[numerical_cols].describe())

# Remaining data quality issues
print("\n✅ Data Quality Check:")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate customer IDs: {df['customer_id'].duplicated().sum()}")
📈 STEP 1: DATASET OVERVIEW AND BASIC STATISTICS
============================================================
🔍 Basic Information:
• Total customers: 50,000
• Total features: 18
• Churn rate: 0.00%

📊 Data Types Summary:
float64    8
int64      7
object     3
Name: count, dtype: int64

📈 Descriptive Statistics:
tenure_in_days	account_age_days	days_since_last_recharge	total_recharges_90d	avg_recharge_amount_kes	total_call_minutes_30d	total_sms_30d	total_data_mb_30d	is_airtel_money_user	amt_transactions_30d	amt_balance_kes	num_customer_care_calls_90d	churn_label	simple_engagement_score	high_risk_flag
count	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.000000	50000.0	50000.000000	50000.000000
mean	562.963720	186.661140	18.316680	8.002660	96.753260	218.371900	14.980960	1613.023740	0.650320	3.253100	331.641120	0.797800	0.0	0.323177	0.068660
std	307.369857	102.151753	14.945888	2.826399	42.607659	147.245847	3.866996	1002.537828	0.476874	2.991892	331.710126	0.890579	0.0	0.086541	0.252878
min	30.000000	10.000000	1.000000	0.000000	0.000000	0.000000	1.000000	0.000000	0.000000	0.000000	0.000000	0.000000	0.0	0.054389	0.000000
25%	296.000000	99.000000	8.000000	6.000000	69.000000	108.000000	12.000000	832.000000	0.000000	0.000000	0.000000	0.000000	0.0	0.262151	0.000000
50%	564.000000	186.000000	16.000000	8.000000	98.000000	203.000000	15.000000	1510.000000	1.000000	3.000000	281.000000	1.000000	0.0	0.317759	0.000000
75%	830.000000	274.250000	24.000000	10.000000	126.000000	304.000000	17.000000	2263.000000	1.000000	6.000000	586.000000	1.000000	0.0	0.377026	0.000000
max	1094.000000	364.000000	72.000000	22.000000	266.000000	892.000000	32.000000	6287.000000	1.000000	16.000000	1694.000000	4.000000	0.0	0.882229	1.000000
✅ Data Quality Check:
Missing values: 0
Duplicate rows: 0
Duplicate customer IDs: 0
#  Customer Demographic Analysis
print("👥 STEP 3: CUSTOMER DEMOGRAPHIC ANALYSIS")
print("=" * 60)

plt.figure(figsize=(18, 12))

# 1: Tenure distribution
plt.subplot(2, 3, 1)
plt.hist(df['tenure_in_days'], bins=30, color='skyblue', edgecolor='black', alpha=0.7)
plt.axvline(df['tenure_in_days'].median(), color='red', linestyle='--', 
            label=f'Median: {df["tenure_in_days"].median():.0f} days')
plt.xlabel('Tenure (Days)')
plt.ylabel('Frequency')
plt.title('Customer Tenure Distribution')
plt.legend()

#  2: Tenure vs Churn
plt.subplot(2, 3, 2)
tenure_churn = df.groupby(pd.cut(df['tenure_in_days'], bins=6))['churn_label'].mean()
tenure_churn.plot(kind='bar', color='lightcoral', alpha=0.7)
plt.title('Churn Rate by Tenure Groups')
plt.xlabel('Tenure Groups (Days)')
plt.ylabel('Churn Rate')
plt.xticks(rotation=45)

# 3: Account age distribution
plt.subplot(2, 3, 3)
plt.hist(df['account_age_days'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
plt.xlabel('Account Age (Days)')
plt.ylabel('Frequency')
plt.title('Account Age Distribution')

# 4: Primary plan distribution
plt.subplot(2, 3, 4)
if 'primary_plan' in df.columns:
    plan_counts = df['primary_plan'].value_counts().head(8)
    plan_counts.plot(kind='bar', color='orange', alpha=0.7)
    plt.title('Top 8 Primary Plans')
    plt.xlabel('Plan Type')
    plt.ylabel('Number of Customers')
    plt.xticks(rotation=45)

# 5: Churn by primary plan
plt.subplot(2, 3, 5)
if 'primary_plan' in df.columns:
    churn_by_plan = df.groupby('primary_plan')['churn_label'].mean().sort_values(ascending=False).head(8)
    churn_by_plan.plot(kind='bar', color='purple', alpha=0.7)
    plt.title('Churn Rate by Primary Plan (Top 8)')
    plt.xlabel('Plan Type')
    plt.ylabel('Churn Rate')
    plt.xticks(rotation=45)

#  6: Value segments
plt.subplot(2, 3, 6)
if 'value_segment' in df.columns:
    segment_counts = df['value_segment'].value_counts()
    segment_counts.plot(kind='bar', color='brown', alpha=0.7)
    plt.title('Customer Value Segments')
    plt.xlabel('Value Segment')
    plt.ylabel('Number of Customers')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

print("📊 Demographic Insights:")
print(f"• Average customer tenure: {df['tenure_in_days'].mean():.0f} days")
print(f"• Average account age: {df['account_age_days'].mean():.0f} days")
if 'primary_plan' in df.columns:
    most_common_plan = df['primary_plan'].mode()[0]
    print(f"• Most common plan: {most_common_plan}")
👥 STEP 3: CUSTOMER DEMOGRAPHIC ANALYSIS
============================================================

📊 Demographic Insights:
• Average customer tenure: 563 days
• Average account age: 187 days
• Most common plan: Standard
#  Usage Behavior Analysis
print("📱 STEP 4: USAGE BEHAVIOR ANALYSIS")
print("=" * 60)

plt.figure(figsize=(18, 12))

#  1: Days since last recharge
plt.subplot(2, 3, 1)
plt.hist(df['days_since_last_recharge'], bins=30, color='red', alpha=0.7, edgecolor='black')
plt.axvline(30, color='black', linestyle='--', label='30-day threshold')
plt.xlabel('Days Since Last Recharge')
plt.ylabel('Frequency')
plt.title('Days Since Last Recharge Distribution')
plt.legend()

# 2: Call minutes distribution
plt.subplot(2, 3, 2)
plt.hist(df['total_call_minutes_30d'], bins=30, color='blue', alpha=0.7, edgecolor='black')
plt.xlabel('Total Call Minutes (30 days)')
plt.ylabel('Frequency')
plt.title('Call Minutes Distribution')

#  3: Data usage distribution
plt.subplot(2, 3, 3)
plt.hist(df['total_data_mb_30d'], bins=30, color='green', alpha=0.7, edgecolor='black')
plt.xlabel('Total Data Usage (MB)')
plt.ylabel('Frequency')
plt.title('Data Usage Distribution')

#  4: SMS usage distribution
plt.subplot(2, 3, 4)
plt.hist(df['total_sms_30d'], bins=30, color='orange', alpha=0.7, edgecolor='black')
plt.xlabel('Total SMS (30 days)')
plt.ylabel('Frequency')
plt.title('SMS Usage Distribution')

#  5: Usage trend
plt.subplot(2, 3, 5)
if 'usage_trend' in df.columns:
    trend_counts = df['usage_trend'].value_counts()
    colors = ['red', 'yellow', 'green']
    plt.pie(trend_counts.values, labels=trend_counts.index, autopct='%1.1f%%', colors=colors)
    plt.title('Usage Trend Distribution')

#  6: Engagement score distribution
plt.subplot(2, 3, 6)
if 'engagement_score' in df.columns:
    plt.hist(df['engagement_score'], bins=30, color='purple', alpha=0.7, edgecolor='black')
    plt.xlabel('Engagement Score')
    plt.ylabel('Frequency')
    plt.title('Engagement Score Distribution')

plt.tight_layout()
plt.show()

print("📊 Usage Behavior Insights:")
print(f"• Average days since last recharge: {df['days_since_last_recharge'].mean():.1f}")
print(f"• Customers with >30 days since recharge: {(df['days_since_last_recharge'] > 30).sum():,}")
print(f"• Average call minutes: {df['total_call_minutes_30d'].mean():.0f}")
print(f"• Average data usage: {df['total_data_mb_30d'].mean():.0f} MB")
if 'engagement_score' in df.columns:
    print(f"• Average engagement score: {df['engagement_score'].mean():.3f}")
📱 STEP 4: USAGE BEHAVIOR ANALYSIS
============================================================

📊 Usage Behavior Insights:
• Average days since last recharge: 18.3
• Customers with >30 days since recharge: 3,433
• Average call minutes: 218
• Average data usage: 1613 MB
#  Usage Behavior Analysis
print("📱 STEP 4: USAGE BEHAVIOR ANALYSIS")
print("=" * 60)

plt.figure(figsize=(18, 12))

#  1: Days since last recharge
plt.subplot(2, 3, 1)
plt.hist(df['days_since_last_recharge'], bins=30, color='red', alpha=0.7, edgecolor='black')
plt.axvline(30, color='black', linestyle='--', label='30-day threshold')
plt.xlabel('Days Since Last Recharge')
plt.ylabel('Frequency')
plt.title('Days Since Last Recharge Distribution')
plt.legend()

# 2: Call minutes distribution
plt.subplot(2, 3, 2)
plt.hist(df['total_call_minutes_30d'], bins=30, color='blue', alpha=0.7, edgecolor='black')
plt.xlabel('Total Call Minutes (30 days)')
plt.ylabel('Frequency')
plt.title('Call Minutes Distribution')

#  3: Data usage distribution
plt.subplot(2, 3, 3)
plt.hist(df['total_data_mb_30d'], bins=30, color='green', alpha=0.7, edgecolor='black')
plt.xlabel('Total Data Usage (MB)')
plt.ylabel('Frequency')
plt.title('Data Usage Distribution')

#  4: SMS usage distribution
plt.subplot(2, 3, 4)
plt.hist(df['total_sms_30d'], bins=30, color='orange', alpha=0.7, edgecolor='black')
plt.xlabel('Total SMS (30 days)')
plt.ylabel('Frequency')
plt.title('SMS Usage Distribution')

# 5: Usage trend
plt.subplot(2, 3, 5)
if 'usage_trend' in df.columns:
    trend_counts = df['usage_trend'].value_counts()
    colors = ['red', 'yellow', 'green']
    plt.pie(trend_counts.values, labels=trend_counts.index, autopct='%1.1f%%', colors=colors)
    plt.title('Usage Trend Distribution')

#  6: Engagement score distribution
plt.subplot(2, 3, 6)
if 'engagement_score' in df.columns:
    plt.hist(df['engagement_score'], bins=30, color='purple', alpha=0.7, edgecolor='black')
    plt.xlabel('Engagement Score')
    plt.ylabel('Frequency')
    plt.title('Engagement Score Distribution')

plt.tight_layout()
plt.show()

print("📊 Usage Behavior Insights:")
print(f"• Average days since last recharge: {df['days_since_last_recharge'].mean():.1f}")
print(f"• Customers with >30 days since recharge: {(df['days_since_last_recharge'] > 30).sum():,}")
print(f"• Average call minutes: {df['total_call_minutes_30d'].mean():.0f}")
print(f"• Average data usage: {df['total_data_mb_30d'].mean():.0f} MB")
if 'engagement_score' in df.columns:
    print(f"• Average engagement score: {df['engagement_score'].mean():.3f}")
📱 STEP 4: USAGE BEHAVIOR ANALYSIS
============================================================

📊 Usage Behavior Insights:
• Average days since last recharge: 18.3
• Customers with >30 days since recharge: 3,433
• Average call minutes: 218
• Average data usage: 1613 MB
# Financial Behavior Analysis
print("💰 STEP 5: FINANCIAL BEHAVIOR ANALYSIS")
print("=" * 60)

plt.figure(figsize=(15, 10))

# 1: Average recharge amount
plt.subplot(2, 3, 1)
plt.hist(df['avg_recharge_amount_kes'], bins=30, color='gold', alpha=0.7, edgecolor='black')
plt.xlabel('Average Recharge Amount (KES)')
plt.ylabel('Frequency')
plt.title('Average Recharge Amount Distribution')

# 2: Number of recharges
plt.subplot(2, 3, 2)
plt.hist(df['total_recharges_90d'], bins=20, color='lightblue', alpha=0.7, edgecolor='black')
plt.xlabel('Total Recharges (90 days)')
plt.ylabel('Frequency')
plt.title('Number of Recharges Distribution')

# 3: Airtel Money usage
plt.subplot(2, 3, 3)
if 'is_airtel_money_user' in df.columns:
    money_users = df['is_airtel_money_user'].value_counts()
    plt.pie(money_users.values, labels=['Non-Users', 'Users'], autopct='%1.1f%%', 
            colors=['lightgray', 'lightgreen'], startangle=90)
    plt.title('Airtel Money Users')

#  4: Airtel Money transactions
plt.subplot(2, 3, 4)
if 'amt_transactions_30d' in df.columns:
    plt.hist(df[df['amt_transactions_30d'] > 0]['amt_transactions_30d'], 
             bins=20, color='lightgreen', alpha=0.7, edgecolor='black')
    plt.xlabel('Airtel Money Transactions (30 days)')
    plt.ylabel('Frequency')
    plt.title('Airtel Money Transactions (Active Users Only)')

#  5: Estimated monthly revenue
plt.subplot(2, 3, 5)
if 'estimated_monthly_revenue' in df.columns:
    plt.hist(df['estimated_monthly_revenue'], bins=30, color='coral', alpha=0.7, edgecolor='black')
    plt.xlabel('Estimated Monthly Revenue (KES)')
    plt.ylabel('Frequency')
    plt.title('Estimated Monthly Revenue Distribution')

#  6: Recharge frequency
plt.subplot(2, 3, 6)
if 'recharge_frequency' in df.columns:
    plt.hist(df['recharge_frequency'], bins=30, color='violet', alpha=0.7, edgecolor='black')
    plt.xlabel('Recharges per Day')
    plt.ylabel('Frequency')
    plt.title('Recharge Frequency Distribution')

plt.tight_layout()
plt.show()

print("💰 Financial Insights:")
print(f"• Average recharge amount: KES {df['avg_recharge_amount_kes'].mean():.0f}")
print(f"• Average recharges per 90 days: {df['total_recharges_90d'].mean():.1f}")
if 'is_airtel_money_user' in df.columns:
    money_users_pct = df['is_airtel_money_user'].mean() * 100
    print(f"• Airtel Money users: {money_users_pct:.1f}%")
if 'estimated_monthly_revenue' in df.columns:
    print(f"• Average monthly revenue: KES {df['estimated_monthly_revenue'].mean():.0f}")
💰 STEP 5: FINANCIAL BEHAVIOR ANALYSIS
============================================================

💰 Financial Insights:
• Average recharge amount: KES 97
• Average recharges per 90 days: 8.0
• Airtel Money users: 65.0%
#  Correlation Analysis
print("🔗 STEP 6: CORRELATION ANALYSIS")
print("=" * 60)

#  columns for correlation
numerical_df = df.select_dtypes(include=[np.number])

# Calculating correlation matrix
correlation_matrix = numerical_df.corr()

# Pcorrelation heatmap
plt.figure(figsize=(16, 12))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))  # Mask upper triangle
sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
            square=True, fmt='.2f', cbar_kws={"shrink": .8})
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

# Top correlations with churn
print("📊 Top Correlations with Churn:")
churn_correlations = correlation_matrix['churn_label'].sort_values(ascending=False)
print("Positive correlations (increase churn risk):")
for feature, corr in churn_correlations.items():
    if feature != 'churn_label' and corr > 0.1:
        print(f"  + {feature}: {corr:.3f}")

print("\nNegative correlations (decrease churn risk):")
for feature, corr in churn_correlations.items():
    if feature != 'churn_label' and corr < -0.1:
        print(f"  - {feature}: {corr:.3f}")
🔗 STEP 6: CORRELATION ANALYSIS
============================================================

📊 Top Correlations with Churn:
Positive correlations (increase churn risk):

Negative correlations (decrease churn risk):
# Churn vs Non-Churn Comparison
print("⚖️ STEP 7: CHURN VS NON-CHURN COMPARISON")
print("=" * 60)

# Separate churn and non-churn customers
churn_customers = df[df['churn_label'] == 1]
non_churn_customers = df[df['churn_label'] == 0]

print("📊 Key Differences Between Churn and Non-Churn Customers:")

# Compare key metrics
comparison_metrics = [
    'days_since_last_recharge', 'engagement_score', 'total_call_minutes_30d',
    'total_data_mb_30d', 'avg_recharge_amount_kes', 'total_recharges_90d',
    'tenure_in_days', 'account_age_days'
]

comparison_data = []
for metric in comparison_metrics:
    if metric in df.columns:
        churn_mean = churn_customers[metric].mean()
        non_churn_mean = non_churn_customers[metric].mean()
        difference = churn_mean - non_churn_mean
        difference_pct = (difference / non_churn_mean) * 100 if non_churn_mean != 0 else 0
        
        comparison_data.append({
            'Metric': metric,
            'Churn_Mean': churn_mean,
            'NonChurn_Mean': non_churn_mean,
            'Difference': difference,
            'Difference_Pct': difference_pct
        })

comparison_df = pd.DataFrame(comparison_data)
display(comparison_df)

# Visualize the differences
plt.figure(figsize=(15, 8))
metrics_to_plot = [m for m in comparison_metrics if m in df.columns][:6]

for i, metric in enumerate(metrics_to_plot, 1):
    plt.subplot(2, 3, i)
    data_to_plot = [non_churn_customers[metric], churn_customers[metric]]
    plt.boxplot(data_to_plot, labels=['Non-Churn', 'Churn'])
    plt.title(f'{metric.replace("_", " ").title()}')
    plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

print("\n🔍 Key Behavioral Differences:")
for _, row in comparison_df.iterrows():
    if abs(row['Difference_Pct']) > 10:  # Significant differences
        direction = "higher" if row['Difference'] > 0 else "lower"
        print(f"• {row['Metric']}: {direction} by {abs(row['Difference_Pct']):.1f}% for churn customers")
⚖️ STEP 7: CHURN VS NON-CHURN COMPARISON
============================================================
📊 Key Differences Between Churn and Non-Churn Customers:
Metric	Churn_Mean	NonChurn_Mean	Difference	Difference_Pct
0	days_since_last_recharge	NaN	18.31668	NaN	NaN
1	total_call_minutes_30d	NaN	218.37190	NaN	NaN
2	total_data_mb_30d	NaN	1613.02374	NaN	NaN
3	avg_recharge_amount_kes	NaN	96.75326	NaN	NaN
4	total_recharges_90d	NaN	8.00266	NaN	NaN
5	tenure_in_days	NaN	562.96372	NaN	NaN
6	account_age_days	NaN	186.66114	NaN	NaN

🔍 Key Behavioral Differences:
# Customer Segmentation Analysis
print("👥 STEP 8: CUSTOMER SEGMENTATION ANALYSIS")
print("=" * 60)

# Create risk segments based on days since last recharge
df['risk_segment'] = pd.cut(df['days_since_last_recharge'],
                           bins=[0, 7, 30, 60, 90],
                           labels=['Active (0-7 days)', 'Moderate (8-30 days)', 
                                   'At Risk (31-60 days)', 'High Risk (61-90 days)'])

# Analyze segments
segment_analysis = df.groupby('risk_segment').agg({
    'customer_id': 'count',
    'churn_label': 'mean',
    'avg_recharge_amount_kes': 'mean',
    'total_call_minutes_30d': 'mean'
}).round(3)

segment_analysis.columns = ['Customer_Count', 'Churn_Rate', 
                           'Avg_Recharge', 'Avg_Call_Minutes']

print("📊 Customer Segments by Recharge Activity:")
display(segment_analysis)

# Visualize segments
plt.figure(figsize=(15, 10))

plt.subplot(2, 2, 1)
segment_analysis['Customer_Count'].plot(kind='bar', color='lightblue', alpha=0.7)
plt.title('Customer Count by Risk Segment')
plt.ylabel('Number of Customers')
plt.xticks(rotation=45)

plt.subplot(2, 2, 2)
segment_analysis['Churn_Rate'].plot(kind='bar', color='red', alpha=0.7)
plt.title('Churn Rate by Risk Segment')
plt.ylabel('Churn Rate')
plt.xticks(rotation=45)

plt.subplot(2, 2, 4)
segment_analysis['Avg_Recharge'].plot(kind='bar', color='orange', alpha=0.7)
plt.title('Average Recharge by Risk Segment')
plt.ylabel('Recharge Amount (KES)')
plt.xticks(rotation=45)

plt.tight_layout()
plt.show()

print("🎯 Segmentation Insights:")
for segment in segment_analysis.index:
    data = segment_analysis.loc[segment]
    print(f"• {segment}: {data['Customer_Count']} customers, {data['Churn_Rate']:.1%} churn rate")
👥 STEP 8: CUSTOMER SEGMENTATION ANALYSIS
============================================================
📊 Customer Segments by Recharge Activity:
Customer_Count	Churn_Rate	Avg_Recharge	Avg_Call_Minutes
risk_segment				
Active (0-7 days)	11314	0.0	97.275	218.256
Moderate (8-30 days)	35253	0.0	96.449	218.624
At Risk (31-60 days)	1180	0.0	99.207	215.487
High Risk (61-90 days)	2253	0.0	97.609	216.517

🎯 Segmentation Insights:
• Active (0-7 days): 11314.0 customers, 0.0% churn rate
• Moderate (8-30 days): 35253.0 customers, 0.0% churn rate
• At Risk (31-60 days): 1180.0 customers, 0.0% churn rate
• High Risk (61-90 days): 2253.0 customers, 0.0% churn rate
 
