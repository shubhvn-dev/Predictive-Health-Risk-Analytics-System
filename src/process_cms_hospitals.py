import pandas as pd
import numpy as np

def process_cms_hospitals():
    """Process and merge CMS hospital datasets"""
    
    print("\n" + "=" * 60)
    print("PROCESSING CMS HOSPITAL DATA")
    print("=" * 60)
    
    # 1. Load Hospital General Info
    print("\n1. Loading hospital general information...")
    hospitals = pd.read_csv('data/raw/cms_hospital_general_info.csv', low_memory=False)
    print(f"   Loaded: {len(hospitals):,} hospitals")
    
    # Check for duplicate columns
    if len(hospitals.columns) != len(set(hospitals.columns)):
        hospitals = hospitals.loc[:, ~hospitals.columns.duplicated()]
    
    # Standardize column names
    hospitals.columns = hospitals.columns.str.lower().str.replace(' ', '_').str.strip()
    
    print(f"   Columns: {hospitals.columns[:10].tolist()}")
    
    # Select key columns
    key_cols = ['facility_id']
    
    for pattern in ['name', 'address', 'city', 'state', 'zip', 'county', 'type', 'ownership', 'emergency']:
        matches = [col for col in hospitals.columns if pattern in col]
        if matches:
            key_cols.append(matches[0])
    
    key_cols = list(dict.fromkeys(key_cols))
    
    hospitals_subset = hospitals[key_cols].copy()
    
    # Convert facility_id to string for consistent merging
    hospitals_subset['facility_id'] = hospitals_subset['facility_id'].astype(str).str.strip()
    
    print(f"   facility_id type: {hospitals_subset['facility_id'].dtype}")
    print(f"   Sample IDs: {hospitals_subset['facility_id'].head(3).tolist()}")
    
    # 2. Load Readmissions
    print("\n2. Loading hospital readmissions...")
    readmissions = pd.read_csv('data/raw/cms_hospital_readmissions.csv', low_memory=False)
    print(f"   Loaded: {len(readmissions):,} records")
    
    if len(readmissions.columns) != len(set(readmissions.columns)):
        readmissions = readmissions.loc[:, ~readmissions.columns.duplicated()]
    
    readmissions.columns = readmissions.columns.str.lower().str.replace(' ', '_').str.strip()
    
    # Convert facility_id to string
    readmissions['facility_id'] = readmissions['facility_id'].astype(str).str.strip()
    
    print(f"   facility_id type: {readmissions['facility_id'].dtype}")
    print(f"   Sample IDs: {readmissions['facility_id'].head(3).tolist()}")
    
    # Find the value column (readmission rate)
    value_cols = [col for col in readmissions.columns if any(term in col for term in 
                  ['score', 'rate', 'ratio', 'value', 'estimate'])]
    
    if not value_cols:
        value_col = 'predicted_readmission_rate'  # Default from your output
    else:
        # Prefer 'ratio' or 'rate' columns
        for col in value_cols:
            if 'ratio' in col or 'excess' in col:
                value_col = col
                break
        else:
            value_col = value_cols[0]
    
    print(f"   Using value column: {value_col}")
    
    # Convert to numeric
    readmissions[value_col] = pd.to_numeric(readmissions[value_col], errors='coerce')
    
    # Calculate average readmission rate per hospital
    print(f"   Calculating average readmission rates...")
    readmission_avg = readmissions.groupby('facility_id', as_index=False)[value_col].mean()
    readmission_avg.columns = ['facility_id', 'avg_readmission_rate']
    
    print(f"   Calculated averages for {len(readmission_avg):,} hospitals")
    print(f"   Avg readmission rate range: {readmission_avg['avg_readmission_rate'].min():.2f} - {readmission_avg['avg_readmission_rate'].max():.2f}")
    
    # 3. Load Quality Ratings
    print("\n3. Loading hospital quality ratings...")
    try:
        quality = pd.read_csv('data/raw/cms_hospital_quality.csv', low_memory=False)
        print(f"   Loaded: {len(quality):,} records")
        
        if len(quality.columns) != len(set(quality.columns)):
            quality = quality.loc[:, ~quality.columns.duplicated()]
        
        quality.columns = quality.columns.str.lower().str.replace(' ', '_').str.strip()
        
        print(f"   Quality columns: {quality.columns.tolist()[:10]}")
        
        # Find rating columns - look for 'rating' or 'score' in column names
        rating_cols = [col for col in quality.columns if 'rating' in col or 'score' in col]
        
        # Also check for specific measure names
        if not rating_cols:
            rating_cols = [col for col in quality.columns if any(term in col for term in 
                          ['overall', 'hospital', 'performance', 'star'])]
        
        print(f"   Rating columns found: {rating_cols[:5]}")
        
        if 'facility_id' in quality.columns and rating_cols:
            quality['facility_id'] = quality['facility_id'].astype(str).str.strip()
            
            # Use first rating column
            rating_col = rating_cols[0]
            
            quality_subset = quality[['facility_id', rating_col]].copy()
            quality_subset.columns = ['facility_id', 'quality_rating']
            
            quality_subset['quality_rating'] = pd.to_numeric(quality_subset['quality_rating'], errors='coerce')
            
            # Remove duplicates - take mean if multiple ratings
            quality_subset = quality_subset.groupby('facility_id', as_index=False)['quality_rating'].mean()
            
            print(f"   Processed quality data for {len(quality_subset):,} hospitals")
        else:
            print("     Could not find facility_id or rating columns")
            quality_subset = pd.DataFrame(columns=['facility_id', 'quality_rating'])
            
    except FileNotFoundError:
        print("     Quality file not found, skipping...")
        quality_subset = pd.DataFrame(columns=['facility_id', 'quality_rating'])
    except Exception as e:
        print(f"     Error processing quality data: {e}")
        quality_subset = pd.DataFrame(columns=['facility_id', 'quality_rating'])
    
    # 4. Merge all hospital data
    print("\n4. Merging hospital datasets...")
    
    print(f"   Hospitals facility_id type: {hospitals_subset['facility_id'].dtype}")
    print(f"   Readmissions facility_id type: {readmission_avg['facility_id'].dtype}")
    
    hospitals_merged = hospitals_subset.merge(
        readmission_avg, on='facility_id', how='left'
    )
    
    print(f"   After readmissions merge: {hospitals_merged.shape}")
    
    if len(quality_subset) > 0:
        print(f"   Quality facility_id type: {quality_subset['facility_id'].dtype}")
        hospitals_merged = hospitals_merged.merge(
            quality_subset, on='facility_id', how='left'
        )
        print(f"   After quality merge: {hospitals_merged.shape}")
    
    # 5. Create high readmission flag (target variable)
    print("\n5. Creating target variable...")
    
    valid_readmissions = hospitals_merged['avg_readmission_rate'].dropna()
    
    if len(valid_readmissions) > 0:
        national_median = valid_readmissions.median()
        hospitals_merged['high_readmission'] = (
            hospitals_merged['avg_readmission_rate'] > national_median
        ).astype(int)
        
        print(f"   National median readmission rate: {national_median:.2f}")
        print(f"   Hospitals above median: {hospitals_merged['high_readmission'].sum():,}")
        print(f"   Hospitals below median: {(hospitals_merged['high_readmission'] == 0).sum():,}")
        print(f"   Missing readmission data: {hospitals_merged['avg_readmission_rate'].isna().sum():,}")
    else:
        print("     No valid readmission rates found")
        hospitals_merged['high_readmission'] = np.nan
    
    # 6. Data quality summary
    print("\n6. Data Quality Summary:")
    print(f"   Total hospitals: {len(hospitals_merged):,}")
    
    if 'avg_readmission_rate' in hospitals_merged.columns:
        has_readmission = hospitals_merged['avg_readmission_rate'].notna().sum()
        print(f"   Hospitals with readmission data: {has_readmission:,} ({has_readmission/len(hospitals_merged)*100:.1f}%)")
    
    if 'quality_rating' in hospitals_merged.columns:
        has_quality = hospitals_merged['quality_rating'].notna().sum()
        print(f"   Hospitals with quality ratings: {has_quality:,} ({has_quality/len(hospitals_merged)*100:.1f}%)")
    
    print(f"\n   Missing values by column:")
    missing_summary = (hospitals_merged.isnull().sum() / len(hospitals_merged) * 100)
    for col, pct in missing_summary[missing_summary > 0].items():
        print(f"     {col:30s}: {pct:5.1f}%")
    
    # 7. Add derived features
    print("\n7. Adding derived features...")
    
    # Risk category
    if 'high_readmission' in hospitals_merged.columns:
        hospitals_merged['risk_category'] = hospitals_merged['high_readmission'].map({
            0: 'Low Risk',
            1: 'High Risk'
        })
        hospitals_merged['risk_category'] = hospitals_merged['risk_category'].fillna('Unknown')
    
    # Save
    output_path = 'data/processed/cms_hospitals_cleaned.csv'
    hospitals_merged.to_csv(output_path, index=False)
    print(f"\n Saved: {output_path}")
    print(f"   Final shape: {hospitals_merged.shape}")
    
    return hospitals_merged

if __name__ == "__main__":
    hospitals_clean = process_cms_hospitals()