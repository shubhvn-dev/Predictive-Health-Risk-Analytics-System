"""
Prepare final datasets optimized for Power BI
Creates fact and dimension tables with proper star schema
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def export_for_powerbi():
    """Create Power BI-optimized exports"""
    
    print("\n" + "=" * 60)
    print("PREPARING POWER BI EXPORTS")
    print("=" * 60)
    
    Path("outputs/powerbi").mkdir(parents=True, exist_ok=True)
    
    # Load all necessary data
    print("\n1. Loading data files...")
    
    try:
        predictions = pd.read_csv('outputs/predictions.csv')
        print(f"   Loaded predictions: {len(predictions):,} records")
    except FileNotFoundError:
        print("   ERROR: predictions.csv not found. Run train_model.py first!")
        return
    
    try:
        shap_values = pd.read_csv('outputs/shap_values.csv')
        print(f"   Loaded SHAP values: {len(shap_values):,} records")
    except FileNotFoundError:
        print("   WARNING: SHAP values not found, skipping...")
        shap_values = None
    
    try:
        feature_importance = pd.read_csv('outputs/feature_importance.csv')
        print(f"   Loaded feature importance: {len(feature_importance):,} features")
    except FileNotFoundError:
        print("   WARNING: Feature importance not found, skipping...")
        feature_importance = None
    
    try:
        merged_data = pd.read_csv('data/processed/merged_health_data.csv')
        print(f"   Loaded merged data: {len(merged_data):,} counties")
    except FileNotFoundError:
        print("   WARNING: Merged data not found, using limited info...")
        merged_data = None
    
    # Create Fact_Predictions
    print("\n2. Creating Fact_Predictions table...")
    
    fact_predictions = predictions.copy()
    
    column_mapping = {
        'probability': 'risk_score',
        'predicted': 'predicted_class',
        'actual': 'actual_class'
    }
    
    for old_col, new_col in column_mapping.items():
        if old_col in fact_predictions.columns:
            fact_predictions = fact_predictions.rename(columns={old_col: new_col})
    
    if 'risk_category' not in fact_predictions.columns:
        if 'predicted_class' in fact_predictions.columns:
            fact_predictions['risk_category'] = fact_predictions['predicted_class'].map({
                0: 'Low Risk',
                1: 'High Risk'
            })
    
    if 'risk_score' in fact_predictions.columns:
        fact_predictions['risk_tier'] = pd.cut(
            fact_predictions['risk_score'],
            bins=[0, 0.3, 0.5, 0.7, 1.0],
            labels=['Very Low', 'Low', 'Moderate', 'High']
        )
    
    fact_predictions.to_csv('outputs/powerbi/Fact_Predictions.csv', index=False)
    print(f"   Saved: Fact_Predictions.csv ({len(fact_predictions):,} records)")
    
    # Create Fact_SHAP_Values
    if shap_values is not None:
        print("\n3. Creating Fact_SHAP_Values table...")
        
        metadata_cols = ['county_fips', 'county_name', 'state_abbr', 'base_value', 
                        'prediction', 'prediction_proba', 'actual']
        shap_cols = [col for col in shap_values.columns if col not in metadata_cols]
        
        id_cols = ['county_fips'] if 'county_fips' in shap_values.columns else []
        
        if 'prediction_proba' in shap_values.columns:
            id_cols.append('prediction_proba')
        if 'prediction' in shap_values.columns:
            id_cols.append('prediction')
        
        shap_long = shap_values.melt(
            id_vars=id_cols,
            value_vars=shap_cols,
            var_name='feature_name',
            value_name='shap_value'
        )
        
        shap_long['abs_shap_value'] = shap_long['shap_value'].abs()
        
        shap_long['impact_direction'] = shap_long['shap_value'].apply(
            lambda x: 'Increases Risk' if x > 0 else 'Decreases Risk' if x < 0 else 'Neutral'
        )
        
        shap_long = shap_long.sort_values('abs_shap_value', ascending=False)
        
        shap_long.to_csv('outputs/powerbi/Fact_SHAP_Values.csv', index=False)
        print(f"   Saved: Fact_SHAP_Values.csv ({len(shap_long):,} records)")
    else:
        print("\n3. Skipping SHAP values table")
    
    # Create Dim_Counties
    print("\n4. Creating Dim_Counties table...")
    
    if merged_data is not None:
        county_cols = ['county_fips', 'county_name', 'state_abbr']
        
        optional_cols = [
            'rural_urban_code', 'total_population', 'population',
            'median_household_income', 'poverty_rate', 'unemployment_rate',
            'pc_physicians_per_100k', 'hospital_beds_per_1000'
        ]
        
        for col in optional_cols:
            if col in merged_data.columns:
                county_cols.append(col)
        
        dim_counties = merged_data[county_cols].copy()
        dim_counties = dim_counties.drop_duplicates(subset=['county_fips'])
        
        if 'state_abbr' in dim_counties.columns:
            regions = {
                'Northeast': ['CT', 'ME', 'MA', 'NH', 'RI', 'VT', 'NJ', 'NY', 'PA'],
                'Midwest': ['IL', 'IN', 'MI', 'OH', 'WI', 'IA', 'KS', 'MN', 'MO', 'NE', 'ND', 'SD'],
                'South': ['DE', 'FL', 'GA', 'MD', 'NC', 'SC', 'VA', 'WV', 'AL', 'KY', 'MS', 'TN', 
                         'AR', 'LA', 'OK', 'TX'],
                'West': ['AZ', 'CO', 'ID', 'MT', 'NV', 'NM', 'UT', 'WY', 'AK', 'CA', 'HI', 'OR', 'WA']
            }
            
            def get_region(state):
                for region, states in regions.items():
                    if state in states:
                        return region
                return 'Other'
            
            dim_counties['region'] = dim_counties['state_abbr'].apply(get_region)
        
        if 'rural_urban_code' in dim_counties.columns:
            dim_counties['urban_rural_category'] = dim_counties['rural_urban_code'].apply(
                lambda x: 'Urban' if pd.notna(x) and x <= 3 else 'Rural' if pd.notna(x) else 'Unknown'
            )
    else:
        dim_counties = fact_predictions[['county_fips', 'county_name', 'state_abbr']].drop_duplicates()
    
    dim_counties.to_csv('outputs/powerbi/Dim_Counties.csv', index=False)
    print(f"   Saved: Dim_Counties.csv ({len(dim_counties):,} counties)")
    
    # Create Dim_Features
    print("\n5. Creating Dim_Features table...")
    
    if feature_importance is not None:
        dim_features = feature_importance.copy()
        dim_features['feature_id'] = range(1, len(dim_features) + 1)
        
        def categorize_feature(feature_name):
            feature_lower = feature_name.lower()
            
            if any(term in feature_lower for term in ['physician', 'md', 'nurse', 'dentist', 'provider']):
                return 'Healthcare Workforce'
            elif any(term in feature_lower for term in ['hospital', 'bed', 'clinic', 'fqhc']):
                return 'Healthcare Facilities'
            elif any(term in feature_lower for term in ['diabetes', 'heart', 'asthma', 'arthritis', 'copd']):
                return 'Chronic Diseases'
            elif any(term in feature_lower for term in ['smoking', 'drinking', 'exercise', 'sleep']):
                return 'Health Behaviors'
            elif any(term in feature_lower for term in ['disability', 'cognitive', 'mobility']):
                return 'Disabilities'
            elif any(term in feature_lower for term in ['mental', 'depression', 'physical_health']):
                return 'Mental & Physical Health'
            elif any(term in feature_lower for term in ['obesity', 'pressure', 'cholesterol']):
                return 'Metabolic Health'
            elif any(term in feature_lower for term in ['income', 'poverty', 'unemployment']):
                return 'Socioeconomic'
            elif any(term in feature_lower for term in ['population', 'age', '65']):
                return 'Demographics'
            else:
                return 'Other'
        
        dim_features['feature_category'] = dim_features['feature'].apply(categorize_feature)
        
        dim_features['importance_tier'] = pd.qcut(
            dim_features['mean_abs_shap'],
            q=4,
            labels=['Low', 'Medium', 'High', 'Very High'],
            duplicates='drop'
        )
        
        column_order = ['feature_id', 'feature', 'feature_category', 'mean_abs_shap', 
                       'mean_shap', 'importance_tier']
        column_order = [col for col in column_order if col in dim_features.columns]
        dim_features = dim_features[column_order]
    else:
        dim_features = pd.DataFrame({
            'feature_id': [1],
            'feature': ['Unknown'],
            'feature_category': ['Other']
        })
    
    dim_features.to_csv('outputs/powerbi/Dim_Features.csv', index=False)
    print(f"   Saved: Dim_Features.csv ({len(dim_features):,} features)")
    
    # Create Summary_Stats
    print("\n6. Creating Summary_Stats table...")
    
    total_counties = len(fact_predictions)
    high_risk = (fact_predictions['risk_category'] == 'High Risk').sum() if 'risk_category' in fact_predictions.columns else 0
    low_risk = (fact_predictions['risk_category'] == 'Low Risk').sum() if 'risk_category' in fact_predictions.columns else 0
    avg_risk = fact_predictions['risk_score'].mean() if 'risk_score' in fact_predictions.columns else 0
    
    if 'actual_class' in fact_predictions.columns and 'predicted_class' in fact_predictions.columns:
        accuracy = (fact_predictions['actual_class'] == fact_predictions['predicted_class']).mean()
    else:
        accuracy = 0
    
    summary_stats = pd.DataFrame({
        'metric': [
            'Total Counties',
            'High Risk Counties',
            'Low Risk Counties',
            'Average Risk Score',
            'Model Accuracy',
            'Total Features'
        ],
        'value': [
            total_counties,
            high_risk,
            low_risk,
            round(avg_risk, 4),
            round(accuracy, 4),
            len(dim_features)
        ]
    })
    
    summary_stats.to_csv('outputs/powerbi/Summary_Stats.csv', index=False)
    print(f"   Saved: Summary_Stats.csv")
    
    # Create documentation
    print("\n7. Creating documentation...")
    
    doc = f"""# Power BI Data Model Guide

## Tables Created

1. Fact_Predictions ({len(fact_predictions):,} records)
2. Fact_SHAP_Values ({len(shap_long) if shap_values is not None else 0:,} records)
3. Dim_Counties ({len(dim_counties):,} counties)
4. Dim_Features ({len(dim_features):,} features)
5. Summary_Stats (6 metrics)

"""
    
    with open('outputs/powerbi/DATA_MODEL_GUIDE.md', 'w') as f:
        f.write(doc)
    
    print("   Saved: DATA_MODEL_GUIDE.md")

if __name__ == "__main__":
    export_for_powerbi()