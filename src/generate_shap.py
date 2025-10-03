"""
Generate SHAP explanations for model interpretability
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

def generate_shap_explanations():
    """Generate SHAP values and visualizations"""
    
    print("\n" + "=" * 60)
    print("GENERATING SHAP EXPLANATIONS")
    print("=" * 60)
    
    # Load model and data
    print("\n1. Loading model and test data...")
    
    try:
        model = joblib.load('models/best_model.pkl')
        X_test = pd.read_csv('models/X_test.csv')
        y_test = pd.read_csv('models/y_test.csv').squeeze()
        feature_names = joblib.load('models/feature_names.pkl')
    except FileNotFoundError as e:
        print(f"   ❌ Error: {e}")
        print("   Please run src/train_model.py first!")
        return None, None
    
    print(f"   Model loaded: {type(model).__name__}")
    print(f"   Test samples: {len(X_test):,}")
    print(f"   Features: {len(feature_names)}")
    
    # Verify feature names match
    if list(X_test.columns) != feature_names:
        print("   ⚠️  Feature name mismatch, correcting...")
        X_test.columns = feature_names
    
    # Create SHAP explainer
    print("\n2. Creating SHAP explainer...")
    print("   This may take a few minutes...")
    
    try:
        explainer = shap.TreeExplainer(model)
        print("   ✓ TreeExplainer created successfully")
    except Exception as e:
        print(f"   ⚠️  TreeExplainer failed: {e}")
        print("   Trying KernelExplainer (slower but more general)...")
        # Use a sample for kernel explainer (it's slow)
        background = shap.sample(X_test, 100)
        explainer = shap.KernelExplainer(model.predict_proba, background)
    
    # Calculate SHAP values
    print("\n3. Calculating SHAP values...")
    print("   This is the most time-consuming step...")
    
    # For large datasets, use a sample
    if len(X_test) > 1000:
        print(f"   Using sample of 1000 records (dataset has {len(X_test):,})")
        sample_idx = np.random.choice(len(X_test), 1000, replace=False)
        X_test_sample = X_test.iloc[sample_idx]
        y_test_sample = y_test.iloc[sample_idx]
    else:
        X_test_sample = X_test
        y_test_sample = y_test
    
    shap_values = explainer.shap_values(X_test_sample)
    
    # Handle multi-class output (some models return list)
    if isinstance(shap_values, list):
        print("   Multi-class output detected, using positive class")
        shap_values = shap_values[1]  # Use positive class (High Risk)
    
    print(f"   ✓ SHAP values calculated: {shap_values.shape}")
    
    # Create output directory
    Path("outputs/shap_plots").mkdir(parents=True, exist_ok=True)
    
    # 4. Global feature importance (Bar plot)
    print("\n4. Generating global feature importance plot...")
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_sample, plot_type="bar", show=False, max_display=20)
    plt.title('SHAP Feature Importance (Global)', fontsize=14, fontweight='bold', pad=20)
    plt.xlabel('Mean |SHAP Value|', fontsize=12)
    plt.tight_layout()
    plt.savefig('outputs/shap_plots/global_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: global_importance.png")
    
    # 5. Beeswarm plot (Feature impact distribution)
    print("\n5. Generating beeswarm plot...")
    
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_sample, show=False, max_display=20)
    plt.title('SHAP Summary Plot - Feature Impact Distribution', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('outputs/shap_plots/beeswarm_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("   ✓ Saved: beeswarm_plot.png")
    
    # 6. Dependence plots for top features
    print("\n6. Generating dependence plots for top 5 features...")
    
    # Get top 5 features by mean absolute SHAP value
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_5_idx = np.argsort(mean_abs_shap)[-5:][::-1]
    top_5_features = [feature_names[i] for i in top_5_idx]
    
    print(f"   Top 5 features:")
    for i, feat in enumerate(top_5_features, 1):
        print(f"     {i}. {feat}")
    
    for feature in top_5_features:
        try:
            plt.figure(figsize=(10, 6))
            shap.dependence_plot(
                feature, 
                shap_values, 
                X_test_sample,
                show=False
            )
            plt.title(f'SHAP Dependence Plot: {feature}', fontsize=14, fontweight='bold')
            plt.tight_layout()
            safe_filename = feature.replace('/', '_').replace(' ', '_').replace('>', '').replace('<', '')[:50]
            plt.savefig(f'outputs/shap_plots/dependence_{safe_filename}.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"   ⚠️  Could not create dependence plot for {feature}: {e}")
    
    print(f"   ✓ Saved dependence plots")
    
    # 7. Waterfall plots for specific examples
    print("\n7. Generating waterfall plots for sample predictions...")
    
    # Get high risk and low risk examples
    predictions = model.predict_proba(X_test_sample)[:, 1]
    
    # High risk examples (top 3)
    high_risk_idx = np.argsort(predictions)[-3:][::-1]
    
    # Low risk examples (bottom 3)
    low_risk_idx = np.argsort(predictions)[:3]
    
    sample_indices = list(high_risk_idx) + list(low_risk_idx)
    sample_labels = ['high_risk_1', 'high_risk_2', 'high_risk_3', 
                     'low_risk_1', 'low_risk_2', 'low_risk_3']
    
    for idx, label in zip(sample_indices, sample_labels):
        try:
            plt.figure(figsize=(10, 8))
            
            # Get base value
            if hasattr(explainer, 'expected_value'):
                base_value = explainer.expected_value
                if isinstance(base_value, np.ndarray):
                    base_value = base_value[1]  # Use positive class
            else:
                base_value = shap_values.mean()
            
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_values[idx],
                    base_values=base_value,
                    data=X_test_sample.iloc[idx],
                    feature_names=feature_names
                ),
                show=False,
                max_display=15
            )
            
            pred_proba = predictions[idx]
            actual = 'High Risk' if y_test_sample.iloc[idx] == 1 else 'Low Risk'
            plt.title(f'SHAP Waterfall - {label}\nPredicted Risk: {pred_proba:.2%} | Actual: {actual}', 
                     fontsize=12, fontweight='bold')
            plt.tight_layout()
            plt.savefig(f'outputs/shap_plots/waterfall_{label}.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            print(f"   ⚠️  Could not create waterfall for {label}: {e}")
    
    print(f"   ✓ Saved waterfall plots")
    
    # 8. Force plots for sample predictions
    print("\n8. Generating force plots...")
    
    try:
        # Create force plot for a high-risk prediction
        idx = high_risk_idx[0]
        
        if hasattr(explainer, 'expected_value'):
            base_value = explainer.expected_value
            if isinstance(base_value, np.ndarray):
                base_value = base_value[1]
        else:
            base_value = shap_values.mean()
        
        shap.force_plot(
            base_value,
            shap_values[idx],
            X_test_sample.iloc[idx],
            matplotlib=True,
            show=False,
            text_rotation=45
        )
        plt.title(f'SHAP Force Plot - High Risk Example\nRisk Score: {predictions[idx]:.2%}', 
                 fontsize=12, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig('outputs/shap_plots/force_plot_high_risk.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("   ✓ Saved: force_plot_high_risk.png")
    except Exception as e:
        print(f"   ⚠️  Could not create force plot: {e}")
    
    # 9. Save SHAP values to CSV
    print("\n9. Saving SHAP values to CSV for Power BI...")
    
    shap_df = pd.DataFrame(shap_values, columns=feature_names)
    
    # Add metadata
    if hasattr(explainer, 'expected_value'):
        base_value = explainer.expected_value
        if isinstance(base_value, np.ndarray):
            base_value = base_value[1]
        shap_df['base_value'] = base_value
    
    shap_df['prediction'] = model.predict(X_test_sample)
    shap_df['prediction_proba'] = model.predict_proba(X_test_sample)[:, 1]
    shap_df['actual'] = y_test_sample.values
    
    # Add county identifiers if available
    try:
        original_df = pd.read_csv('data/processed/merged_health_data.csv')
        if 'county_fips' in original_df.columns:
            # Get the indices we used
            if len(X_test_sample) < len(X_test):
                # We used a sample
                original_indices = X_test.index[sample_idx]
            else:
                original_indices = X_test.index
            
            shap_df['county_fips'] = original_df.loc[original_indices, 'county_fips'].values
            
            if 'county_name' in original_df.columns:
                shap_df['county_name'] = original_df.loc[original_indices, 'county_name'].values
            if 'state_abbr' in original_df.columns:
                shap_df['state_abbr'] = original_df.loc[original_indices, 'state_abbr'].values
    except Exception as e:
        print(f"   ⚠️  Could not add county info: {e}")
    
    shap_df.to_csv('outputs/shap_values.csv', index=False)
    print("   ✓ Saved: shap_values.csv")
    
    # 10. Feature importance summary
    print("\n10. Creating feature importance summary...")
    
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'mean_abs_shap': np.abs(shap_values).mean(axis=0),
        'mean_shap': shap_values.mean(axis=0),
        'median_abs_shap': np.median(np.abs(shap_values), axis=0)
    }).sort_values('mean_abs_shap', ascending=False)
    
    feature_importance.to_csv('outputs/feature_importance.csv', index=False)
    print("   ✓ Saved: feature_importance.csv")
    
    # 11. Create interaction heatmap for top features
    print("\n11. Creating feature interaction heatmap...")
    
    try:
        # Get top 10 features
        top_10_features = feature_importance.head(10)['feature'].tolist()
        top_10_idx = [feature_names.index(f) for f in top_10_features]
        
        # Calculate correlation of SHAP values
        shap_df_top = pd.DataFrame(shap_values[:, top_10_idx], columns=top_10_features)
        corr_matrix = shap_df_top.corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('SHAP Value Correlations - Top 10 Features', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('outputs/shap_plots/feature_interactions.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("   ✓ Saved: feature_interactions.png")
    except Exception as e:
        print(f"   ⚠️  Could not create interaction heatmap: {e}")
    
    # Summary statistics
    print("\n" + "=" * 60)
    print("TOP 10 MOST IMPORTANT FEATURES")
    print("=" * 60)
    print(feature_importance.head(10)[['feature', 'mean_abs_shap']].to_string(index=False))
    
    print("\n" + "=" * 60)
    print("SHAP ANALYSIS COMPLETE ✅")
    print("=" * 60)
    
    print("\nOutputs saved to:")
    print("  - outputs/shap_plots/ (PNG visualizations)")
    print("  - outputs/shap_values.csv (SHAP values for Power BI)")
    print("  - outputs/feature_importance.csv (feature rankings)")
    
    print("\nVisualization files created:")
    print("  1. global_importance.png - Bar chart of feature importance")
    print("  2. beeswarm_plot.png - Impact distribution across features")
    print("  3. dependence_*.png - Top 5 feature dependence plots")
    print("  4. waterfall_*.png - Individual prediction explanations (6 examples)")
    print("  5. force_plot_high_risk.png - Force plot for high-risk case")
    print("  6. feature_interactions.png - Correlation heatmap")
    
    print("\nNext steps:")
    print("  python src/generate_lime.py")
    
    return shap_values, explainer

if __name__ == "__main__":
    shap_values, explainer = generate_shap_explanations()