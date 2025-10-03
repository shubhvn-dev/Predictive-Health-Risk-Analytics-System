"""
Generate LIME explanations for comparison with SHAP
"""

import pandas as pd
import numpy as np
import lime
import lime.lime_tabular
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def generate_lime_explanations(n_samples=100):
    """Generate LIME explanations for sample predictions"""
    
    print("\n" + "=" * 60)
    print("GENERATING LIME EXPLANATIONS")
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
        X_test.columns = feature_names
    
    # Use X_test as training data for LIME (it needs background distribution)
    X_train_lime = X_test.copy()
    
    # Create LIME explainer
    print("\n2. Creating LIME explainer...")
    print("   Configuring for tabular data classification...")
    
    try:
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train_lime.values,
            feature_names=feature_names,
            class_names=['Low Risk', 'High Risk'],
            mode='classification',
            discretize_continuous=True,
            random_state=42
        )
        print("   ✓ LIME explainer created successfully")
    except Exception as e:
        print(f"   ❌ Error creating LIME explainer: {e}")
        return None, None
    
    # Limit samples if dataset is large
    n_samples = min(n_samples, len(X_test))
    print(f"\n3. Generating LIME explanations for {n_samples} samples...")
    print("   This may take 3-5 minutes...")
    
    # Sample indices - stratified by prediction
    predictions = model.predict(X_test)
    high_risk_idx = np.where(predictions == 1)[0]
    low_risk_idx = np.where(predictions == 0)[0]
    
    # Sample 50/50 from each class if possible
    n_high = min(n_samples // 2, len(high_risk_idx))
    n_low = min(n_samples // 2, len(low_risk_idx))
    
    sample_high = np.random.choice(high_risk_idx, n_high, replace=False) if len(high_risk_idx) > 0 else []
    sample_low = np.random.choice(low_risk_idx, n_low, replace=False) if len(low_risk_idx) > 0 else []
    
    sample_indices = np.concatenate([sample_high, sample_low]) if len(sample_high) > 0 and len(sample_low) > 0 else np.random.choice(len(X_test), n_samples, replace=False)
    
    print(f"   High risk samples: {len(sample_high)}")
    print(f"   Low risk samples: {len(sample_low)}")
    
    lime_explanations = []
    
    for i, idx in enumerate(sample_indices):
        if (i + 1) % 20 == 0:
            print(f"   Progress: {i+1}/{len(sample_indices)}")
        
        try:
            # Generate explanation
            exp = explainer.explain_instance(
                X_test.iloc[idx].values,
                model.predict_proba,
                num_features=10,
                top_labels=1
            )
            
            # Extract feature contributions
            lime_dict = {
                'sample_idx': idx,
                'prediction': model.predict(X_test.iloc[idx:idx+1])[0],
                'prediction_proba': model.predict_proba(X_test.iloc[idx:idx+1])[0, 1],
                'actual': y_test.iloc[idx]
            }
            
            # Add feature weights
            # Get explanation for class 1 (High Risk)
            explanation_list = exp.as_list(label=1)
            
            for j, (feature_desc, weight) in enumerate(explanation_list):
                # Extract feature name (LIME adds conditions like "feature <= value")
                feature_clean = feature_desc.split('<=')[0].split('>')[0].split('<')[0].strip()
                
                # Try to match to actual feature name
                matched_feature = None
                for feat in feature_names:
                    if feature_clean in feat or feat in feature_clean:
                        matched_feature = feat
                        break
                
                if matched_feature is None:
                    matched_feature = feature_clean
                
                lime_dict[f'lime_feature_{j+1}'] = matched_feature
                lime_dict[f'lime_weight_{j+1}'] = weight
                lime_dict[f'lime_desc_{j+1}'] = feature_desc
            
            lime_explanations.append(lime_dict)
            
        except Exception as e:
            print(f"   ⚠️  Error explaining sample {idx}: {e}")
            continue
    
    print(f"   ✓ Generated {len(lime_explanations)} explanations")
    
    # Convert to DataFrame
    lime_df = pd.DataFrame(lime_explanations)
    
    # Add county information if available
    try:
        original_df = pd.read_csv('data/processed/merged_health_data.csv')
        if 'county_fips' in original_df.columns:
            original_indices = X_test.index[sample_indices]
            lime_df['county_fips'] = original_df.loc[original_indices, 'county_fips'].values
            
            if 'county_name' in original_df.columns:
                lime_df['county_name'] = original_df.loc[original_indices, 'county_name'].values
            if 'state_abbr' in original_df.columns:
                lime_df['state_abbr'] = original_df.loc[original_indices, 'state_abbr'].values
    except Exception as e:
        print(f"   ⚠️  Could not add county info: {e}")
    
    # Save
    Path("outputs").mkdir(exist_ok=True)
    lime_df.to_csv('outputs/lime_explanations.csv', index=False)
    print(f"\n   ✓ Saved: lime_explanations.csv")
    
    # 4. Save HTML visualizations for top examples
    print("\n4. Saving HTML visualizations for sample predictions...")
    
    Path("outputs/lime_html").mkdir(parents=True, exist_ok=True)
    
    # Get top 5 high-risk predictions
    high_risk_samples = lime_df[lime_df['prediction'] == 1].nlargest(5, 'prediction_proba')
    
    # Get top 5 low-risk predictions
    low_risk_samples = lime_df[lime_df['prediction'] == 0].nsmallest(5, 'prediction_proba')
    
    saved_html = 0
    
    # Save high-risk examples
    for i, row in high_risk_samples.iterrows():
        try:
            idx = int(row['sample_idx'])
            
            exp = explainer.explain_instance(
                X_test.iloc[idx].values,
                model.predict_proba,
                num_features=15,
                top_labels=1
            )
            
            pred_proba = row['prediction_proba']
            actual = 'High Risk' if row['actual'] == 1 else 'Low Risk'
            
            html_file = f'outputs/lime_html/high_risk_{saved_html + 1}_prob_{pred_proba:.2f}.html'
            exp.save_to_file(html_file)
            saved_html += 1
            
        except Exception as e:
            print(f"   ⚠️  Could not save HTML for high-risk sample: {e}")
    
    # Save low-risk examples
    for i, row in low_risk_samples.iterrows():
        try:
            idx = int(row['sample_idx'])
            
            exp = explainer.explain_instance(
                X_test.iloc[idx].values,
                model.predict_proba,
                num_features=15,
                top_labels=1
            )
            
            pred_proba = row['prediction_proba']
            actual = 'High Risk' if row['actual'] == 1 else 'Low Risk'
            
            html_file = f'outputs/lime_html/low_risk_{i + 1}_prob_{pred_proba:.2f}.html'
            exp.save_to_file(html_file)
            saved_html += 1
            
        except Exception as e:
            print(f"   ⚠️  Could not save HTML for low-risk sample: {e}")
    
    print(f"   ✓ Saved {saved_html} HTML explanations")
    
    # 5. Create summary visualization
    print("\n5. Creating LIME summary visualization...")
    
    try:
        # Aggregate feature importance across all explanations
        feature_importance = {}
        
        for i in range(1, 11):  # Top 10 features
            feat_col = f'lime_feature_{i}'
            weight_col = f'lime_weight_{i}'
            
            if feat_col in lime_df.columns and weight_col in lime_df.columns:
                for feat, weight in zip(lime_df[feat_col], lime_df[weight_col]):
                    if pd.notna(feat) and pd.notna(weight):
                        if feat not in feature_importance:
                            feature_importance[feat] = []
                        feature_importance[feat].append(abs(weight))
        
        # Calculate mean absolute importance
        feature_importance_agg = {
            feat: np.mean(weights) 
            for feat, weights in feature_importance.items()
        }
        
        # Sort and take top 20
        sorted_features = sorted(feature_importance_agg.items(), key=lambda x: x[1], reverse=True)[:20]
        
        if len(sorted_features) > 0:
            features, importances = zip(*sorted_features)
            
            plt.figure(figsize=(10, 8))
            plt.barh(range(len(features)), importances)
            plt.yticks(range(len(features)), features)
            plt.xlabel('Mean Absolute LIME Weight', fontsize=12)
            plt.title('LIME Feature Importance - Top 20 Features', fontsize=14, fontweight='bold')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('outputs/lime_feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            print("   ✓ Saved: lime_feature_importance.png")
            
            # Save aggregated importance
            importance_df = pd.DataFrame({
                'feature': features,
                'mean_abs_weight': importances
            })
            importance_df.to_csv('outputs/lime_feature_importance.csv', index=False)
            print("   ✓ Saved: lime_feature_importance.csv")
        
    except Exception as e:
        print(f"   ⚠️  Could not create summary visualization: {e}")
    
    # 6. Compare LIME with model's feature importance
    print("\n6. Comparing LIME with model feature importance...")
    
    try:
        if hasattr(model, 'feature_importances_'):
            model_importance = pd.DataFrame({
                'feature': feature_names,
                'model_importance': model.feature_importances_
            }).sort_values('model_importance', ascending=False)
            
            # Merge with LIME importance
            if len(sorted_features) > 0:
                lime_importance_df = pd.DataFrame(sorted_features, columns=['feature', 'lime_importance'])
                
                comparison = model_importance.merge(
                    lime_importance_df, 
                    on='feature', 
                    how='outer'
                ).fillna(0)
                
                comparison.to_csv('outputs/lime_vs_model_importance.csv', index=False)
                print("   ✓ Saved: lime_vs_model_importance.csv")
                
                # Create comparison plot
                top_features = comparison.nlargest(15, 'model_importance')
                
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
                
                # Model importance
                ax1.barh(range(len(top_features)), top_features['model_importance'])
                ax1.set_yticks(range(len(top_features)))
                ax1.set_yticklabels(top_features['feature'])
                ax1.set_xlabel('Model Feature Importance', fontsize=11)
                ax1.set_title('Model Feature Importance', fontsize=12, fontweight='bold')
                ax1.invert_yaxis()
                
                # LIME importance
                ax2.barh(range(len(top_features)), top_features['lime_importance'])
                ax2.set_yticks(range(len(top_features)))
                ax2.set_yticklabels(top_features['feature'])
                ax2.set_xlabel('LIME Mean Absolute Weight', fontsize=11)
                ax2.set_title('LIME Feature Importance', fontsize=12, fontweight='bold')
                ax2.invert_yaxis()
                
                plt.suptitle('Feature Importance Comparison: Model vs LIME', 
                           fontsize=14, fontweight='bold')
                plt.tight_layout()
                plt.savefig('outputs/lime_vs_model_comparison.png', dpi=300, bbox_inches='tight')
                plt.close()
                
                print("   ✓ Saved: lime_vs_model_comparison.png")
        
    except Exception as e:
        print(f"   ⚠️  Could not create comparison: {e}")
    
    # 7. Summary statistics
    print("\n" + "=" * 60)
    print("LIME EXPLANATION SUMMARY")
    print("=" * 60)
    
    print(f"\nTotal explanations generated: {len(lime_df)}")
    print(f"High risk predictions: {(lime_df['prediction'] == 1).sum()}")
    print(f"Low risk predictions: {(lime_df['prediction'] == 0).sum()}")
    print(f"\nAverage prediction probability:")
    print(f"  High risk class: {lime_df[lime_df['prediction'] == 1]['prediction_proba'].mean():.3f}")
    print(f"  Low risk class: {lime_df[lime_df['prediction'] == 0]['prediction_proba'].mean():.3f}")
    
    if len(sorted_features) > 0:
        print(f"\nTop 10 most important features (by LIME):")
        for i, (feat, imp) in enumerate(sorted_features[:10], 1):
            print(f"  {i:2d}. {feat:40s} {imp:.4f}")
    
    print("\n" + "=" * 60)
    print("LIME ANALYSIS COMPLETE ✅")
    print("=" * 60)
    
    print("\nOutputs saved to:")
    print("  - outputs/lime_explanations.csv (for Power BI)")
    print("  - outputs/lime_html/ (interactive HTML explanations)")
    print("  - outputs/lime_feature_importance.png (visualization)")
    print("  - outputs/lime_vs_model_comparison.png (comparison chart)")
    
    print("\nNext steps:")
    print("  python src/export_for_powerbi.py")
    
    return lime_df, explainer

if __name__ == "__main__":
    lime_df, explainer = generate_lime_explanations(n_samples=100)