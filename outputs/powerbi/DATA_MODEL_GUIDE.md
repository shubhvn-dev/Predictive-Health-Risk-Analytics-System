# Power BI Data Model Guide

## Tables Created

1. Fact_Predictions (648 records)
2. Fact_SHAP_Values (13,608 records)
3. Dim_Counties (3,240 counties)
4. Dim_Features (21 features)
5. Summary_Stats (6 metrics)

## Relationships

Create these in Power BI Model View:

1. Fact_Predictions[county_fips] -> Dim_Counties[county_fips]
2. Fact_SHAP_Values[county_fips] -> Dim_Counties[county_fips]
3. Fact_SHAP_Values[feature_name] -> Dim_Features[feature]

## Key DAX Measures

Average Risk Score = AVERAGE(Fact_Predictions[risk_score])

High Risk Percent = 
DIVIDE(
    COUNTROWS(FILTER(Fact_Predictions, Fact_Predictions[risk_category] = "High Risk")),
    COUNTROWS(Fact_Predictions)
)

Top Risk Factor = 
TOPN(1, 
    SUMMARIZE(Fact_SHAP_Values, Dim_Features[feature], 
    "Impact", AVERAGE(Fact_SHAP_Values[abs_shap_value])),
    [Impact], DESC
)

## Dashboard Pages

Page 1: Executive Overview
- KPI cards, map, risk distribution

Page 2: SHAP Analysis
- Feature importance, dependence plots

Page 3: County Details
- Drill-through, waterfall charts

Page 4: Geographic Analysis
- Maps, regional comparisons
