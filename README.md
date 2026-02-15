## Best Results (So Far)

| Notebook / Approach              | Public LB Score |
|----------------------------------|-----------------|
| `models/extra_trees/extra_trees_k_fold.ipynb`             | **0.899720369**   |
| `models/NN/nn_optuna.py`             | 0.894612195   |
| `models/stacking/stacking_pipeline.ipynb`             | 0.890866102   |
| `models/extra_trees.ipynb`             | 0.890852035   |
| `models/random_forest/random_forest_k_fold.ipynb`             | 0.889257316   |
| `models/logistic_regressor.ipynb`        | 0.871458891     |

# Initial Obs. after EDA

* Total 39 cols in train_df and 38 in test_df (minus the "Target" column)
```
['ID', 'country', 'owner_age', 'attitude_stable_business_environment',
        'attitude_worried_shutdown', 'compliance_income_tax',
        'perception_insurance_doesnt_cover_losses',
        'perception_cannot_afford_insurance', 'personal_income',
        'business_expenses', 'business_turnover', 'business_age_years',
        'motor_vehicle_insurance', 'has_mobile_money',
        'current_problem_cash_flow', 'has_cellphone', 'owner_sex',
        'offers_credit_to_customers', 'attitude_satisfied_with_achievement',
        'has_credit_card', 'keeps_financial_records',
        'perception_insurance_companies_dont_insure_businesses_like_yours',
        'perception_insurance_important', 'has_insurance',
        'covid_essential_service', 'attitude_more_successful_next_year',
        'problem_sourcing_money', 'marketing_word_of_mouth', 'has_loan_account',
        'has_internet_banking', 'has_debit_card', 'future_risk_theft_stock',
        'business_age_months', 'medical_insurance', 'funeral_insurance',
        'motivation_make_more_money', 'uses_friends_family_savings',
        'uses_informal_lender', 'Target']
```

* 6 Numeric columns: ['owner_age', 'personal_income', 'business_expenses', 'business_turnover', 'business_age_years', 'business_age_months'];
rest are categorical.

* Class imbalance is there (ratio exceeding **1.5 : 1**)
```
Target Proportions:
Target
High      0.048867
Low       0.652942
Medium    0.298191
```

* Missing Value Analysis
Train Set:
![Model Architecture](images/train_set_missingValues.png)

Test Set:
![Model Architecture](images/test_set_missingValues.png)

* There is no imbalance in country distribution.

# Obs after Training

* Training tree models on top-20 feature in (rf and xtra-trees) are not showing *significant* improvement in LB score, in fact showing a drop in LB score for xtra-trees (and 0.2% inc in rf).