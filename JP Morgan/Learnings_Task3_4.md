# Learnings from Credit Risk Modeling Tasks (3 & 4)

This document summarizes the key technical and domain-specific learnings from the tasks performed on the loan dataset.

## 1. Task 3: Predicting Probability of Default (PD) and Expected Loss (EL)

### Domain Learnings:
- **Risk Metrics**: Reaffirmed the foundational credit risk formula: $EL = PD \times EAD \times LGD$.
- **Model Selection**: Logistic Regression serves as a strong baseline for binary classification (default vs. no-default) due to its interpretability. Random Forest, however, often provides slightly better non-linear separation (ROC AUC ~0.999), helping to identify complex risk patterns.
- **Feature Importance**: Identifying which features (e.g., FICO score, total debt, income) most significantly impact the probability of default is crucial for building a risk-aware lending strategy.

### Technical Learnings:
- **Variable Shadowing**: A critical coding lesson was encountered when the name `pd` (standard alias for Pandas) was used as a variable name for "Probability of Default". This led to an `AttributeError` when trying to call `pd.Series()` later. 
- **Best Practice**: Always use distinct variable names (e.g., `pd_val` or `prob_default`) to avoid shadowing essential libraries.

## 2. Task 4: FICO Score Quantization (Credit Rating Map)

### Domain Learnings:
- **Quantization/Discretization**: Continuous data like FICO scores (400-850) are often more useful when grouped into discrete "Ratings" (1-10) for business decisions and regulatory reporting.
- **Log-Likelihood Maximization**: Using log-likelihood for bucketing ensures that the resulting groups are statistically distinct. It optimizes the boundaries such that the probability of default within each bucket is as homogeneous as possible.
- **Monotonicity**: A key requirement for a valid credit rating scale is that the probability of default should strictly increase as the rating gets worse (Rating 1 -> Rating 10). Our DP-based quantization achieved this perfectly.

### Technical Learnings:
- **Dynamic Programming (DP)**: Solving the bucketing problem using DP allowed us to find the *globally optimal* boundaries across 10,000 records and 374 unique FICO scores.
- **Computational Efficiency**: By precomputing a log-likelihood table for all possible FICO ranges, the subsequent DP solution became significantly faster than a brute-force approach.
- **Mapping Ranges**: Carefully handling boundary conditions (inclusive vs. exclusive) is essential when creating mapping tables to ensure no data point is missed or double-counted.

## Summary of Results
- **Task 3**: Successfully built a model to estimate loss on individual loans.
- **Task 4**: Created a robust 10-tier credit rating system where Rating 1 (753-850) has a ~3.2% default rate and Rating 10 (408-519) has a ~66% default rate.
