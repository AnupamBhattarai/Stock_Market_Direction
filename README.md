# Stock Market Direction Prediction: Logistic Regression vs Decision Tree

## 1. Overview

This project predicts whether the S&P 500 will go Up or Down on a given day using the year, the previous five days' returns and trading volume.

It compares two classification models: Logistic Regression (a statistical model) and Decision Tree (a machine learning model) to evaluate whether the more flexible machine learning approach performs better.

## 2. Dataset

The analysis uses the `Smarket` dataset from the `ISLR2` R package. It has 1,250 daily observations from 2001 to 2005, with no missing values.

### Variables

| Variable | Meaning |
|---|---|
| Year | Year in which the observation was recorded |
| Lag1–Lag5 | Percentage returns of the S&P 500 over the previous five days |
| Volume | Number of shares traded (in billions) |
| Today | Percentage return on the current day |
| Direction | Market direction, classified as Down or Up |

The target variable is `Direction`. The predictors used in both models are `Year`, `Lag1`–`Lag5` and `Volume`. `Today` is excluded from the models because `Direction` is Up when `Today` is greater than zero, so it directly determines the outcome.

## 3. Exploratory Data Analysis

### Class Distribution

The dataset contains 602 Down days (48.16%) and 648 Up days (51.84%), so the classes are fairly balanced. The bar plot shows this distribution.

[Class distribution](Class_distribution.pdf)

### Predictor Distributions

Histograms are used to visualize the distributions of the five lag variables and trading volume.

[Histograms of Lag Variables and Volume](Histograms.pdf)

Boxplots compare each predictor between Up and Down days, with the Wilcoxon test P value shown for each one.

[Boxplots of Lag Variables and Volume](Boxplots.pdf)

The boxplot of `Today` by `Direction` shows why `Today` cannot be used as a predictor: the split between Up and Down is exactly at zero.

[Boxplot of Today](Boxplot_Today.pdf)

### Correlation Analysis

The correlation matrix was used to examine relationships between the numerical variables and identify potential multicollinearity among predictors.

```text
          Year    Lag1    Lag2    Lag3    Lag4    Lag5   Volume   Today
Year     1.000   0.030   0.031   0.033   0.036   0.030    0.539   0.030
Lag1     0.030   1.000  -0.026  -0.011  -0.003  -0.006    0.041  -0.026
Lag2     0.031  -0.026   1.000  -0.026  -0.011  -0.004   -0.043  -0.010
Lag3     0.033  -0.011  -0.026   1.000  -0.024  -0.019   -0.042  -0.002
Lag4     0.036  -0.003  -0.011  -0.024   1.000  -0.027   -0.048  -0.007
Lag5     0.030  -0.006  -0.004  -0.019  -0.027   1.000   -0.022  -0.035
Volume   0.539   0.041  -0.043  -0.042  -0.048  -0.022    1.000   0.015
Today    0.030  -0.026  -0.010  -0.002  -0.007  -0.035    0.015   1.000
```

The lag variables show relatively weak correlations with one another, suggesting limited linear relationships among these predictors. `Year` and `Volume` are moderately correlated (0.539).

## 4. Model Implementation

Two classification models were trained using the same predictor variables.

### Logistic Regression

Logistic Regression was implemented using R's `glm()` function with a binomial family. It estimates the probability of the market moving Up or Down. In the model fitted on the training data, only `Year` was statistically significant (P = 0.011). None of the lag variables or `Volume` were significant. `Year` reflects a time trend in the data, so it cannot be relied on to predict future days.

### Decision Tree

The Decision Tree model was implemented using the `rpart()` function. It classifies market direction by recursively splitting the data based on predictor variables.

### Decision Tree Visualization

The following plot illustrates the decision rules learned by the Decision Tree model.

[Decision Tree](Decision_Tree.pdf)

## 5. Model Evaluation

### Leave One Year Out

To check how much the logistic model's performance is inflated by testing on the data it was trained on, the model was also fitted leaving out one year at a time and predicting for the year left out. `Year` is omitted from these models, since the left-out year is a value the model has never seen. The ROC curves compare the in-sample fit with the out-of-sample predictions.

[In-sample vs Out-of-sample ROC](ROC_Sample.pdf)

| | AUC |
|---|---:|
| In-sample | 0.5387 |
| Out-of-sample | 0.4710 |

### Validation Data

The dataset was divided into 80% training data and 20% validation data. Both models used a probability cutoff of 0.5 to classify market direction.

The models were evaluated using:
- **Accuracy:** Overall proportion of correct predictions.
- **Sensitivity:** Ability to correctly identify Up movements.
- **Specificity:** Ability to correctly identify Down movements.
- **AUC:** Ability to distinguish between Up and Down movements across different classification thresholds.

The baseline accuracy from always predicting the majority class (Up) is 51.81%.

### Performance Comparison

| Metric | Logistic Regression | Decision Tree |
|---|---:|---:|
| Cutoff | 0.5 | 0.5 |
| True Negatives (TN) | 44 | 50 |
| False Positives (FP) | 76 | 70 |
| False Negatives (FN) | 39 | 44 |
| True Positives (TP) | 90 | 85 |
| Accuracy | 53.82% | 54.22% |
| Sensitivity | 69.77% | 65.89% |
| Specificity | 36.67% | 41.67% |
| AUC | 0.5463 | 0.5255 |
| AUC 95% CI | 0.4743–0.6184 | 0.4576–0.5934 |

### ROC Curve Comparison

The ROC curves compare the performance of both models across different classification thresholds.

[ROC Curve](ROC_curve.pdf)

## 6. Conclusion

On the validation data, the Decision Tree had slightly higher accuracy (54.22% vs 53.82%) and specificity, while Logistic Regression had higher sensitivity and a slightly higher AUC (0.5463 vs 0.5255). These differences are small, and the 95% confidence intervals for both AUC values include 0.5, so neither model can be said to separate Up and Down days better than chance. Both accuracies are only 2 to 3 percentage points above the majority class baseline of 51.81%.

The leave one year out check supports this. The in-sample AUC of 0.5387 drops to 0.4710 when predicting a year the model has not seen, which is below 0.5. The apparent skill of the logistic model therefore comes from fitting the data it was trained on, not from real predictive ability. Overall, neither model demonstrated strong predictive performance, which is consistent with the idea that daily stock market direction is very hard to predict from past returns and volume.


## Installation and Requirements

This project was developed using R.

The following packages are required:

- ISLR2
- caret
- rpart
- rpart.plot
- pROC
- rms

Install the required packages using:

```r
install.packages(c(
  "ISLR2",
  "caret",
  "rpart",
  "rpart.plot",
  "pROC",
  "rms"
))
```

After installing the packages, open the RStudio project and run `stock_market_direction.R`. The plots are saved as pdf files in the project folder.