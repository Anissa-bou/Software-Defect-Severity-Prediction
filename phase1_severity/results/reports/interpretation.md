# Results Analysis

## Experimental Protocol

- Dataset composed of 6,325 Java classes from 17 PROMISE project versions.
- Three severity categories: HEALTHY (0 bugs), SLIGHTLY_DEFECTED (1–2 bugs), and SERIOUSLY_DEFECTED (more than 2 bugs).
- Logistic Regression classifier using the One-vs-Rest strategy.
- Stratified 10-fold cross-validation with `shuffle=True` and `random_state=42`.
- The same cross-validation splits are used for all four feature configurations to ensure a fair comparison.
- The model uses `LogisticRegression(solver="lbfgs", max_iter=5000, C=1.0)`, without class weighting.
- Missing values are imputed using the median, and features are standardized using `StandardScaler`. Both operations are performed within a pipeline and fitted exclusively on the training data of each fold to prevent data leakage.
- The `bug_count` variable is used only to define the severity categories and is excluded from the model input features.
- 95% confidence intervals are estimated using percentile bootstrap resampling of the 10 fold-level scores, with 1,000 repetitions.

## Results

| Configuration | Mean AUC-OVR | Mean Macro-F1 | Mean Accuracy |
|---|---:|---:|---:|
| CK/MOOD — 20 traditional metrics | 0.7286 | 0.4469 | 0.6225 |
| DEX — 10 DEX metrics | 0.7197 | 0.4028 | 0.6111 |
| Selected — 20 traditional + 6 DEX metrics | 0.7501 | 0.4825 | 0.6375 |
| Full — 30 metrics | 0.7503 | 0.4842 | 0.6379 |

Detailed means, standard deviations, and confidence intervals are available in `performance_summary.csv`.

## Interpretation

The DEX configuration, which relies exclusively on the ten DEX metrics, achieves lower performance than CK/MOOD across all three evaluation metrics. In particular, its Macro-F1 is 0.4028, compared with 0.4469 for CK/MOOD. These results indicate that the DEX metrics, when used independently, do not outperform traditional object-oriented metrics under the experimental setting considered.

In contrast, combining six DEX metrics with the CK/MOOD configuration improves all three evaluation metrics. The Selected configuration achieves an AUC-OVR of 0.7501, a Macro-F1 of 0.4825, and an accuracy of 0.6375. This improvement suggests that the selected DEX metrics provide complementary information when combined with traditional object-oriented metrics.

The Full configuration achieves the highest mean scores, with an AUC-OVR of 0.7503, a Macro-F1 of 0.4842, and an accuracy of 0.6379. However, the differences compared with Selected are very small. Therefore, the results do not indicate a substantial advantage from using all ten DEX metrics rather than the six included in Selected.

Macro-F1 is particularly relevant in this experiment because it gives equal weight to the three severity categories, regardless of their support. It therefore complements accuracy, which can be more strongly influenced by the majority class.

## Class Distribution and Model Limitations

The class distribution in the dataset is as follows:

- HEALTHY: 3,693 classes (58.4%).
- SLIGHTLY_DEFECTED: 2,089 classes (33.0%).
- SERIOUSLY_DEFECTED: 543 classes (8.6%).

This distribution reveals an imbalance among the three categories. HEALTHY is the majority class, whereas SERIOUSLY_DEFECTED is substantially less represented. This imbalance should be considered when interpreting the classification results, particularly for the minority classes. Furthermore, the classifier is trained without class weighting.

For the Full configuration, the confusion matrix shows that 109 out of 543 SERIOUSLY_DEFECTED classes are correctly classified, corresponding to a recall of approximately 20.1%. Thus, despite the overall performance achieved, the model has difficulty identifying classes with the highest severity level.

These observations highlight differences in the model's ability to recognize the three categories. HEALTHY classes are generally more effectively identified, whereas detecting SERIOUSLY_DEFECTED classes remains a major limitation of the approach. This emphasizes the importance of examining class-wise performance in addition to aggregate evaluation metrics.

## Statistical Tests

### Mann–Whitney U Test

The Mann–Whitney U test is applied separately to each of the three classes using a One-vs-Rest approach.

For each class, the predicted probabilities assigned to that class are compared between two groups: observations that actually belong to the target class and observations belonging to the other two classes.

The alternative hypothesis assumes that predicted probabilities are generally higher for observations that truly belong to the target class.

The three resulting p-values for each configuration are adjusted using the Holm correction to account for multiple comparisons. This test evaluates the model's ability to assign higher probabilities to observations belonging to each class, but it does not directly compare the different feature configurations.

### Wilcoxon Signed-Rank Test

The Wilcoxon signed-rank test is used to compare the performance of each feature configuration against CK/MOOD, which serves as the baseline configuration.

Comparisons are performed separately for AUC-OVR and Macro-F1 using the scores obtained across the ten cross-validation folds. Since the same folds are used for all configurations, the comparisons are paired.

The p-values are adjusted using the Holm correction, separately for AUC-OVR and Macro-F1.

These tests help determine whether the observed performance differences between configurations are statistically significant. However, the results should be interpreted cautiously because scores obtained from different folds in cross-validation are not fully independent.
