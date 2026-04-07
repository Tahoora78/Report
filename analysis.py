import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd


df = pd.read_csv('Scores.csv', sep=';')

df = df.drop(df.columns[0], axis=1)

df['score'] = df['score'].astype(str).str.replace(',', '.').astype(float)

pivot_df = df.pivot(index='student_id', columns='subject', values='score').reset_index()
pivot_df.columns.name = None
pivot_df = pivot_df.rename(columns={'math': 'math_score', 'language': 'lang_score'})

student_info = df[['student_id', 'gender', 'parental.level.of.education']].drop_duplicates()
pivot_df = pivot_df.merge(student_info, on='student_id')

print("Missing values in each column:")
print(pivot_df.isnull().sum())
print("\n")

# =============================================================================
# 2. Descriptive analysis
# =============================================================================

print("=" * 60)
print("DESCRIPTIVE STATISTICS")
print("=" * 60)

# Overall summary
print("\n--- Overall scores ---")
print(pivot_df[['math_score', 'lang_score']].describe())

# By gender
print("\n--- Math scores by gender ---")
print(pivot_df.groupby('gender')['math_score'].describe())
print("\n--- Language scores by gender ---")
print(pivot_df.groupby('gender')['lang_score'].describe())

# By parental education level (ordinal: high school < associate < bachelor < master)
edu_order = ["high school", "associate's degree", "bachelor's degree", "master's degree"]
pivot_df['parental.level.of.education'] = pd.Categorical(pivot_df['parental.level.of.education'],
                                                          categories=edu_order, ordered=True)

print("\n--- Math scores by parental education ---")
print(pivot_df.groupby('parental.level.of.education')['math_score'].describe())
print("\n--- Language scores by parental education ---")
print(pivot_df.groupby('parental.level.of.education')['lang_score'].describe())

# =============================================================================
# 3. Statistical graphic: Boxplots comparing scores by gender and by education
# =============================================================================

# Create a figure with two subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Distribution of Test Scores', fontsize=16)

# Boxplot: Math scores by gender
sns.boxplot(ax=axes[0,0], data=pivot_df, x='gender', y='math_score', palette='Set2')
axes[0,0].set_title('Math Scores by Gender')
axes[0,0].set_ylabel('Math Score')

# Boxplot: Language scores by gender
sns.boxplot(ax=axes[0,1], data=pivot_df, x='gender', y='lang_score', palette='Set2')
axes[0,1].set_title('Language Scores by Gender')
axes[0,1].set_ylabel('Language Score')

# Boxplot: Math scores by parental education
sns.boxplot(ax=axes[1,0], data=pivot_df, x='parental.level.of.education', y='math_score', palette='Set3')
axes[1,0].set_title('Math Scores by Parental Education')
axes[1,0].set_xticklabels(axes[1,0].get_xticklabels(), rotation=45, ha='right')
axes[1,0].set_ylabel('Math Score')

# Boxplot: Language scores by parental education
sns.boxplot(ax=axes[1,1], data=pivot_df, x='parental.level.of.education', y='lang_score', palette='Set3')
axes[1,1].set_title('Language Scores by Parental Education')
axes[1,1].set_xticklabels(axes[1,1].get_xticklabels(), rotation=45, ha='right')
axes[1,1].set_ylabel('Language Score')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('score_distributions.png', dpi=150)
plt.show()
print("\nBoxplot saved as 'score_distributions.png'")

# =============================================================================
# 4. Hypothesis testing: Gender difference
# =============================================================================

print("\n" + "=" * 60)
print("HYPOTHESIS TESTING: GENDER DIFFERENCE")
print("=" * 60)

# Function to check normality (Shapiro-Wilk) and choose test
def test_gender_diff(data, col, group_col='gender'):
    male = data[data[group_col] == 'male'][col]
    female = data[data[group_col] == 'female'][col]
    
    # Normality test (Shapiro-Wilk) on both groups
    _, p_male = stats.shapiro(male)
    _, p_female = stats.shapiro(female)
    alpha = 0.05
    normal = (p_male > alpha) and (p_female > alpha)
    
    if normal:
        # Equal variance test (Levene)
        _, p_levene = stats.levene(male, female)
        equal_var = p_levene > alpha
        stat, p_value = stats.ttest_ind(male, female, equal_var=equal_var)
        test_name = "Independent t-test"
    else:
        stat, p_value = stats.mannwhitneyu(male, female, alternative='two-sided')
        test_name = "Mann-Whitney U test"
    
    return test_name, stat, p_value, male.mean(), female.mean()

# Test for math scores
test_name_math, stat_math, p_math, mean_male_math, mean_female_math = test_gender_diff(pivot_df, 'math_score')
print(f"\n--- Math scores ---")
print(f"Test used: {test_name_math}")
print(f"Male mean = {mean_male_math:.2f}, Female mean = {mean_female_math:.2f}")
print(f"Test statistic = {stat_math:.4f}, p-value = {p_math:.6f}")
if p_math < 0.05:
    print("Conclusion: Statistically significant difference (p < 0.05)")
else:
    print("Conclusion: No statistically significant difference (p >= 0.05)")

# Test for language scores
test_name_lang, stat_lang, p_lang, mean_male_lang, mean_female_lang = test_gender_diff(pivot_df, 'lang_score')
print(f"\n--- Language scores ---")
print(f"Test used: {test_name_lang}")
print(f"Male mean = {mean_male_lang:.2f}, Female mean = {mean_female_lang:.2f}")
print(f"Test statistic = {stat_lang:.4f}, p-value = {p_lang:.6f}")
if p_lang < 0.05:
    print("Conclusion: Statistically significant difference (p < 0.05)")
else:
    print("Conclusion: No statistically significant difference (p >= 0.05)")

# =============================================================================
# 5. Hypothesis testing: Parental education differences
# =============================================================================

print("\n" + "=" * 60)
print("HYPOTHESIS TESTING: PARENTAL EDUCATION")
print("=" * 60)

# Function to test across multiple groups
def test_education_diff(data, col, group_col='parental.level.of.education'):
    groups = [group[col].values for name, group in data.groupby(group_col)]
    # Check normality on all groups (simplified: if any group fails, use Kruskal-Wallis)
    normal = True
    for g in groups:
        if len(g) >= 3:  # Shapiro requires at least 3 observations
            _, p = stats.shapiro(g)
            if p < 0.05:
                normal = False
                break
        else:
            normal = False
            break
    
    if normal:
        # ANOVA
        f_stat, p_value = stats.f_oneway(*groups)
        test_name = "One-way ANOVA"
        # Post-hoc: Tukey HSD
        posthoc = pairwise_tukeyhsd(data[col], data[group_col], alpha=0.05)
        return test_name, f_stat, p_value, posthoc
    else:
        # Kruskal-Wallis
        h_stat, p_value = stats.kruskal(*groups)
        test_name = "Kruskal-Wallis H test"
        # Post-hoc: Dunn test (using Bonferroni correction manually)
        from scipy.stats import ranksums
        # Pairwise Mann-Whitney with Bonferroni correction
        categories = data[group_col].cat.categories
        n_comparisons = len(categories) * (len(categories)-1) // 2
        adjusted_alpha = 0.05 / n_comparisons
        posthoc_results = []
        for i in range(len(categories)):
            for j in range(i+1, len(categories)):
                group1 = data[data[group_col] == categories[i]][col]
                group2 = data[data[group_col] == categories[j]][col]
                _, p_mw = stats.mannwhitneyu(group1, group2, alternative='two-sided')
                reject = p_mw < adjusted_alpha
                posthoc_results.append((categories[i], categories[j], p_mw, reject))
        posthoc = posthoc_results
        return test_name, h_stat, p_value, posthoc

# Test for math scores
test_name_math_edu, stat_math_edu, p_math_edu, posthoc_math = test_education_diff(pivot_df, 'math_score')
print(f"\n--- Math scores across parental education ---")
print(f"Test used: {test_name_math_edu}")
print(f"Test statistic = {stat_math_edu:.4f}, p-value = {p_math_edu:.6f}")
if p_math_edu < 0.05:
    print("Conclusion: Significant differences exist (p < 0.05)")
    print("\nPost-hoc comparisons (p-values, significant if p < 0.05):")
    if test_name_math_edu == "One-way ANOVA":
        print(posthoc_math)
    else:
        for comp in posthoc_math:
            print(f"{comp[0]} vs {comp[1]}: p = {comp[2]:.6f}  {'(significant)' if comp[3] else '(not significant)'}")
else:
    print("Conclusion: No significant differences across groups (p >= 0.05)")

# Test for language scores
test_name_lang_edu, stat_lang_edu, p_lang_edu, posthoc_lang = test_education_diff(pivot_df, 'lang_score')
print(f"\n--- Language scores across parental education ---")
print(f"Test used: {test_name_lang_edu}")
print(f"Test statistic = {stat_lang_edu:.4f}, p-value = {p_lang_edu:.6f}")
if p_lang_edu < 0.05:
    print("Conclusion: Significant differences exist (p < 0.05)")
    print("\nPost-hoc comparisons (p-values, significant if p < 0.05):")
    if test_name_lang_edu == "One-way ANOVA":
        print(posthoc_lang)
    else:
        for comp in posthoc_lang:
            print(f"{comp[0]} vs {comp[1]}: p = {comp[2]:.6f}  {'(significant)' if comp[3] else '(not significant)'}")
else:
    print("Conclusion: No significant differences across groups (p >= 0.05)")

print("\n" + "=" * 60)
print("Analysis complete.")
print("=" * 60)