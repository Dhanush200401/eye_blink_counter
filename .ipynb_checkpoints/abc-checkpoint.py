import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load dataset (after converting PDF to Excel/CSV manually)
df = pd.read_excel("abc.xlsx")

# Rename columns for clarity
df = df.rename(columns={
    "1": "Test1_W1", "2": "Test1_W2",
    "3": "Test2_W1", "4": "Test2_W2",
    "5": "Test3_W1", "6": "Test3_W2"
})

# 2. Melt data for easier plotting
melted = df.melt(id_vars=["group", "age"], 
                 value_vars=["Test1_W1","Test1_W2","Test2_W1","Test2_W2","Test3_W1","Test3_W2"],
                 var_name="Test_Week", value_name="Score")

# Split into test and week
melted["Test"] = melted["Test_Week"].str.extract(r'(Test\d)')
melted["Week"] = melted["Test_Week"].str.extract(r'(W\d)')

# 3. Group averages
avg_scores = melted.groupby(["group","Test","Week"])["Score"].mean().reset_index()

# 4. Plot: Line chart showing Week1 vs Week2 per group
plt.figure(figsize=(10,6))
sns.lineplot(data=avg_scores, x="Week", y="Score", hue="group", style="Test", markers=True, dashes=False)
plt.title("Group-wise Comparison of Test Scores (Week1 vs Week2)")
plt.ylabel("Average Score")
plt.show()

# 5. Bar chart: Compare groups in each test
plt.figure(figsize=(10,6))
sns.barplot(data=avg_scores, x="Test", y="Score", hue="group")
plt.title("Group 1 vs Group 2 - Average Scores Across Tests")
plt.ylabel("Average Score")
plt.show()

# 6. Improvement per group
improvement = avg_scores.pivot_table(index=["group","Test"], columns="Week", values="Score").reset_index()
improvement["Improvement"] = improvement["W2"] - improvement["W1"]
print(improvement)
