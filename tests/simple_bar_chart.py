import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

# df = pd.read_csv('drinks.csv')
data = {"iteration": [0,5,10,15], "non hex number": [105,61,53,39]}

df = pd.DataFrame(data)

spirit_top = df["non hex number"]
colors = ['grey' if (s > min(spirit_top)) else 'red' for s in spirit_top]

fig, ax = plt.subplots(figsize=(10, 5))
sns.set_style('white')
ax=sns.barplot(x='iteration', y='non hex number',
               data=df, palette=colors)
# plt.title('Non Hex Number Over Iteration', fontsize=30)
plt.title(None)
plt.xlabel(None)
plt.xticks(fontsize=20)
# plt.xticks(None)
# plt.ylabel('Non Hex Cell Number', fontsize=25)
plt.ylabel(None)
# plt.yticks(None)
plt.yticks(fontsize=30)
# ax.text(x=2.5, y=12.3, s='iteration - xx',
#         color='red', size=17, weight='bold')
sns.despine(bottom=True)
ax.grid(False)
ax.tick_params(bottom=False, left=True)
plt.show()
