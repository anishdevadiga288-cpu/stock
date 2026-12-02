#!/usr/bin/env python
# coding: utf-8

# ---
# ## step 1- understand the problem
# | Question | answer|
# |---|---|
# | target (what we predict) | **detect** Best crop to grow)**|
# | task|**regression**– predicts the crop name (categorical output) |
# | features (clues) | Nitrogen (N), Phosphorus (P), Potassium (K), temperature, humidity, pH, rainfall|
# | measure |**MAE** Accuracy, Precision, Recall and F1-score |
# | User |Farmers who want to select the best crop based on soil and weather conditions |

# In[48]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re
sns.set_style("whitegrid")


# In[49]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\Crop_recommendation.csv")
print(df.shape)
df.head()


# In[50]:


df.info()
print("\nmissing values:\n",df.isnull().sum())
print("\nduplicate values:\n",df.duplicated().sum())
df.describe()


# In[51]:


sns.histplot(df["rainfall"],bins=40,kde=True)
plt.title("yearly rainfall ($)")
plt.show()


# In[53]:


sns.boxplot(data=df, x="N", y="rainfall")
plt.title("charges: n vs rainfall")
plt.show()
print(df.groupby("N")["rainfall"].mean().round(0))


# In[46]:


sns.scatterplot(data=df,x="N", y="humidity", hue="rainfall", alpha=0.7)
plt.title("age vs charges, coloured by smoking")
plt.show()


# In[47]:


sns.heatmap(df.select_dtypes("number").corr(),annot=True,fmt=".2f",cmap="coolwarm")
plt.title("rainfallss between ")
plt.show()


# In[34]:


df=df.drop_duplicates()
print(df.shape)


# In[35]:


df_encoded=pd.get_dummies(df,drop_first=True,dtype=int)
df_encoded.head()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




