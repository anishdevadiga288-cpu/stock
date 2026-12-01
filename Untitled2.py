#!/usr/bin/env python
# coding: utf-8

# In[2]:


import pandas as pd


# In[3]:


df=pd.read_csv("C:\\Users\\Dell\\Downloads\\IMDB Dataset.csv.zip")


# In[4]:


df.head()


# In[5]:


df.shape


# In[6]:


df.info()


# In[7]:


df.describe()


# In[8]:


df.isnull().sum()


# In[9]:


sns.histplot(df["sentiment"])


# In[ ]:





# In[ ]:





# In[10]:


import matplotlib.pyplot as plt
import seaborn as sns
sns.histplot(data=df,x='sentiment')
plt.title("max heart rate vs disease")
plt.xlabel("heart disease(0=no,1=yes)")
plt.ylabel("max heart rate")
plt.show()


# In[ ]:





# In[11]:


plt.figure(figsize=(8,5))

sns.countplot(data=df, x="sentiment")

plt.title("Review Length vs Sentiment")
plt.xlabel("Movie Review Sentiment")
plt.ylabel("Review Length (Words)")

plt.show()


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




