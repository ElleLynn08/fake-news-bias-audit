#!/usr/bin/env python
# coding: utf-8

# In[4]:


get_ipython().system('pip install pandas')


# In[9]:


import pandas as pd

# Load datasets (without 'Data/' in front)
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")
wel_fake_df = pd.read_csv("WELFake_Dataset.csv")

# Display first few rows
fake_df.head()


# In[10]:


print("Fake News Data:")
display(fake_df.head())


# In[11]:


print("True News Data:")
display(true_df.head())


# In[12]:


print("WELFake Dataset:")
display(wel_fake_df.head())


# In[13]:


print("Missing values in Fake News dataset:")
display(fake_df.isnull().sum())

print("Missing values in True News dataset:")
display(true_df.isnull().sum())

print("Missing values in WELFake dataset:")
display(wel_fake_df.isnull().sum())


# In[44]:


wel_fake_df = wel_fake_df.drop(columns=["Unnamed"])


# In[15]:


print(wel_fake_df.columns)


# In[46]:


wel_fake_df = wel_fake_df.drop(columns=["Unnamed: 0"])


# In[17]:


print(wel_fake_df.columns)


# In[18]:


# Drop rows where 'text' is missing
wel_fake_df = wel_fake_df.dropna(subset=['text'])

# Fill missing 'title' values with 'Unknown' in a safer way
wel_fake_df.loc[:, 'title'] = wel_fake_df['title'].fillna("Unknown")


# In[19]:


print("Missing values in WELFake dataset after cleaning:")
display(wel_fake_df.isnull().sum())


# In[20]:


# Check for duplicates in each dataset
print("Duplicate rows in Fake News dataset:", fake_df.duplicated().sum())
print("Duplicate rows in True News dataset:", true_df.duplicated().sum())
print("Duplicate rows in WELFake dataset:", wel_fake_df.duplicated().sum())


# In[21]:


# Remove duplicates from all datasets
fake_df = fake_df.drop_duplicates()
true_df = true_df.drop_duplicates()
wel_fake_df = wel_fake_df.drop_duplicates()

# Verify that duplicates are gone
print("Duplicate rows in Fake News dataset after cleaning:", fake_df.duplicated().sum())
print("Duplicate rows in True News dataset after cleaning:", true_df.duplicated().sum())
print("Duplicate rows in WELFake dataset after cleaning:", wel_fake_df.duplicated().sum())


# In[22]:


# Check dataset dimensions
print("Fake News Dataset Shape:", fake_df.shape)
print("True News Dataset Shape:", true_df.shape)
print("WELFake Dataset Shape:", wel_fake_df.shape)


# In[24]:


import matplotlib.pyplot as plt

# Count occurrences in each dataset
fake_count = len(fake_df)
true_count = len(true_df)

# WELFake dataset labels (1 = Fake, 0 = True)
wel_fake_counts = wel_fake_df['label'].value_counts()

# Bar plot
plt.figure(figsize=(6,4))
plt.bar(["Fake News (Fake.csv)", "True News (True.csv)", "Fake in WELFake", "True in WELFake"], 
        [fake_count, true_count, wel_fake_counts[1], wel_fake_counts[0]], 
        color=['red', 'blue', 'red', 'blue'])

plt.title("Class Distribution in Datasets")
plt.ylabel("Number of Articles")
plt.xticks(rotation=15)
plt.show()


# In[26]:


import os
print(os.listdir())  # Lists all files in the current directory



# In[27]:


import pandas as pd

# Load datasets without 'Data/' in front
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")
wel_fake_df = pd.read_csv("WELFake_Dataset.csv")



# In[29]:


# Ensure all text values are strings before applying len()
fake_df['text_length'] = fake_df['text'].astype(str).apply(len)
true_df['text_length'] = true_df['text'].astype(str).apply(len)
wel_fake_df['text_length'] = wel_fake_df['text'].astype(str).apply(len)


# Verify
print(fake_df[['text', 'text_length']].head())
print(true_df[['text', 'text_length']].head())
print(wel_fake_df[['text', 'text_length']].head())


# In[30]:


import seaborn as sns
import matplotlib.pyplot as plt

# Set figure size
plt.figure(figsize=(10,6))

# Plot distributions
sns.histplot(fake_df['text_length'], color='red', label="Fake News", kde=True, bins=50, alpha=0.6)
sns.histplot(true_df['text_length'], color='blue', label="True News", kde=True, bins=50, alpha=0.6)
sns.histplot(wel_fake_df['text_length'], color='green', label="WELFake News", kde=True, bins=50, alpha=0.6)

# Titles and labels
plt.title("Distribution of Text Lengths in News Articles")
plt.xlabel("Text Length (Character Count)")
plt.ylabel("Density")
plt.legend()
plt.show()




# In[31]:


# Check longest articles
print("Longest Fake News Article:\n", fake_df.loc[fake_df['text_length'].idxmax(), 'text'])
print("\nLongest True News Article:\n", true_df.loc[true_df['text_length'].idxmax(), 'text'])
print("\nLongest WELFake Article:\n", wel_fake_df.loc[wel_fake_df['text_length'].idxmax(), 'text'])


# In[47]:


from langdetect import detect
from langdetect.lang_detect_exception import LangDetectException

# Function to detect language, handling errors
def detect_language(text):
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"

# Apply language detection to the 'text' column in WELFake dataset
wel_fake_df['language'] = wel_fake_df['text'].astype(str).apply(detect_language)

# Check the language distribution
print(wel_fake_df['language'].value_counts())



# In[48]:


print("Language detection complete!")



# In[8]:


from IPython.display import display

print("Language Distribution:")
display(wel_fake_df['language'].value_counts())

# Display a few non-English articles
non_english_articles = wel_fake_df[wel_fake_df['language'] != 'en']
print("\nSample of Non-English Articles:")
display(non_english_articles[['text', 'language']].head())



# In[36]:


import langdetect
print("Langdetect is installed and working!")


# In[37]:


import sys
print(sys.executable)


# In[2]:


get_ipython().system('pip install langdetect')


# In[38]:


import sys
print(sys.executable)


# In[11]:


print(wel_fake_df['text'].head(10))


# In[12]:


sample_text = "This is a test sentence."
print(detect_language(sample_text))


# In[13]:


print(wel_fake_df['text'].isna().sum())  # Check for missing values
print((wel_fake_df['text'].str.strip() == '').sum())  # Check for empty strings


# In[14]:


wel_fake_df_subset = wel_fake_df.head(10).copy()
wel_fake_df_subset['language'] = wel_fake_df_subset['text'].astype(str).apply(detect_language)
print(wel_fake_df_subset[['text', 'language']])


# In[40]:


wel_fake_df['language'] = wel_fake_df['text'][:100].astype(str).apply(detect_language)
print(wel_fake_df['language'].value_counts())


# In[41]:


print("Code is running!")



# In[42]:


wel_fake_df['language'] = wel_fake_df['text'].astype(str).apply(detect_language)
print(wel_fake_df['language'].value_counts())


# In[43]:


non_english_articles = wel_fake_df[wel_fake_df['language'] != 'en']
display(non_english_articles[['text', 'language']].head(10))


# In[ ]:




