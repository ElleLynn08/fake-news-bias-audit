#!/usr/bin/env python
# coding: utf-8

# ## Step 1: Data Exploration & Preparation
# In this section, we load the dataset, check for missing values, and apply language detection.
# 
# !pip install pandas
# 

# In[1]:


get_ipython().run_line_magic('matplotlib', 'inline')
import pandas as pd



# In[2]:


import pandas as pd

# Load datasets (without 'Data/' in front)
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")
wel_fake_df = pd.read_csv("WELFake_Dataset.csv")

# Display first few rows
fake_df.head()


# In[3]:


print("Fake News Data:")
display(fake_df.head())


# In[4]:


print("True News Data:")
display(true_df.head())


# In[5]:


print("WELFake Dataset:")
display(wel_fake_df.head())


# In[6]:


print("Missing values in Fake News dataset:")
display(fake_df.isnull().sum())

print("Missing values in True News dataset:")
display(true_df.isnull().sum())

print("Missing values in WELFake dataset:")
display(wel_fake_df.isnull().sum())


# In[7]:


if "Unnamed: 0" in wel_fake_df.columns:
    wel_fake_df = wel_fake_df.drop(columns=["Unnamed: 0"])


# In[8]:


print(wel_fake_df.columns)


# In[9]:


# Drop rows where 'text' is missing
wel_fake_df = wel_fake_df.dropna(subset=['text'])

# Fill missing 'title' values with 'Unknown' in a safer way
wel_fake_df.loc[:, 'title'] = wel_fake_df['title'].fillna("Unknown")


# In[10]:


print("Missing values in WELFake dataset after cleaning:")
display(wel_fake_df.isnull().sum())


# In[11]:


# Check for duplicates in each dataset
print("Duplicate rows in Fake News dataset:", fake_df.duplicated().sum())
print("Duplicate rows in True News dataset:", true_df.duplicated().sum())
print("Duplicate rows in WELFake dataset:", wel_fake_df.duplicated().sum())


# In[12]:


# Remove duplicates from all datasets
fake_df = fake_df.drop_duplicates()
true_df = true_df.drop_duplicates()
wel_fake_df = wel_fake_df.drop_duplicates()

# Verify that duplicates are gone
print("Duplicate rows in Fake News dataset after cleaning:", fake_df.duplicated().sum())
print("Duplicate rows in True News dataset after cleaning:", true_df.duplicated().sum())
print("Duplicate rows in WELFake dataset after cleaning:", wel_fake_df.duplicated().sum())


# In[13]:


# Check dataset dimensions
print("Fake News Dataset Shape:", fake_df.shape)
print("True News Dataset Shape:", true_df.shape)
print("WELFake Dataset Shape:", wel_fake_df.shape)


# In[14]:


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


# In[15]:


import os
print(os.listdir())  # Lists all files in the current directory



# In[16]:


import pandas as pd

# Load datasets without 'Data/' in front
fake_df = pd.read_csv("Fake.csv")
true_df = pd.read_csv("True.csv")
wel_fake_df = pd.read_csv("WELFake_Dataset.csv")



# In[17]:


# Ensure all text values are strings before applying len()
fake_df['text_length'] = fake_df['text'].astype(str).apply(len)
true_df['text_length'] = true_df['text'].astype(str).apply(len)
wel_fake_df['text_length'] = wel_fake_df['text'].astype(str).apply(len)


# Verify
print(fake_df[['text', 'text_length']].head())
print(true_df[['text', 'text_length']].head())
print(wel_fake_df[['text', 'text_length']].head())


# In[18]:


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




# In[19]:


# Check longest articles
print("Longest Fake News Article:\n", fake_df.loc[fake_df['text_length'].idxmax(), 'text'])
print("\nLongest True News Article:\n", true_df.loc[true_df['text_length'].idxmax(), 'text'])
print("\nLongest WELFake Article:\n", wel_fake_df.loc[wel_fake_df['text_length'].idxmax(), 'text'])


# In[20]:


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



# In[21]:


print("Language detection complete!")



# In[22]:


from IPython.display import display

print("Language Distribution:")
display(wel_fake_df['language'].value_counts())

# Display a few non-English articles
non_english_articles = wel_fake_df[wel_fake_df['language'] != 'en']
print("\nSample of Non-English Articles:")
display(non_english_articles[['text', 'language']].head())



# In[23]:


import langdetect
print("Langdetect is installed and working!")


# In[24]:


import sys
print(sys.executable)


# In[25]:


get_ipython().system('pip install langdetect')


# In[26]:


import sys
print(sys.executable)


# In[27]:


print(wel_fake_df['text'].head(10))


# In[28]:


sample_text = "This is a test sentence."
print(detect_language(sample_text))


# In[29]:


print(wel_fake_df['text'].isna().sum())  # Check for missing values
print((wel_fake_df['text'].str.strip() == '').sum())  # Check for empty strings


# In[30]:


wel_fake_df_subset = wel_fake_df.head(10).copy()
wel_fake_df_subset['language'] = wel_fake_df_subset['text'].astype(str).apply(detect_language)
print(wel_fake_df_subset[['text', 'language']])


# In[31]:


wel_fake_df['language'] = wel_fake_df['text'][:100].astype(str).apply(detect_language)
print(wel_fake_df['language'].value_counts())


# In[32]:


print("Code is running!")



# In[33]:


wel_fake_df['language'] = wel_fake_df['text'].astype(str).apply(detect_language)
print(wel_fake_df['language'].value_counts())


# In[34]:


non_english_articles = wel_fake_df[wel_fake_df['language'] != 'en']
display(non_english_articles[['text', 'language']].head(10))


# In[ ]:





# # Step 2: Text Cleaning
# In this section, we preprocess the text data by removing punctuation, converting to lowercase, removing stopwords, and handling special characters.
# 
# 

# In[35]:


import string

# Function to remove punctuation
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))

# Apply function to the 'text' column
fake_df['clean_text'] = fake_df['text'].astype(str).apply(remove_punctuation)
true_df['clean_text'] = true_df['text'].astype(str).apply(remove_punctuation)

# Display a few rows to check the results
display(fake_df[['text', 'clean_text']].head(5))
display(true_df[['text', 'clean_text']].head(5))


# In[36]:


# Convert text to lowercase
fake_df['clean_text'] = fake_df['clean_text'].str.lower()
true_df['clean_text'] = true_df['clean_text'].str.lower()

# Display a few rows to check the results
display(fake_df[['text', 'clean_text']].head(5))
display(true_df[['text', 'clean_text']].head(5))


# In[37]:


get_ipython().system('pip install nltk')


# In[38]:


import nltk
nltk.download('stopwords')


# In[39]:


from nltk.corpus import stopwords
stop_words = set(stopwords.words('english'))
print("Stopwords loaded successfully:", len(stop_words))


# In[40]:


# Function to remove stopwords
def remove_stopwords(text):
    return ' '.join([word for word in text.split() if word.lower() not in stop_words])



# In[41]:


# Ensure clean_text column exists
fake_df['clean_text'] = fake_df['text']
true_df['clean_text'] = true_df['text']

# Now apply stopwords removal function
fake_df['clean_text'] = fake_df['clean_text'].apply(remove_stopwords)
true_df['clean_text'] = true_df['clean_text'].apply(remove_stopwords)

# Display a few rows to check results
display(fake_df[['text', 'clean_text']].head(5))
display(true_df[['text', 'clean_text']].head(5))


# In[42]:


# Display a sample before and after stopwords removal
sample_index = 0  # Change this index to view different samples

print("Original Text:\n")
print(fake_df.loc[sample_index, 'text'])
print("\nCleaned Text (Stopwords Removed):\n")
print(fake_df.loc[sample_index, 'clean_text'])


# In[43]:


get_ipython().system('pip install numpy')


# In[44]:


import numpy as np
print(np.__version__)


# In[45]:


import numpy as np

# Function to calculate word count
def word_count(text):
    return len(text.split())

# Function to calculate unique word count
def unique_word_count(text):
    return len(set(text.split()))

# Function to calculate average sentence length
def avg_sentence_length(text):
    sentences = [s.split() for s in text.split('.') if s.strip() != '']
    return np.mean([len(sentence) for sentence in sentences]) if sentences else 0



# In[46]:


# Apply functions to fake news dataset
fake_df['word_count'] = fake_df['clean_text'].apply(word_count)
fake_df['unique_word_count'] = fake_df['clean_text'].apply(unique_word_count)
fake_df['avg_sentence_length'] = fake_df['clean_text'].apply(avg_sentence_length)

# Apply functions to true news dataset
true_df['word_count'] = true_df['clean_text'].apply(word_count)
true_df['unique_word_count'] = true_df['clean_text'].apply(unique_word_count)
true_df['avg_sentence_length'] = true_df['clean_text'].apply(avg_sentence_length)

# Display some sample rows
display(fake_df[['clean_text', 'word_count', 'unique_word_count', 'avg_sentence_length']].head(5))
display(true_df[['clean_text', 'word_count', 'unique_word_count', 'avg_sentence_length']].head(5))


# In[47]:


# Function to calculate character count
def char_count(text):
    return len(text)

# Function to calculate lexical diversity (unique words / total words)
def lexical_diversity(text):
    words = text.split()
    return len(set(words)) / len(words) if len(words) > 0 else 0

# Apply to Fake News dataset
fake_df['char_count'] = fake_df['clean_text'].apply(char_count)
fake_df['lexical_diversity'] = fake_df['clean_text'].apply(lexical_diversity)

# Apply to True News dataset
true_df['char_count'] = true_df['clean_text'].apply(char_count)
true_df['lexical_diversity'] = true_df['clean_text'].apply(lexical_diversity)

# Display results
display(fake_df[['clean_text', 'word_count', 'unique_word_count', 'avg_sentence_length', 'char_count', 'lexical_diversity']].head(5))
display(true_df[['clean_text', 'word_count', 'unique_word_count', 'avg_sentence_length', 'char_count', 'lexical_diversity']].head(5))


# In[48]:


import matplotlib.pyplot as plt
import seaborn as sns

# Set up the figure with two subplots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter plot: Word count vs. Character count
axes[0].scatter(fake_df["word_count"], fake_df["char_count"], alpha=0.5, label="Fake News", color="red")
axes[0].scatter(true_df["word_count"], true_df["char_count"], alpha=0.5, label="True News", color="blue")
axes[0].set_xlabel("Word Count")
axes[0].set_ylabel("Character Count")
axes[0].set_title("Word Count vs. Character Count")
axes[0].legend()

# Boxplot: Lexical Diversity comparison
sns.boxplot(data=[fake_df["lexical_diversity"], true_df["lexical_diversity"]], ax=axes[1])
axes[1].set_xticks([0, 1])
axes[1].set_xticklabels(["Fake News", "True News"])

axes[1].set_ylabel("Lexical Diversity")
axes[1].set_title("Lexical Diversity: Fake vs. True News")

# Show plots
plt.tight_layout()
plt.show()


# In[49]:


import nltk
print(nltk.__version__)


# In[50]:


import os
print(os.path.expanduser('~/nltk_data'))


# In[51]:


import nltk
print(nltk.data.path)


# In[52]:


import os

vader_path = os.path.join(nltk.data.path[0], "sentiment", "vader_lexicon.zip")
print("VADER Lexicon found:", os.path.exists(vader_path))


# In[53]:


from nltk.sentiment.vader import SentimentIntensityAnalyzer
sia = SentimentIntensityAnalyzer()
print(sia.polarity_scores("This is a test sentence."))


# In[54]:


sia = SentimentIntensityAnalyzer()
print(sia.polarity_scores("This is a test sentence."))



# In[55]:


def get_sentiment_score(text):
    return sia.polarity_scores(text)['compound']  # Compound score summarizes overall sentiment


# In[56]:


fake_df['sentiment'] = fake_df['clean_text'].apply(get_sentiment_score)
true_df['sentiment'] = true_df['clean_text'].apply(get_sentiment_score)


# In[57]:


display(fake_df[['clean_text', 'sentiment']].head())
display(true_df[['clean_text', 'sentiment']].head())


# In[58]:


import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 5))
sns.histplot(fake_df['sentiment'], bins=30, kde=True, color='red', label="Fake News", alpha=0.6)
sns.histplot(true_df['sentiment'], bins=30, kde=True, color='blue', label="True News", alpha=0.6)
plt.legend()
plt.xlabel("Sentiment Score")
plt.title("Sentiment Distribution: Fake vs. True News")
plt.show()


# In[59]:


from collections import Counter
import matplotlib.pyplot as plt


# In[60]:


import re


# In[61]:


import spacy

nlp = spacy.load("en_core_web_sm")
print("spaCy model loaded successfully!")


# In[62]:


print(nlp.pipe_names)



# In[63]:


############################################
# 0) LIMIT THE DATASET TO A SMALL SUBSET
############################################
# For example, keep only the first 100 rows from each.
# Adjust the number as needed (10, 50, 100, etc.)
fake_df = fake_df.head(100).copy()
true_df = true_df.head(100).copy()

############################################
# 1) MAKE SURE SPACY IS LOADED
############################################
import spacy
import matplotlib.pyplot as plt
from collections import Counter

# If you haven't done so already in an earlier cell:
nlp = spacy.load("en_core_web_sm")
print("Pipeline components:", nlp.pipe_names)

############################################
# 2) DEFINE THE EXTRACTOR FUNCTION
############################################
def extract_entities(text):
    """Return a list of entity strings for PERSON, ORG, GPE in the given text."""
    doc = nlp(text)
    return [ent.text for ent in doc.ents if ent.label_ in ('PERSON', 'ORG', 'GPE')]

############################################
# 3) CREATE 'entities' COLUMN IN EACH DF
############################################
fake_df['entities'] = fake_df['clean_text'].apply(extract_entities)
true_df['entities'] = true_df['clean_text'].apply(extract_entities)

print("After assigning 'entities' columns:")
print("Fake columns:", fake_df.columns)
print("True columns:", true_df.columns)

###################################################
# 4) FLATTEN THE LISTS OF ENTITIES FOR EACH DATASET
###################################################
fake_all_entities = []
for row_ents in fake_df['entities']:
    fake_all_entities.extend(row_ents)

true_all_entities = []
for row_ents in true_df['entities']:
    true_all_entities.extend(row_ents)

#################################################
# 5) COUNT TOTAL ENTITIES AND SHOW TOP 10
#################################################
print("Fake Entities Count:", len(fake_all_entities))
print("True Entities Count:", len(true_all_entities))

fake_entities_counter = Counter(fake_all_entities)
true_entities_counter = Counter(true_all_entities)

fake_top_10 = fake_entities_counter.most_common(10)
true_top_10 = true_entities_counter.most_common(10)

print("Fake Top 10 Entities:", fake_top_10)
print("True Top 10 Entities:", true_top_10)

########################################
# 6) PLOT BAR CHARTS OF TOP 10 ENTITIES
########################################
fake_ent_names, fake_ent_counts = zip(*fake_top_10) if fake_top_10 else ([], [])
true_ent_names, true_ent_counts = zip(*true_top_10) if true_top_10 else ([], [])

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].barh(fake_ent_names[::-1], fake_ent_counts[::-1], color='red')
axes[0].set_title("Top 10 Entities in Fake News")
axes[0].set_xlabel("Frequency")

axes[1].barh(true_ent_names[::-1], true_ent_counts[::-1], color='blue')
axes[1].set_title("Top 10 Entities in True News")
axes[1].set_xlabel("Frequency")

plt.tight_layout()
plt.show()


# In[64]:


test_doc = nlp("Barack Obama visited the White House in Washington.")
for ent in test_doc.ents:
    print(ent.text, ent.label_)


# In[65]:


doc = nlp("Barack Obama visited the White House.")
for entity in doc.ents:
    print(entity.text, entity.label_)


# In[66]:


print(fake_df.info())  # Check for any remaining nulls
print(true_df.info())

print(fake_df.head())  # Verify clean_text looks correct
print(true_df.head())


# ### Step 3: Building the Predictive Model
# 
# In this step, we build a simple predictive model using logistic regression to classify articles as either fake or true news.
# 
# #### 1. Combine Fake and True Datasets
# 
# We merge the two datasets into one and label fake news as `0` and true news as `1`.
# 
# #### 2. Prepare Features and Labels
# 
# We use the `clean_text` column as input features (X) and assign the labels (y).
# 
# #### 3. Split Data into Training and Testing Sets
# 
# We use an 80/20 split to train the model and evaluate its performance.
# 
# #### 4. Vectorize Using TF-IDF
# 
# We convert the text data into numeric features using the TF-IDF approach.
# 
# #### 5. Train a Logistic Regression Model
# 
# We fit a logistic regression model to the training data.
# 
# #### 6. Evaluate the Model
# 
# Finally, we evaluate the model's performance using accuracy, precision, recall, and a confusion matrix.
# 

# ### Logistic Regression Model
# 
# 

# In[67]:


get_ipython().system('pip install scikit-learn')


# In[68]:


from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack
import numpy as np

# Combine Fake and True datasets
fake_df['label'] = 0
true_df['label'] = 1
all_df = pd.concat([fake_df, true_df], ignore_index=True)

# Prepare features and labels
X = all_df['clean_text']
y = all_df['label']

# Create additional features (sentiment and NER counts)
all_df['ner_counts'] = all_df['entities'].apply(len)  # Counting the number of entities
additional_features = np.array(list(zip(all_df['sentiment'], all_df['ner_counts'])))

# Split data into training and testing sets
X_train, X_test, y_train, y_test, additional_train, additional_test = train_test_split(
    X, y, additional_features, test_size=0.2, random_state=42
)

# Vectorize using TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Standardize the additional features
scaler = StandardScaler()
additional_train = scaler.fit_transform(additional_train)
additional_test = scaler.transform(additional_test)

# Combine TF-IDF vectors with additional features
X_train_combined = hstack((X_train_vec, additional_train))
X_test_combined = hstack((X_test_vec, additional_test))

# Train a logistic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_combined, y_train)

# Evaluate the model
y_pred = model.predict(X_test_combined)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))



# ### Naive Bayes Model
# 

# In[69]:


get_ipython().system('pip install scikit-learn')


# In[70]:


import os
print(os.getcwd())


# In[71]:


# Load datasets
import pandas as pd

fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')


# In[72]:


print(fake_df.head())
print(true_df.head())


# In[73]:


# Combine Fake and True datasets
fake_df['label'] = 0
true_df['label'] = 1
all_df = pd.concat([fake_df, true_df], ignore_index=True)


# In[74]:


print(all_df.columns)


# In[75]:


import spacy

# Load the SpaCy model for NER
nlp = spacy.load('en_core_web_sm')

# Function to extract entities
def extract_entities(text):
    doc = nlp(text)
    return [ent.label_ for ent in doc.ents]

# Limit to 100 rows for faster processing
all_df['entities'] = all_df['text'].head(100).apply(extract_entities)

print(all_df[['text', 'entities']].head())



# In[76]:


print(all_df.columns)


# In[77]:


from nltk.sentiment.vader import SentimentIntensityAnalyzer
import nltk

# Download the VADER lexicon if you haven't already
nltk.download('vader_lexicon')

# Initialize the Sentiment Intensity Analyzer
sia = SentimentIntensityAnalyzer()

# Function to extract sentiment score
def get_sentiment(text):
    sentiment = sia.polarity_scores(text)
    return sentiment['compound']

# Apply the sentiment analysis to the 'text' column
all_df['sentiment'] = all_df['text'].apply(get_sentiment)


# In[78]:


print(all_df[['text', 'sentiment']].head(10))


# In[79]:


# Step 1: Import required libraries
import numpy as np
import pandas as pd
import spacy
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack

# Step 2: Load the datasets
fake_df = pd.read_csv('Fake.csv')
true_df = pd.read_csv('True.csv')

# Step 3: Combine Fake and True datasets
fake_df['label'] = 0
true_df['label'] = 1
all_df = pd.concat([fake_df, true_df], ignore_index=True)

# Step 4: Perform Named Entity Recognition (NER)
nlp = spacy.load('en_core_web_sm')

def extract_entities(text):
    doc = nlp(text)
    return [ent.label_ for ent in doc.ents]

all_df['entities'] = all_df['text'].apply(lambda x: extract_entities(str(x)) if pd.notna(x) else [])

# Step 5: Replace NaNs in 'entities' with empty lists
all_df['entities'] = all_df['entities'].apply(lambda x: x if isinstance(x, list) else [])

# Step 6: Count NER entities and extract sentiment
all_df['entities'] = all_df['text'].head(100).apply(lambda x: extract_entities(str(x)) if pd.notna(x) else [])

sia = SentimentIntensityAnalyzer()

def get_sentiment(text):
    sentiment = sia.polarity_scores(str(text))
    return sentiment['compound']

all_df['sentiment'] = all_df['text'].apply(get_sentiment)

# Step 7: Define additional features
additional_features = np.array(list(zip(all_df['sentiment'], all_df['ner_counts'])))

# Step 8: Vectorize the text column
vectorizer = TfidfVectorizer()
X_train_vec = vectorizer.fit_transform(all_df['text'].fillna(''))

# Step 9: Split additional features into training and testing sets
X_train_vec, X_test_vec, additional_train, additional_test = train_test_split(
    X_train_vec, additional_features, test_size=0.2, random_state=42
)

# Step 10: Standardize the additional features
scaler = StandardScaler()
additional_train = scaler.fit_transform(additional_train)
additional_test = scaler.transform(additional_test)

# Step 11: Combine TF-IDF vectors with additional features
X_train_combined = hstack((X_train_vec, additional_train))
X_test_combined = hstack((X_test_vec, additional_test))

# Step 12: Run Naive Bayes model
from sklearn.naive_bayes import MultinomialNB
model_nb = MultinomialNB()
model_nb.fit(X_train_combined, all_df['label'].iloc[X_train_vec.indices])
y_pred_nb = model_nb.predict(X_test_combined)


# ### Random Forest Model

# In[83]:


from sklearn.ensemble import RandomForestClassifier

# Train Random Forest model
model_rf = RandomForestClassifier(random_state=42)
model_rf.fit(X_train_combined, y_train)

# Evaluate Random Forest model
y_pred_rf = model_rf.predict(X_test_combined)
print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print("Random Forest Classification Report:\n", classification_report(y_test, y_pred_rf))
print("Random Forest Confusion Matrix:\n", confusion_matrix(y_test, y_pred_rf))


# In[ ]:




