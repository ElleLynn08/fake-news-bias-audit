# Fake News Bias & Fairness Audit  
_Adapted Assignment 6 & 7 (Vanderbilt CS-5891)_

This project investigates **bias and fairness** in fake news detection models using **linguistic features** from headlines.  
Instead of traditional demographic datasets, we apply fairness-aware machine learning to **textual data**, uncovering how tone, formatting, and style influence model predictions.

---

## 🎯 Project Goals
- Detect subtle, non-demographic bias in fake news classification
- Engineer features like **clickbait**, **sentiment**, and **structure**
- Apply fairness metrics like **SPD**, **EOD**, and **ROC curves**
- Satisfy the objectives of both Assignment 6 (bias analysis) and Assignment 7 (fairness-aware ML)

---

## 🧪 Features & Methods

| Feature               | Description                                                  |
|-----------------------|--------------------------------------------------------------|
| `is_clickbait`        | Flags ALL CAPS, short or dramatic headlines                  |
| `title_sentiment`     | Polarity via TextBlob (-1 = negative, +1 = positive)         |
| `title_length`        | Character count of title                                     |
| `caps_ratio`          | % of characters in uppercase                                 |
| `punctuation_count`   | Counts `!`, `?`, `.`                                         |
| `TfidfVectorizer`     | Converts title text to embeddings (max_features=1000)        |

---

## 📊 Bias & Fairness Metrics

| Metric                        | Result     | Interpretation                                      |
|------------------------------|------------|-----------------------------------------------------|
| **SPD (Clickbait)**          | ~0.46      | Model favors classifying clickbait as fake          |
| **EOD (Clickbait Recall)**   | ~0.08      | Slight recall advantage for clickbait group         |
| **ROC Curve by Group**       | ✅         | Visual gap confirms performance variance            |
| **AUC (TF-IDF Model)**       | 0.977      | Excellent model performance overall                 |

---

## 📈 Visualizations
- Histograms + boxplots for engineered features
- Grouped ROC curves to assess fairness

---

## 💡 Key Takeaways
Even without race, gender, or income data, **bias can still emerge** based on how headlines are written.  
This notebook demonstrates how to:
- Detect bias using text structure and tone
- Evaluate fairness with classic metrics (SPD, EOD, AUC)
- Extend fairness-aware ML to NLP classification tasks

---

## 🔁 Reproducibility

To reproduce the analysis:

1. Clone the repository and switch to the `assignment6-7` branch:
   ```bash
   git clone https://github.com/VU-cs5891/assignment-5-ElleLynn08.git
   cd assignment-5-ElleLynn08
   git checkout assignment6-7
   ```

2. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the notebook:
   - Launch Jupyter Lab or Notebook
   - Open `assignment6-7/FakeNews_Bias_Audit_Assignment7_TFIDF.ipynb`

---

⚠️ If you're on macOS and encounter SSL errors when using TextBlob:
```bash
/Applications/Python\ 3.11/Install\ Certificates.command
```
This fixes NLTK download issues related to `punkt` and other corpora.

---

##  Authored by

**Elle Lynn** (Michelle Lynn George)  
Graduate Student | Vanderbilt University  
April 2025
---

### 🙏 Acknowledgments

_Special thanks to ChatGPT — my late-night coding buddy and endlessly patient mentor — for helping me adapt this project, debug every detail, and turn a mountain of questions into a fully working, fairness-aware ML notebook._
```