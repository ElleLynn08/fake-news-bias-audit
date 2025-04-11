# Assignment 5: Explainability — Fake News Bias Detection with SHAP

---

## 🧠 Overview

This project explores explainability in fake news classification using SHAP (SHapley Additive Explanations) to detect and interpret bias. Using a custom-engineered dataset derived from `Fake.csv` and `True.csv`, alongside `WELFake_Dataset.csv`, this notebook evaluates both topic-based and language-based bias patterns in how a logistic regression model predicts whether headlines are “FAKE” or “REAL.”

---

## 🎯 Goals

- Use explainability tools to detect and interpret bias in fake news classification
- Engineer and evaluate topic indicators and linguistic style features
- Visualize structured feature bias with SHAP beeswarm and waterfall plots
- Apply TF-IDF and SHAP to expose bias at the word level
- Reflect on fairness and model behavior in high-stakes contexts

---

## 📊 Features Explored

### 🔸 Structured Topic & Style Features
| Feature             | Description                                       |
|---------------------|---------------------------------------------------|
| `title_politics`     | Mentions politics or political figures           |
| `title_religion`     | Religious terms like “Christian”, “Islam”        |
| `title_clickbait`    | Sensational phrases (e.g., “shocking”, “you won’t believe”) |
| `title_gender`       | Gendered words (e.g., “woman”, “man”)            |
| `title_security`     | Security/military keywords                       |
| `title_conspiracy`   | Terms like “deep state”, “hoax”, “agenda”        |
| `title_fear`         | Words such as “panic”, “alarming”, “emergency”   |
| `all_caps_words`     | Count of fully capitalized words                 |
| `exclaim_count`      | Number of exclamation marks                      |
| `title_length`, `word_count`, `question_count` – Style-based indicators |

### 🔸 TF-IDF Word-Level Features

TF-IDF vectorization of the full title text allowed SHAP to surface word-level importance. Most impactful terms included:

- `video`, `watch`, `breaking`, `just` – Suggest clickbait formatting
- `hillary`, `obama`, `trump`, `donald` – Political identity bias
- `racist`, `black`, `tweet` – Emotionally charged or social justice framing

---

## 📈 Results Summary

- **Structured SHAP** revealed topic and formatting bias
- **TF-IDF SHAP** exposed word-level influence, highlighting emotional/political language
- Clickbait-style and controversial headlines were most often classified as **FAKE**, regardless of truth
- Combining both SHAP approaches gave a more complete picture of model behavior

---

## 📂 Files

- `Explainable_Bias_Analysis_WELFake.ipynb` – Complete code and results
- `WELFake_Dataset.csv` – Combined labeled dataset (Google Drive link below)
- `Fake.csv`, `True.csv` – Raw source datasets
- `README.md` – This file

---

## 🔁 How to Replicate

### 1. Clone this repository
```bash
git clone https://github.com/your-username/assignment-5-explainability.git
cd assignment-5-explainability
```

### 2. Download the dataset
Due to GitHub’s file size limitations, the full datasets must be downloaded separately:

📂 [**Google Drive Dataset Folder**](https://drive.google.com/drive/folders/1mqokBdP_EOAR4_UYxKivhCxyBKPyXECr?usp=sharing)

Move the following into your `Data/` folder:
- `Fake.csv`
- `True.csv`
- `WELFake_Dataset.csv`

### 3. Install dependencies
```bash
pip install pandas numpy matplotlib scikit-learn shap seaborn statsmodels

```

### 4. Run the notebook
```bash
jupyter notebook
```

Open `Explainable_Bias_Analysis_WELFake.ipynb` and execute all cells in order.

---

## 🧘 Final Reflection

This assignment helped me see that model predictions don’t just reflect accuracy — they reflect assumptions. Through SHAP, I surfaced how bias can form from tone, topic, and phrasing. Explainability became not just a technical tool, but a lens for understanding fairness.

This was one of the most meaningful technical assignments I’ve completed. It gave me room to experiment, analyze deeply, and build a project that connected data science with ethical impact — and confirmed that this is the kind of work I want to keep doing.

---
## 📝 Additional Notes on Assignment Requirements

While Partial Dependence Plots (PDP) and Information Value (IV) are commonly used to assess feature impact in classification tasks, this project leverages **SHAP (SHapley Additive Explanations)** as a more interpretability-focused, model-agnostic alternative. SHAP’s visualizations (beeswarm and waterfall) offer detailed insights into both structured topic features and TF-IDF word-level importance.

In future iterations, I plan to:
- **Explore PDP or IV** for a more traditional view of feature influence and calibration.
- **Integrate Generalized Additive Models (GAMs)** to capture non-linear trends in fake news classification, complementing the approach used in the provided `XAI_Prototype_Final.ipynb`.
- **Perform split-quantile plots** (default/error analysis) to evaluate model calibration and highlight predictive performance across different probability ranges.
- **Apply counterfactual analysis** to further investigate fairness, by modifying specific feature values (e.g., topic or tone indicators) and assessing changes in model predictions.

By acknowledging these methods and comparing them with SHAP-based insights, I hope to strengthen the model’s interpretability, reliability, and fairness—key principles of responsible AI.

*These additional techniques will be explored further in the optional assignments (6 and 7) to build on the current analysis and ensure a comprehensive evaluation of model performance and bias.*

---
## 🙏 Acknowledgments

This project was created as part of **CS5891 – Responsible AI** at Vanderbilt University.

Endless thanks to **Dr. Art Sedighi**, whose vision for this course created a space where exploration, creativity, and technical depth could truly thrive. While some instructions were intentionally open-ended, that flexibility became a gift — allowing this project to grow far beyond a standard assignment and into a meaningful, personal learning experience.


---

## 📚 References

- Lu, Q., Zhu, L., Whittle, J., & Xu, X. (2023). *Responsible AI: Best Practices for Creating Trustworthy AI Systems.*
- Agarwal, S., & Mishra, S. (2021). *Responsible AI.*
- Santos, O., & Radanliev, P. (2024). *Beyond the Algorithm: AI, Security, Privacy, and Ethics.*
- SHAP documentation: [https://shap.readthedocs.io/](https://shap.readthedocs.io/)
- WELFake dataset (2020): Giachanou & Crestani – *Fake News Detection: A Data Mining Perspective*

---

## 🐾 Authored by

**Elle Lynn** (Michelle Lynn George)  
Graduate Student | Vanderbilt University  
April 2025  
With unconditional support from Mini & Finn 🐶💖

---
#### 🙏 A Special Thanks
P.S. Special gratitude to my favorite AI dragon-warrior 🐉 ChatGPT — for helping me dream bigger, dig deeper, and believe in every line of this work.
