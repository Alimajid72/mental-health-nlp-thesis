# Mental Health Text Classification with RoBERTa, BERT & MentalBERT

MSc Dissertation, GISMA University of Applied Sciences (2026)
**Team:** Abdul Basit Ali Shaikh & Majid Ali · **Supervisor:** Prof. Dr. Ramin Baghaei Mehr

---

## Overview

Digital wellbeing apps track *how long* people spend on social media, but not *what* they are reading. This project builds an NLP pipeline that detects harmful emotional content in mental health social media posts and classifies its root cause, as the basis for content-aware digital wellbeing apps.

## Dataset

[Reddit Mental Health Dataset](https://www.kaggle.com/datasets/entenam/reddit-mental-health-dataset) (Rani et al., 2024)

- **Part A:** 1,412,786 posts (after cleaning) from r/depression, r/SuicideWatch, r/mentalhealth, r/Anxiety and r/lonely, 2019–2022
- **Part B:** 800 hand-labelled posts in four root-cause categories: Drug & Alcohol, Early Life, Personality, Trauma & Stress

## Results

### Root-cause classification (Part B, 160-post test set)

| Model | Accuracy | Macro F1 | Best config (lr / epochs / batch) |
|---|---|---|---|
| **RoBERTa** | **81.25%** | **0.80** | 2e-5 / 4 / 8 |
| MentalBERT | 76.25% | 0.76 | 3e-5 / 4 / 16 |
| BERT | 74.00% | 0.73 | 2e-5 / 4 / 8 |

Hyperparameter tuning improved accuracy by up to 14 percentage points over default settings.

### F1 score per category

| Category | BERT | MentalBERT | RoBERTa |
|---|---|---|---|
| Drug & Alcohol | 0.87 | 0.88 | **0.93** |
| Early Life | 0.78 | 0.78 | **0.85** |
| Personality | 0.62 | 0.68 | **0.70** |
| Trauma & Stress | 0.67 | 0.69 | **0.73** |

### Sentiment analysis (Part A, VADER)

- 64.7% negative, 33.4% positive, 1.9% neutral across 1.4M posts
- Negative share stayed stable at about 64–65% from 2019 to 2022, including the COVID-19 period
- Negative posts received significantly lower engagement (Kruskal-Wallis H = 43.65, p < 0.05)

## Three-layer wellbeing framework

1. **Detect:** VADER flags sustained negative exposure (more than 60% negative content in a 7-day window)
2. **Classify:** fine-tuned RoBERTa identifies the root cause of the negative content
3. **Respond:** each root cause maps to a suitable type of support (professional support, community connection or mindfulness prompt), with human review before anything reaches a user

This framework is a proof of concept, not a deployed system.

## Notebooks

| Notebook | What it does |
|---|---|
| `01_data_exploration.ipynb` | Loads and explores the raw dataset |
| `02_preprocessing.ipynb` | 9-stage cleaning pipeline (filtering, deleted posts, missing values, short posts, timestamps, text cleaning) |
| `03_vader_analysis.ipynb` | VADER sentiment scoring on 1.4M posts, distribution and engagement analysis |
| `04_bert_finetuning.ipynb` | Fine-tuning of BERT, RoBERTa and MentalBERT with hyperparameter search |
| `05_result_and_framework.ipynb` | Model evaluation, confusion matrices and the three-layer framework |

## Tech stack

Python · Hugging Face Transformers · Scikit-learn · Pandas · VADER · NLTK · spaCy · Matplotlib · Seaborn · Google Colab (NVIDIA T4 GPU)

## How to run

1. Download the dataset from the Kaggle link above
2. Open the notebooks in Google Colab (a GPU runtime is needed for notebook 04)
3. Update the data paths at the top of each notebook
4. Run the notebooks in order, from 01 to 05

## Contributions

- **Abdul Basit Ali Shaikh:** data collection, preprocessing pipeline, sentiment distribution and engagement analysis
- **Majid Ali:** fine-tuning of BERT, RoBERTa and MentalBERT, hyperparameter search, model evaluation and confusion matrices, design of the three-layer framework

## Note

The dataset contains sensitive mental health content. All analysis was done at an aggregate level, and no individual users were identified or profiled.

## Reference

Rani, S., Ahmed, K. and Subramani, S. (2024). From posts to knowledge: Annotating a pandemic-era Reddit dataset to navigate mental health narratives. *Applied Sciences*, 14(4), 1547.
