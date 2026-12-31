# Bengali Fake News Detection (ML Baselines & DistilBERT)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/limon-hasan/bengali-fake-news-detection/blob/main/notebooks/colab-bangla-fake-news-detection.ipynb)

An end-to-end Natural Language Processing (NLP) project for detecting Bengali fake news articles on an imbalanced real-world dataset, progressing from TF-IDF machine learning baselines and SMOTE oversampling to a fine-tuned Multilingual **DistilBERT** transformer.

## Key Highlights

- **Real-World Class Imbalance:** Evaluated on the **BanFakeNews** dataset (test split: `9,729` Real vs. `267` Fake news articles), demonstrating why overall accuracy alone is misleading under severe skew.
- **Custom Bengali Preprocessing:** Regex-based cleaning pipeline retaining Bengali Unicode characters (`\u0980-\u09FF`) and normalizing whitespace.
- **Imbalance Mitigation:** Compared **SMOTE** oversampling (`38,949` samples per class in training) for Random Forest against **Dynamic Undersampling** (balanced 50/50 split) for DistilBERT.
- **Punctuation Bias Fix:** Stripped punctuation during both DistilBERT fine-tuning and inference to prevent the model from relying on punctuation shortcuts (e.g., excessive `!` marks).
- **Confidence-Scored Inference:** Outputs Real/Fake predictions alongside Softmax probability confidence scores for unseen Bengali headlines/articles.

## Dataset

- **Source:** [BanFakeNews on Kaggle](https://www.kaggle.com/datasets/cryptexcode/banfakenews) (`Authentic-48K.csv` & `Fake-1K.csv`)
- **Classes:** `0` = Fake News, `1` = Real/Authentic News

## Experimental Results

### 1. Traditional ML Models (Evaluated on Imbalanced Test Set: `9,996` samples — `267` Fake, `9,729` Real)

| Model                       | Features           | Balancing |  Accuracy  | Fake Precision | Fake Recall | Fake F1-Score | Macro F1 |
| :-------------------------- | :----------------- | :-------- | :--------: | :------------: | :---------: | :-----------: | :------: |
| Multinomial Naive Bayes     | TF-IDF (5,000)     | None      |   97.44%   |      1.00      |    0.04     |     0.08      |   0.53   |
| Logistic Regression         | TF-IDF (5,000)     | None      |   97.93%   |      0.88      |    0.26     |     0.40      |   0.70   |
| Random Forest (`n=100`)     | TF-IDF (5,000)     | None      |   98.12%   |      0.99      |    0.30     |     0.46      |   0.73   |
| **Random Forest (`n=100`)** | **TF-IDF (5,000)** | **SMOTE** | **97.99%** |    **0.78**    |  **0.34**   |   **0.48**    | **0.73** |

- **Accuracy Paradox Takeaway:** Baseline Logistic Regression achieved `97.93%` accuracy yet misclassified `197` out of `267` fake articles as real (`TN=70, FP=197, FN=10, TP=9,719`). Applying SMOTE to Random Forest improved minority-class recall from `0.30` to `0.34` and Fake F1-score to `0.48` on the untouched real-world test set.

### 2. Deep Learning Model (`distilbert-base-multilingual-cased`, Balanced 50/50 Split)

|   Epoch   | Train Loss | Train Accuracy |  Val Loss  | Val Accuracy |
| :-------: | :--------: | :------------: | :--------: | :----------: |
|   1 / 3   |   0.6484   |     59.96%     |   0.6314   |    62.31%    |
|   2 / 3   |   0.5374   |     71.56%     |   0.5774   |    69.04%    |
| **3 / 3** | **0.4468** |   **78.54%**   | **0.5254** |  **74.81%**  |

- **Configuration:** `max_length=128`, `batch_size=16`, Adam (`lr=3e-5`), SparseCategoricalCrossentropy (`from_logits=True`), punctuation stripped prior to tokenization.

## Key Engineering Insights & Limitations

- **Style vs. Factual Verification:** Because the classifier is trained purely on article text without external knowledge retrieval, short factual-sounding false statements (e.g., _"ডোনাল্ড ট্রাম্প মারা গেছেন"_) can be predicted as Real (`72.08%` confidence) since they stylistically resemble standard breaking-news headlines rather than clickbait rumors.
- **Data Scarcity in Undersampling:** Dynamic undersampling gives an unbiased 50/50 evaluation but restricts DistilBERT to ~2.6K total articles (`1,299` per class), limiting its upper bound compared to training on a larger balanced corpus.

## Tech Stack

- **Language:** Python
- **Deep Learning & NLP:** TensorFlow, Keras (`tf-keras`), Hugging Face `transformers` (`distilbert-base-multilingual-cased`)
- **Machine Learning:** Scikit-learn, `imbalanced-learn` (SMOTE)
- **Data & Visualization:** Pandas, Regex, Matplotlib, Seaborn

## How to Run (Google Colab Recommended)

1. Click the **Open in Colab** badge above, or clone the repository locally:
   ```bash
   git clone [https://github.com/limon-hasan/bengali-fake-news-detection.git](https://github.com/limon-hasan/bengali-fake-news-detection.git)
   ```
2. Download `Authentic-48K.csv` and `Fake-1K.csv` from the [BanFakeNews Kaggle dataset](https://www.kaggle.com/datasets/cryptexcode/banfakenews).
3. Open `notebooks/colab-bangla-fake-news-detection.ipynb` in Google Colab (T4 GPU runtime recommended for DistilBERT fine-tuning), mount/upload the dataset, and run all cells sequentially.
