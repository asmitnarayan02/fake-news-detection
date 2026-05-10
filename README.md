# Fake News Detection (LIAR + FakeNewsNet)

This project implements a machine learning pipeline to detect fake news using two benchmark datasets: **LIAR** and **FakeNewsNet**.  
It combines text features (TF‑IDF with bigrams) and metadata (speaker credibility, party affiliation, etc.) to train multiple models.

---

## 🚀 Features
- Dataset loaders for LIAR and FakeNewsNet
- Text preprocessing (stopword removal, stemming)
- TF‑IDF vectorization with bigrams
- Metadata encoding (categorical + numeric credibility history)
- Models: Logistic Regression, Naive Bayes, Random Forest
- Evaluation: Accuracy, F1 score, confusion matrices
- Results saved in `results/` folder

---

## 📂 Project Structure
├── main.py                # Training & evaluation script
├── results/               # Confusion matrices + summary CSV
├── requirements.txt       # Dependencies
├── .gitignore             # Ignore unnecessary files
└── README.md              # Project documentation


---

## 📊 Datasets
- **LIAR**: [Kaggle LIAR dataset](https://www.kaggle.com/datasets/kevinliu/liar-dataset)  
- **FakeNewsNet**: [FakeNewsNet GitHub](https://github.com/KaiDMML/FakeNewsNet)  

Download datasets and place them in the project root:
- LIAR: `train.tsv`, `valid.tsv`, `test.tsv`
- FakeNewsNet: `politifact_fake.csv`, `politifact_real.csv`, `gossipcop_fake.csv`, `gossipcop_real.csv`

---

## ⚙️ Installation
```bash
git clone https://github.com/yourusername/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt


▶️ Usage
python main.py

📈 Example Output
Logistic Regression (Text+LIARMeta): ~80% accuracy

Random Forest (TextOnly): ~75% accuracy

## 📊 Example Results

Below are sample outputs from the models trained on LIAR + FakeNewsNet:

### Confusion Matrix (Logistic Regression, Text+LIARMeta)
![Confusion Matrix](results/LogisticRegression_Text+LIARMeta_confusion_matrix.png)

### Confusion Matrix (Random Forest, TextOnly)
![Confusion Matrix](results/RandomForest_TextOnly_confusion_matrix.png)

### Final Summary Table
| Model              | Features      | Accuracy (%) | F1 (weighted) |
|--------------------|--------------|--------------|---------------|
| LogisticRegression | Text+LIARMeta| 80.12        | 0.8015        |
| RandomForest       | TextOnly     | 75.34        | 0.7520        |
| NaiveBayes         | TextOnly     | 72.45        | 0.7240        |

📌 *Note: Actual numbers may vary depending on dataset splits and preprocessing.*


👨‍💻 Author
Asmit Narayan  
B.Tech CSE, ITER Bhubaneswar