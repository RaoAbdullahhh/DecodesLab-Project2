# DecodesLab-Project2
# 🌸 Data Classification Using AI — KNN on Iris Dataset

**Project 2 | AI Track |**

---

## 👨‍💻 About

This project was built by me as part of my **AI internship at DecodeLabs**. It's my second milestone in the program and my first time building a real supervised learning model from scratch.

The task was to load a dataset, understand it, preprocess it, train a classification model, and evaluate it properly — without skipping steps or just copying code. Every line in this project is something I wrote, tested, and understood myself.

---

## 🧪 What I Built

A **K-Nearest Neighbors (KNN) classifier** that takes 4 measurements of an iris flower and predicts which of 3 species it belongs to — Setosa, Versicolor, or Virginica.

---

## 📊 My Results

| Metric | Score |
|--------|-------|
| Accuracy | 96.67% |
| F1 Score | 0.9666 |
| Best K | 1 |
| Train/Test Split | 80% / 20% |

Only 1 out of 30 test flowers was misclassified — a Virginica predicted as Versicolor. These two species are the closest together in feature space, so a single mistake is reasonable.

---

## 🪜 Steps I Followed

| Step | What I Did |
|------|-----------|
| 1 | Imported all required libraries |
| 2 | Loaded the Iris dataset and explored it |
| 3 | Separated features (X) from labels (y) |
| 4 | Applied feature scaling using StandardScaler |
| 5 | Split data 80/20 into training and test sets |
| 6 | Tested K values 1–20 to find the best one |
| 7 | Trained the final KNN model and made predictions |
| 8 | Evaluated using accuracy, F1 score, and confusion matrix |
| 9 | Visualized results in 4 charts |
| 10 | Tested the model on brand new custom flower inputs |

---

## 🗂️ Files

```
AI_Project2/
├── main.py                 # All project code with detailed comments
├── iris_knn_results.png    # Charts generated when you run the code
└── README.md               # This file
```

---

## ▶️ How to Run

```bash
# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn

# Run the project
python main.py
```

The charts will be saved automatically as `iris_knn_results.png` in the same folder.

---

## 📈 Charts Generated

The script produces a 2×2 figure with:
- **Error rate vs K value** — how I found the best K
- **Confusion matrix heatmap** — where the model made mistakes
- **Feature scatter plot** — showing the natural clusters in the data
- **Test predictions** — green dots for correct, red for wrong

---

## 💡 What I Learned

- Why you must scale features before using KNN (distance-based algorithm)
- How train/test split prevents the model from "cheating" on evaluation
- Why accuracy alone isn't enough — the F1 score and confusion matrix tell the real story
- How to tune a hyperparameter (K) by testing multiple values
- The full scikit-learn workflow: instantiate → fit → predict

---

## 🛠️ Tech Stack

- Python 3.x
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

---
