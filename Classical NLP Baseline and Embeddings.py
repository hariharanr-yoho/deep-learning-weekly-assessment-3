import re
import numpy as np
import pandas as pd
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import movie_reviews
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from gensim.downloader import load
nltk.download("movie_reviews")
print("Loading movie reviews dataset...")
texts = []
labels = []
for category in movie_reviews.categories():

    for file_id in movie_reviews.fileids(category):

        words = movie_reviews.words(file_id)

        text = " ".join(words)

        texts.append(text)
        labels.append(category)
df = pd.DataFrame({
    "text": texts,
    "label": labels
})
print("\nDataset size:", len(df))
print(df.head())
def clean_text(text):

    text = text.lower()

    text = re.sub(r"[^a-z\s]", " ", text)

    text = re.sub(r"\s+", " ", text)

    tokens = text.split()

    return " ".join(tokens)
df["clean_text"] = df["text"].apply(clean_text)
print("\nCleaned text:")
print(df["clean_text"].iloc[0][:300])
X = df["clean_text"]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
tfidf_model = Pipeline([

    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        min_df=2
    )),

    ("classifier", LogisticRegression(
        max_iter=1000,
        random_state=42
    ))

])
print("\nTraining TF-IDF model...")
tfidf_model.fit(X_train, y_train)
predictions = tfidf_model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)
cm = confusion_matrix(
    y_test,
    predictions,
    labels=["neg", "pos"]
)
print("\nTF-IDF BASELINE RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("\nClassification Report:")
print(classification_report(y_test, predictions))
print("\nConfusion Matrix:")
print(cm)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Negative", "Positive"],
    yticklabels=["Negative", "Positive"]
)
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("TF-IDF Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()
vectorizer = tfidf_model.named_steps["tfidf"]
classifier = tfidf_model.named_steps["classifier"]
feature_names = np.array(vectorizer.get_feature_names_out())
coefficients = classifier.coef_[0]
negative_words = feature_names[
    np.argsort(coefficients)[:10]
]
positive_words = feature_names[
    np.argsort(coefficients)[-10:][::-1]
]
print("\n10 Important Negative Words:")
print(negative_words)
print("\n10 Important Positive Words:")
print(positive_words)
print("\nLoading GloVe embeddings...")
glove = load("glove-wiki-gigaword-50")
chosen_words = ["king", "computer"]
for word in chosen_words:

    print(f"\n5 nearest words to '{word}':")

    print(glove.most_similar(word, topn=5))
result = glove.most_similar(
    positive=["king", "woman"],
    negative=["man"],
    topn=1
)
print("\nWord Analogy:")
print("king - man + woman =", result[0][0])
def sentence_vector(sentence):

    words = sentence.split()

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)
X_train_vectors = np.array([
    sentence_vector(text)
    for text in X_train
])
X_test_vectors = np.array([
    sentence_vector(text)
    for text in X_test
])
embedding_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
embedding_model.fit(
    X_train_vectors,
    y_train
)
embedding_predictions = embedding_model.predict(
    X_test_vectors
)
embedding_accuracy = accuracy_score(
    y_test,
    embedding_predictions
)
embedding_f1 = f1_score(
    y_test,
    embedding_predictions,
    average="macro"
)
print("\nGLOVE SENTENCE VECTOR RESULTS")
print("Accuracy:", round(embedding_accuracy, 4))
print("Macro F1:", round(embedding_f1, 4))
comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "GloVe Average + Logistic Regression"
    ],

    "Accuracy": [
        accuracy,
        embedding_accuracy
    ],

    "Macro F1": [
        macro_f1,
        embedding_f1
    ]

})
print("\nMODEL COMPARISON")
print(comparison)
comparison.set_index("Model").plot(
    kind="bar",
    figsize=(9, 5),
    ylim=(0, 1),
    rot=10
)
plt.title("TF-IDF vs GloVe Sentence Embeddings")
plt.ylabel("Score")
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("model_comparison.png")
plt.show()
sample_sentences = [
    "this movie was amazing and wonderful",
    "this movie was terrible and boring"
]
print("\nCUSTOM SENTIMENT PREDICTIONS")
for sentence in sample_sentences:

    cleaned = clean_text(sentence)

    prediction = tfidf_model.predict([cleaned])[0]

    print(sentence, "->", prediction)
