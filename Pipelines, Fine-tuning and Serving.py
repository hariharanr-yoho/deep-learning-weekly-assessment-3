
import time
import os
import numpy as np
import pandas as pd
import torch
import nltk
from nltk.corpus import twitter_samples
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
    Trainer,
    TrainingArguments
)
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score
)
MODEL_NAME = "distilbert-base-uncased"
SAVE_PATH = "./sentiment_model"
device = 0 if torch.cuda.is_available() else -1
print("Device:", "GPU" if device == 0 else "CPU")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
sentences = [
    "I love this movie. It is amazing!",
    "The service was terrible and disappointing."
]

print("\nDISTILBERT TOKENIZER OUTPUT")

for sentence in sentences:

    encoded = tokenizer(
        sentence,
        padding="max_length",
        truncation=True,
        max_length=20
    )

    print("\nSentence:", sentence)

    print("Tokens:",
          tokenizer.convert_ids_to_tokens(
              encoded["input_ids"]
          ))

    print("Input IDs:", encoded["input_ids"])

    print("Attention Mask:", encoded["attention_mask"])
sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model=MODEL_NAME,
    device=device
)
sentiment_sentences = [
    "I really enjoyed this wonderful movie.",
    "This is the worst experience I have ever had.",
    "The product is okay, nothing special."
]
print("\nSENTIMENT ANALYSIS")
for sentence in sentiment_sentences:

    result = sentiment_pipeline(sentence)

    print(sentence)
    print(result)
ner_pipeline = pipeline(
    "ner",
    model="dslim/distilbert-NER",
    aggregation_strategy="simple",
    device=device
)
ner_sentences = [
    "Elon Musk works at Tesla in the United States.",
    "Google was founded in California.",
    "Barack Obama was born in Hawaii."
]
print("\nNAMED ENTITY RECOGNITION")
for sentence in ner_sentences:

    result = ner_pipeline(sentence)

    print("\nSentence:", sentence)
    print("Entities:", result)
nltk.download("twitter_samples")
positive = twitter_samples.strings(
    "positive_tweets.json"
)
negative = twitter_samples.strings(
    "negative_tweets.json"
)
texts = positive + negative
labels = (
    [1] * len(positive) +
    [0] * len(negative)
)
df = pd.DataFrame({
    "text": texts,
    "label": labels
})
print("\nDataset size:", len(df))
X_train, X_test, y_train, y_test = train_test_split(
    df["text"].tolist(),
    df["label"].tolist(),
    test_size=0.2,
    random_state=42,
    stratify=labels
)
X_train = X_train[:2000]
y_train = y_train[:2000]
X_test = X_test[:500]
y_test = y_test[:500]

print("\nTraining TF-IDF baseline...")
tfidf = TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2)
)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)
start = time.time()
lr_model.fit(X_train_tfidf, y_train)
tfidf_training_time = time.time() - start
start = time.time()
tfidf_predictions = lr_model.predict(X_test_tfidf)
tfidf_inference_time = (
    time.time() - start
) / len(X_test)
tfidf_accuracy = accuracy_score(
    y_test, tfidf_predictions
)
tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)
print("TF-IDF Accuracy:", tfidf_accuracy)
print("TF-IDF Macro F1:", tfidf_f1)
class SentimentDataset(torch.utils.data.Dataset):

    def __init__(self, texts, labels):

        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=128
        )

        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):

        item = {
            key: torch.tensor(value[index])
            for key, value in self.encodings.items()
        }

        item["labels"] = torch.tensor(
            self.labels[index],
            dtype=torch.long
        )

        return item
train_dataset = SentimentDataset(
    X_train, y_train
)
test_dataset = SentimentDataset(
    X_test, y_test
)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=2,
    id2label={
        0: "NEGATIVE",
        1: "POSITIVE"
    },
    label2id={
        "NEGATIVE": 0,
        "POSITIVE": 1
    }
)
def compute_metrics(eval_pred):

    logits, labels = eval_pred

    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(
            labels, predictions
        ),

        "f1": f1_score(
            labels,
            predictions,
            average="macro"
        )
    }
training_args = TrainingArguments(

    output_dir="./results",

    num_train_epochs=2,

    per_device_train_batch_size=16,

    per_device_eval_batch_size=32,

    learning_rate=2e-5,

    weight_decay=0.01,

    eval_strategy="epoch",

    save_strategy="epoch",

    logging_strategy="epoch",

    load_best_model_at_end=True,

    metric_for_best_model="f1",

    greater_is_better=True,

    report_to="none",

    save_total_limit=1,

    seed=42
)

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=test_dataset,

    compute_metrics=compute_metrics
)

print("\nStarting DistilBERT Fine-tuning...")
start = time.time()
trainer.train()
transformer_training_time = time.time() - start
print("\nFine-tuning completed!")

results = trainer.evaluate()
transformer_accuracy = results["eval_accuracy"]
transformer_f1 = results["eval_f1"]
print("\nDISTILBERT RESULTS")
print("Accuracy:", transformer_accuracy)
print("Macro F1:", transformer_f1)

trainer.save_model(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)
print("\nModel saved successfully!")

model.eval()
sample_inputs = tokenizer(
    X_test[:20],
    padding=True,
    truncation=True,
    max_length=128,
    return_tensors="pt"
)
inference_device = next(model.parameters()).device
sample_inputs = {
    key: value.to(inference_device)
    for key, value in sample_inputs.items()
}
with torch.no_grad():
    model(**sample_inputs)
start = time.time()
with torch.no_grad():
    for _ in range(10):
        model(**sample_inputs)
transformer_inference_time = (
    time.time() - start
) / (200)

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT Fine-tuned"
    ],

    "Accuracy": [
        tfidf_accuracy,
        transformer_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        transformer_f1
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        transformer_training_time
    ],

    "Inference Time (seconds/text)": [
        tfidf_inference_time,
        transformer_inference_time
    ]

})
print("\nFINAL MODEL COMPARISON")
print(comparison.to_string(index=False))
comparison.to_csv(
    "comparison.csv",
    index=False
)
print("\nComparison saved to comparison.csv")
