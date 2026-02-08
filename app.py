import pandas as pd
import numpy as np
import nltk
import string
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

nltk.download('stopwords')
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[['v1', 'v2']]
data.columns = ['label', 'message']
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

print("\nDataset Loaded Successfully!")
print(data.head())
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]
    return ' '.join(words)

data['message'] = data['message'].apply(preprocess)
vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(data['message'])
y = data['label']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(),
    "SVM": LinearSVC()
}

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    results[name] = accuracy

    print("\n==============================")
    print(f"Model: {name}")
    print("Accuracy:", accuracy)
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

plt.figure(figsize=(6,4))
sns.barplot(x=list(results.keys()), y=list(results.values()))
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.ylim(0.9,1)
plt.show()

nb_model = models["Naive Bayes"]
feature_names = vectorizer.get_feature_names_out()
spam_words = nb_model.feature_log_prob_[1]

top_spam_words = np.argsort(spam_words)[-15:]
words = [feature_names[i] for i in top_spam_words]
scores = spam_words[top_spam_words]

plt.figure(figsize=(8,5))
sns.barplot(x=scores, y=words)
plt.title("Top Spam-Indicating Words")
plt.xlabel("Importance")
plt.show()

def predict_email(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    prediction = nb_model.predict(vector)
    return "SPAM" if prediction[0] == 1 else "HAM"


while True:
    msg = input("\nEnter Email Message (or type 'exit'): ")
    if msg.lower() == 'exit':
        break
    print("Prediction:", predict_email(msg))