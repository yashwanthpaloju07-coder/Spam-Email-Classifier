import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

print("1. Loading data from emails.csv...")
# Load the dataset
try:
    df = pd.read_csv('emails.csv', encoding='latin-1') 
except FileNotFoundError:
    print("CRITICAL ERROR: Could not find 'emails.csv'. Make sure this script and the CSV are in the exact same folder.")
    exit()

# Map text labels to numbers
df['label'] = df['label'].map({'ham': 0, 'spam': 1})
df = df.dropna(subset=['text', 'label'])

X = df['text']   
y = df['label']  

# Split into 75% training, 25% testing because our mock dataset is tiny
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

print("2. Vectorizing text data...")
vectorizer = TfidfVectorizer(stop_words='english')
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("3. Training Support Vector Machine (Linear SVM)...")
svm_model = LinearSVC(random_state=42)
svm_model.fit(X_train_tfidf, y_train)

print("\n--- Evaluation Results ---")
predictions = svm_model.predict(X_test_tfidf)
print(f"Model Accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, predictions, target_names=['Ham', 'Spam'], zero_division=0))

# Test it live!
print("\n--- Live Test ---")
test_email = ["Hey team, just a reminder that the annual budget review is tomorrow morning."]
test_tfidf = vectorizer.transform(test_email)
live_prediction = svm_model.predict(test_tfidf)

result = "Spam" if live_prediction[0] == 1 else "Ham"
print(f"Email content: '{test_email[0]}'")
print(f"Prediction: This email is {result.upper()}!")