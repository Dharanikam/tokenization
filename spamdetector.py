import re
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, TextVectorization, Embedding, SimpleRNN, Dense

# ---------- 1. Load data ----------
df = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\dec8\spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df["y"] = df["label"].map({"ham": 0, "spam": 1})
print(df["label"].value_counts())

# ---------- 2. Train/test split ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"].tolist(), df["y"].values,
    test_size=0.2, random_state=42, stratify=df["y"]
)

# ---------- 3. Tokenize: text -> sequence of word IDs ----------
MAX_WORDS = 5000     # vocabulary size
MAX_LEN = 30         # time steps per message (shorter ones are padded)

vectorizer = TextVectorization(
    max_tokens=MAX_WORDS,
    output_sequence_length=MAX_LEN,
    standardize="lower_and_strip_punctuation"
)
vectorizer.adapt(X_train)          # builds the vocabulary from training text

X_train_seq = vectorizer(X_train).numpy()
X_test_seq = vectorizer(X_test).numpy()
print("Vocabulary size:", len(vectorizer.get_vocabulary()))
print("Example sequence:", X_train_seq[0])

# ---------- 4. Build the SimpleRNN ----------
model = Sequential([
    Input(shape=(MAX_LEN,)),
    Embedding(MAX_WORDS, 32, mask_zero=True),  # word ID -> 32-number vector, ignore padding
    SimpleRNN(32, activation="tanh"),          # hidden state size = 32
    Dense(1, activation="sigmoid")             # probability of spam
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# ---------- 5. Train ----------
model.fit(X_train_seq, y_train, epochs=30, batch_size=8, verbose=0)
train_loss, train_acc = model.evaluate(X_train_seq, y_train, verbose=0)
print(f"\nTrain accuracy: {train_acc:.2f}")

# ---------- 6. Evaluate ----------
test_loss, test_acc = model.evaluate(X_test_seq, y_test, verbose=0)
print(f"Test accuracy : {test_acc:.2f}")

# ---------- 7. Spam keywords (optional extra check) ----------
SPAM_KEYWORDS = ["discount", "offer", "free", "win", "winner", "prize", "cash",
                 "cashback", "urgent", "sale", "deal", "buy now", "click here",
                 "claim", "congratulations", "coupon", "voucher", "cheap",
                 "bonus", "guaranteed", "loan", "lottery", "subscribe"]

def find_keywords(text):
    t = text.lower()
    return [k for k in SPAM_KEYWORDS
            if re.search(r"\b" + re.escape(k) + r"(s|es)?\b", t)]

# ---------- 8. Predict on new messages ----------
def check(message):
    seq = vectorizer([message]).numpy()
    prob = float(model.predict(seq, verbose=0)[0][0])
    hits = find_keywords(message)
    is_spam = prob >= 0.5 or len(hits) >= 2

    print(f"\nMessage : {message}")
    print(f"Spam probability (RNN): {prob:.2f}")
    print(f"Keywords found        : {hits if hits else 'none'}")
    print("Result                :", "SPAM" if is_spam else "NOT SPAM")

check("Huge discount! Special offer, buy now and get free shipping")
check("Hi, are we still meeting tomorrow for the project discussion?")

while True:
    msg = input("\nEnter a message (or 'quit'): ")
    if msg.lower() == "quit":
        break
    check(msg)