import re
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# ---------- 1. Spam keywords (add or remove your own) ----------
SPAM_KEYWORDS = [
    "discount", "offer", "free", "win", "winner", "prize", "cash", "cashback",
    "urgent", "limited time", "sale", "deal", "buy now", "click here", "claim",
    "congratulations", "coupon", "voucher", "cheap", "bonus", "guaranteed",
    "risk-free", "loan", "credit", "act now", "exclusive", "lottery",
    "subscribe", "unsubscribe", "earn money", "no cost", "order now",
]

def find_keywords(text):
    """Return the spam keywords found in the text (matches plurals too)."""
    t = text.lower()
    return [k for k in SPAM_KEYWORDS
            if re.search(r"\b" + re.escape(k) + r"(s|es)?\b", t)]

# ---------- 2. Extra training examples using your keywords ----------
extra_spam = [
    "Huge discount today only! Get 70% off all products",
    "Special offer just for you, buy now and save big",
    "Exclusive deal: free coupon inside, claim your voucher now",
    "Limited time sale! Discounts up to 80%, order now",
    "Congratulations winner! Claim your free cash prize",
    "Act now! Risk-free loan offer, guaranteed approval",
    "Get cashback and a bonus on your first order, click here",
    "Cheap deals and amazing discounts, unsubscribe anytime",
]
extra_ham = [
    "Can you send me the project report by tomorrow?",
    "The meeting is at 10 am in the conference room",
    "Please review the offer letter and let me know your thoughts",
    "Thanks for your help yesterday, see you at lunch",
]

# ---------- 3. Load the dataset ----------
df = pd.read_csv(r"C:\Users\user\OneDrive\Desktop\dec8\spam.csv", encoding="latin-1")[["v1", "v2"]]
df.columns = ["label", "text"]
df["label_num"] = df["label"].map({"ham": 0, "spam": 1})
print(df["label"].value_counts())

# ---------- 4. Split into train and test ----------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label_num"], test_size=0.2, random_state=42
)

# Add the extra examples (repeated 5 times so the model notices them)
X_train = pd.concat([X_train, pd.Series(extra_spam * 5 + extra_ham * 5)],
                    ignore_index=True)
y_train = pd.concat([y_train, pd.Series([1] * len(extra_spam) * 5 +
                                        [0] * len(extra_ham) * 5)],
                    ignore_index=True)

# ---------- 5. Tokenize and vectorize (TF-IDF) ----------
vectorizer = TfidfVectorizer(stop_words="english", lowercase=True)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# ---------- 6. Train ----------
model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ---------- 7. Evaluate ----------
pred = model.predict(X_test_vec)
print("\nAccuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=["ham", "spam"]))

# ---------- 8. Combined check: model + keywords ----------
def check(message):
    vec = vectorizer.transform([message])
    prob = model.predict_proba(vec)[0][1]      # spam probability
    hits = find_keywords(message)

    # Spam if the model says so OR 2+ spam keywords appear
    is_spam = prob >= 0.5 or len(hits) >= 2

    print(f"\nMessage : {message}")
    print(f"Spam probability (model): {prob:.2f}")
    print(f"Keywords found          : {hits if hits else 'none'}")
    print("Result                  :", "SPAM" if is_spam else "NOT SPAM")

check("Huge discount! Special offer, buy now and get free shipping")
check("Hi, are we still meeting tomorrow for the project discussion?")
check("Can you offer some feedback on my report?")

# ---------- 9. Type your own messages ----------
while True:
    msg = input("\nEnter a message (or 'quit'): ")
    if msg.lower() == "quit":
        break
    check(msg)