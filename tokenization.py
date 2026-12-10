import re
from collections import Counter

import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from transformers import AutoTokenizer

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# ---------- 1. Set your file ----------
FILE = "Dharanika_M_HR_avasoft.pdf"   # <-- change the extension to match yours

# ---------- 2. Read the file based on its type ----------
def read_file(path):
    ext = path.lower().rsplit(".", 1)[-1]
    if ext == "txt":
        return open(path, encoding="utf-8", errors="ignore").read()
    if ext == "csv":
        import pandas as pd
        return " ".join(pd.read_csv(path).astype(str).values.flatten())
    if ext == "pdf":
        from pypdf import PdfReader
        return " ".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if ext == "docx":
        from docx import Document
        return " ".join(p.text for p in Document(path).paragraphs)
    raise ValueError("Unsupported file type: " + ext)

text = read_file(FILE)
print("Characters read:", len(text))

# ---------- 3. Tokenization ----------
regex_tokens = re.findall(r"\w+", text.lower())
sentences = sent_tokenize(text)
words = word_tokenize(text)

# ---------- 4. Clean tokens ----------
stop_words = set(stopwords.words("english"))
clean_tokens = [w.lower() for w in words if w.isalpha() and w.lower() not in stop_words]

# ---------- 5. Subword tokens (BERT) ----------
bert = AutoTokenizer.from_pretrained("bert-base-uncased")
subwords = bert.tokenize(text[:2000])   # first 2000 characters as a sample

# ---------- 6. Results ----------
print("\nSentences:", len(sentences))
print("First 3 sentences:", sentences[:3])
print("\nWord tokens (first 30):", words[:30])
print("\nClean tokens (first 30):", clean_tokens[:30])
print("\nSubword tokens (first 30):", subwords[:30])
print("\nTop 10 words:", Counter(clean_tokens).most_common(10))

# ---------- 7. Save ----------
with open("tokens_output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(clean_tokens))
print("\nSaved clean tokens to tokens_output.txt")