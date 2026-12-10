import nltk
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet

# One-time downloads
nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("wordnet")
nltk.download("omw-1.4")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")

text = "The children were running faster than the studies suggested, and better dogs are playing"

tokens = word_tokenize(text.lower())

# Stemming: chops suffixes using rules (fast, may produce non-words)
porter = PorterStemmer()
snowball = SnowballStemmer("english")

# Lemmatization: uses a dictionary to return the real base word
lemmatizer = WordNetLemmatizer()

def get_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

pos_tags = nltk.pos_tag(tokens)

print(f"{'Word':<12}{'Porter':<12}{'Snowball':<12}{'Lemma'}")
print("-" * 48)
for word, tag in pos_tags:
    print(
        f"{word:<12}"
        f"{porter.stem(word):<12}"
        f"{snowball.stem(word):<12}"
        f"{lemmatizer.lemmatize(word, get_pos(tag))}"
    )