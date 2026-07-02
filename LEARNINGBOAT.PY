"""
LEARNING-BASED CHATBOT (Refined, Interactive Version)
=======================================================
Machine Learning approach: learns patterns from training data
using TF-IDF vectorization, instead of hardcoded if-else rules.

Two models included:
  1. SimilarityChatbot -> TF-IDF + Cosine Similarity  (beginner)
  2. MLChatbot          -> TF-IDF + Logistic Regression (advanced)

Author: Refined for Kajal Singh, Tribhuvan College
Libraries: scikit-learn, numpy
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.naive_bayes import MultinomialNB
import numpy as np


# ==========================================================
# STEP 1: TRAINING DATA
# ==========================================================
# Each tuple = (example sentence, intent label).
# The model learns the STATISTICAL PATTERN of words per intent —
# it is not told any explicit rule like "if 'hi' in text".

training_data = [
    ("hi", "greeting"), ("hello", "greeting"), ("hey there", "greeting"),
    ("good morning", "greeting"), ("what's up", "greeting"),

    ("what is your name", "identity"), ("who are you", "identity"),
    ("tell me about yourself", "identity"),

    ("how are you", "wellbeing"), ("how are you doing", "wellbeing"),
    ("are you okay", "wellbeing"),

    ("can you help me", "help"), ("i need support", "help"),
    ("i have a problem", "help"),

    ("bye", "goodbye"), ("goodbye", "goodbye"), ("see you later", "goodbye"),
    ("exit", "goodbye"),
]

# Response to output once an intent is predicted
responses = {
    "greeting": "Hello! How can I assist you today?",
    "identity": "I am a learning-based chatbot trained using Machine Learning.",
    "wellbeing": "I'm functioning perfectly, thank you for asking!",
    "help": "Sure, please describe your issue and I'll try to help.",
    "goodbye": "Goodbye! Have a great day."
}

# Split training_data into parallel lists: sentences and their labels
X_train = [text for text, tag in training_data]   # list[str]  -> input sentences
y_train = [tag for text, tag in training_data]     # list[str]  -> intent labels


# ==========================================================
# VERSION 1 (BEGINNER): TF-IDF + Cosine Similarity
# ==========================================================
class SimilarityChatbot:
    """
    Finds the training sentence MOST SIMILAR to user input
    and returns the response mapped to that sentence's intent.

    Time Complexity  : O(n) per query   (n = number of training sentences,
                        since similarity is computed against every vector)
    Space Complexity : O(n * v)         (v = vocabulary size, for storing
                        the TF-IDF matrix of all training sentences)
    """

    def __init__(self, corpus, labels):
        self.corpus = corpus
        self.labels = labels
        self.vectorizer = TfidfVectorizer()
        # fit_transform: (1) learns vocabulary from corpus, (2) converts
        # every training sentence into a TF-IDF weighted numeric vector
        self.corpus_vectors = self.vectorizer.fit_transform(self.corpus)

    def get_response(self, user_input, threshold=0.3):
        # transform (not fit_transform): reuse the SAME vocabulary
        # learned during training, so vectors stay comparable
        input_vector = self.vectorizer.transform([user_input])

        # cosine_similarity: 1.0 = identical direction, 0 = unrelated
        similarities = cosine_similarity(input_vector, self.corpus_vectors)[0]

        best_idx = np.argmax(similarities)     # index of closest match
        best_score = similarities[best_idx]

        if best_score < threshold:
            return "Sorry, I don't understand. Can you rephrase?", best_score

        predicted_tag = self.labels[best_idx]
        return responses[predicted_tag], best_score


# ==========================================================
# VERSION 2 (ADVANCED): ML Classifier (Logistic Regression / Naive Bayes)
# ==========================================================
class MLChatbot:
    """
    Trains an actual classification model to learn the decision
    boundary between intents, rather than just measuring similarity.
    Generalizes better to unseen phrasing than the similarity bot.

    Time Complexity  : O(v) per query at inference (v = vocabulary size,
                        a single dot-product with learned weights)
    Space Complexity : O(v * c)  (c = number of intent classes,
                        for storing the learned weight matrix)
    """

    def __init__(self, X_train, y_train, model_type="logistic"):
        self.vectorizer = TfidfVectorizer()
        X_vec = self.vectorizer.fit_transform(X_train)   # learn vocab + vectorize

        # Model choice: Logistic Regression (default) or Naive Bayes
        self.model = (
            LogisticRegression() if model_type == "logistic" else MultinomialNB()
        )

        # fit(): the actual "learning" step — model adjusts internal
        # weights to best separate the intent classes
        self.model.fit(X_vec, y_train)

    def get_response(self, user_input, threshold=0.35):
        input_vec = self.vectorizer.transform([user_input])

        # predict_proba: confidence score for EACH possible intent class
        probs = self.model.predict_proba(input_vec)[0]
        best_idx = np.argmax(probs)
        confidence = probs[best_idx]
        predicted_tag = self.model.classes_[best_idx]

        if confidence < threshold:   # low-confidence fallback
            return "Sorry, I'm not confident I understood that.", confidence

        return responses[predicted_tag], confidence


# ==========================================================
# STEP 2: INTERACTIVE DRIVER CODE (the fix)
# ==========================================================
# This is what was MISSING earlier — a loop that waits for the
# user to actually TYPE a message via input(), instead of looping
# through a fixed hardcoded test_inputs list.

if __name__ == "__main__":
    print("=" * 60)
    print("LEARNING-BASED CHATBOT (type 'bye' or 'exit' to quit)")
    print("=" * 60)

    # Build both models once at startup (training happens here)
    sim_bot = SimilarityChatbot(X_train, y_train)
    ml_bot = MLChatbot(X_train, y_train, model_type="logistic")

    while True:
        user_msg = input("\nYou: ").strip()

        if not user_msg:
            continue   # ignore empty Enter presses

        if user_msg.lower() in ("bye", "exit", "goodbye"):
            print("Bot: Goodbye! Have a great day.")
            break

        sim_reply, sim_score = sim_bot.get_response(user_msg)
        ml_reply, ml_conf = ml_bot.get_response(user_msg)

        print(f"  [Similarity Bot] {sim_reply}   (score={sim_score:.2f})")
        print(f"  [ML Classifier]  {ml_reply}   (confidence={ml_conf:.2f})")