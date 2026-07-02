"""
RULE-BASED CHATBOT
===================
A simple chatbot that uses if-else / dictionary-based pattern matching
(NO Machine Learning involved — pure logic-driven rules).

Author: Teaching demo for Kajal Singh, Tribhuvan College
"""

# ==========================================================
# VERSION 1: BEGINNER — Plain if-elif logic
# ==========================================================

def chatbot_beginner(user_input):
    """
    Simple rule-based chatbot using if-elif conditions.

    Parameters:
        user_input (str): raw text typed by the user

    Returns:
        str: chatbot's response
    """
    # Step 1: Preprocessing — convert to lowercase so "Hi" and "hi" match same rule
    text = user_input.lower().strip()

    # Step 2: Rule matching using if-elif (each condition = one "rule")
    if "hello" in text or "hi" in text:
        return "Hello! How can I help you today?"
    elif "your name" in text:
        return "I am a simple rule-based chatbot."
    elif "how are you" in text:
        return "I'm just a program, but I'm working fine!"
    elif "help" in text:
        return "Sure, tell me what you need help with."
    elif "bye" in text or "exit" in text:
        return "Goodbye! Have a nice day."
    else:
        # Fallback rule — triggers when no condition matches
        return "Sorry, I didn't understand that. Can you rephrase?"


# ==========================================================
# VERSION 2: ADVANCED — Dictionary + keyword matching
# ==========================================================
# More scalable: adding a new rule = adding one dictionary entry,
# instead of writing a new elif block.

RULES = {
    ("hello", "hi", "hey"): "Hello! How can I assist you today?",
    ("name",): "I am a rule-based chatbot built with Python.",
    ("how are you",): "I'm functioning as expected. Thanks for asking!",
    ("help", "support"): "I can answer basic questions. Try asking about my name or how I work.",
    ("weather",): "I can't check live weather yet — I'm a rule-based bot, not connected to the internet.",
    ("bye", "exit", "goodbye"): "Goodbye! Take care.",
}

def chatbot_advanced(user_input):
    """
    Dictionary-driven rule-based chatbot.
    Loops through RULES and checks if any keyword-tuple matches the input.

    Time Complexity : O(n * m)
        n = number of rule groups in RULES
        m = average number of keywords per group
        (For a small rulebook this is effectively instant.)
    Space Complexity: O(n) to store the RULES dictionary.
    """
    text = user_input.lower().strip()

    for keywords, response in RULES.items():
        # any() checks if ANY keyword in the tuple is present in user text
        if any(keyword in text for keyword in keywords):
            return response

    return "Sorry, I don't have a rule for that yet."


# ==========================================================
# DRIVER CODE — Interactive chat loop
# ==========================================================

if __name__ == "__main__":
    print("Rule-Based Chatbot (type 'bye' to exit)")
    print("-" * 45)

    while True:
        user_msg = input("You: ")

        # Using the advanced version here; swap with chatbot_beginner() to compare
        reply = chatbot_advanced(user_msg)
        print("Bot:", reply)

        if "bye" in user_msg.lower() or "exit" in user_msg.lower():
            break