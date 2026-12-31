"""Small retrieval-based intent classifier and explicit delivery state machine."""
from collections import Counter
from math import log, sqrt
import re

EXAMPLES = {
    "track": ["track my order", "where is my package", "check delivery status",
              "when will my parcel arrive", "where is it", "estimated arrival time",
              "track", "delivery update", "track it", "tracking"],
    "reschedule": ["change my delivery date", "reschedule my order", "deliver it tomorrow",
                   "move delivery to friday", "postpone my parcel", "another day",
                   "reschedule", "change it", "move it", "deliver later"],
    "human": ["talk to a human", "speak to a person", "customer support", "agent"],
    "greet": ["hello", "hi", "hey", "good morning"]
}
DOCS = [(key, set(s.split())) for key, phrases in EXAMPLES.items() for s in phrases]
DF = Counter(word for _, words in DOCS for word in words)
IDF = {w: 1 + log((1 + len(DOCS))/(1 + n)) for w, n in DF.items()}
NUMBERS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
ORDERS = {"4821": "today, 4 to 6 PM", "7352": "tomorrow, 10 AM to noon"}


def classify(text):
    # Binary term frequencies. Ignore greetings attached to a longer question.
    terms = set(text.split()).intersection(IDF)
    if terms - {"hello", "hi", "hey"}:
        terms -= {"hello", "hi", "hey"}
    if not terms - set("my it is i a to the will me can delivery order".split()):
        return "unknown"

    def norm2(words):
        return sum(IDF[w]**2 for w in words)

    scores = [(norm2(words & terms)/sqrt(norm2(words)*norm2(terms)), label)
              for label, words in DOCS]
    score, label = max(scores)
    return label if score >= 0.45 else "unknown"


def new_state():
    return dict(orders=ORDERS.copy(), order=None, intent=None, day=None)


def respond(state, message):
    text = " ".join(re.findall(r"[a-z0-9]+", message.lower()))
    words = text.split()
    numeric = " ".join(NUMBERS.get(w, w) for w in words)
    number = re.search(r"\b\d{4,}\b", re.sub(r"(?<=\d) +(?=\d)", "", numeric))
    date = re.search(r"\b(tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", text)
    label = classify(text)

    def reply(answer, intent, step="Ready"):
        return dict(text=answer, intent=intent, step=step, order=state["order"])

    def finish(answer, intent):
        state.update(intent=None, day=None)
        return reply(answer, intent)

    if re.search(r"\b(no|cancel|stop|never mind|nevermind)\b", text):
        return finish("No changes made. How else can I help?", "cancel")
    if label == "human":
        return finish("This demo can’t place a call. I can help with tracking or rescheduling.", "human")
    if (state["intent"] == "reschedule" and state["order"] and state["day"]
            and text in {"yes", "confirm", "yes please", "go ahead", "yes confirm"}):
        slot = state["day"] + ", 10 AM to noon"
        state["orders"][state["order"]] = slot
        return finish(f"Done. Order {state['order']} is scheduled for {slot}.", "confirmed")

    if label in ("track", "reschedule"):
        if state["intent"] != label:
            state["day"] = None
        state["intent"] = label
    if date and label != "track":
        state.update(intent="reschedule", day=date.group())
    if number:
        state["intent"] = state["intent"] or "track"
        state["order"] = number.group() if number.group() in state["orders"] else None
        if not state["order"]:
            return reply("I couldn’t find that order. Try 4821 or 7352.", state["intent"], "Need order ID")
    intent, order, day = state["intent"], state["order"], state["day"]
    if not intent:
        return reply("I can track a package or change its delivery day. Which would you like?", label)
    if not order:
        return reply("What’s your four-digit order number?", intent, "Need order ID")
    if intent == "track":
        return finish(f"Order {order} is in transit. Delivery is due {state['orders'][order]}.", intent)
    if not day:
        return reply("Which day works? Say tomorrow or a weekday.", intent, "Need day")
    return reply(f"Move order {order} to {day}, 10 AM to noon? Say yes or no.", intent, "Confirm change")
