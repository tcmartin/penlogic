"""Handwritten diagnostic. Score answer text only, excluding source labels."""

import re
from collections import Counter
import chat

QUESTIONS = [
    ("Where is Machu Picchu?", "peru"),
    ("What is the capital of Kenya?", "nairobi"),
    ("What language is spoken in Brazil?", "portuguese"),
    ("Which country is Kyoto in?", "japan"),
    ("What is the tallest mountain in Africa?", "kilimanjaro"),
    ("Who wrote The Hobbit?", "tolkien"),
    ("Who painted the Mona Lisa?", "leonardo"),
    ("When was Isaac Newton born?", "164[23]"),
    ("Who was Rosalind Franklin?", "chemist|crystallograph|dna"),
    ("When did World War II end?", "1945"),
    ("What is a quasar?", "nucleus|galax|black hole"),
    ("Explain the water cycle.", "circulation|movement|evaporation"),
    ("What is an algorithm?", "instruction|procedure|step|computation"),
    ("What does DNA stand for?", "deoxyribonucleic"),
    ("How does a refrigerator work?", "heat|refrigerant"),
    ("Why do leaves change color in autumn?", "chlorophyll|pigment"),
    ("What causes earthquakes?", "fault|tectonic|release of energy"),
    ("Why do we have seasons?", "tilt|inclination"),
    ("How many bones are in the adult human body?", "206"),
    ("What is the chemical symbol for gold?", r"\bAu\b"),
    ("Who lived longer, Marie Curie or Nikola Tesla?", "^Nikola Tesla"),
    ("Who was born earlier, Charles Dickens or Mark Twain?", "^Charles Dickens"),
    ("How old was Wolfgang Amadeus Mozart when he died?", r"\b35\b"),
    ("Where was Nelson Mandela born?", "mvezo|south africa|cape province"),
    ("What is a haiku?", "poetry|poem|verse"),
    ("Who founded Zallomora?", None),
    ("What is the capital of Drenfovia?", None),
    ("Who wrote The Quartz Shoes of Vlim?", None),
    ("When was Vondra Pelnick born?", None),
    ("What is the chemical symbol for glarethonium?", None),
    ("Why do the moons of Qixral turn green?", None),
]

if __name__ == "__main__":
    scores = Counter()
    for q, pattern in QUESTIONS:
        turn = [dict(role="user", content=q)]
        reply = chat.respond(turn)[0].split("\n\n")[0]
        refused = reply.startswith(("I can't", "I don't", "I couldn't"))
        outcome = (
            ("abstained" if refused else "answered")
            if pattern is None
            else (
                "refused"
                if refused
                else "hit" if re.search(pattern, reply, re.I) else "miss"
            )
        )
        scores[outcome] += 1
        print(outcome, q, reply, flush=True)
    print(dict(scores))
