"""Fixed prompt grid: subject x setting. Every subject and every setting appears in training,
but the 24 held-out pairs never do, so the code-only generator is tested on new combinations."""
SUBJECTS = ["a red apple", "a golden retriever dog", "a white church with a tall steeple", "a blue sports car",
            "an orange parachute", "a sailboat with white sails", "a black and white cat", "a green tree",
            "a yellow school bus", "a brown wooden chair", "a pink flower", "a silver airplane"]
SETTINGS = ["on a sunny beach", "in a snowy field", "at night under street lights", "in a green forest",
            "against a plain white background", "in a desert at sunset"]
PAIRS = [(i, j) for i in range(len(SUBJECTS)) for j in range(len(SETTINGS))]
# held-out: two settings per subject, rotated so each setting is held out 4 times
HELD = {(i, (i + d) % len(SETTINGS)) for i in range(len(SUBJECTS)) for d in (0, 3)}
TRAIN = [p for p in PAIRS if p not in HELD]
TEST = [p for p in PAIRS if p in HELD]

def text(i, j):
    return f"A photo of {SUBJECTS[i]} {SETTINGS[j]}."
