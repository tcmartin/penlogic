"""Token-pair relations used to score attention heads and MLP neurons.

Each relation is a list of (source string, target string). Strings are decoded token text
(leading space included). Only pairs whose two strings are both in the shared token subset are used.
"""

COUNTRY_CAPITAL = [("France", "Paris"), ("Germany", "Berlin"), ("Italy", "Rome"), ("Spain", "Madrid"),
    ("Japan", "Tokyo"), ("China", "Beijing"), ("Russia", "Moscow"), ("England", "London"), ("Egypt", "Cairo"),
    ("Greece", "Athens"), ("Ireland", "Dublin"), ("Austria", "Vienna"), ("Poland", "Warsaw"), ("Portugal", "Lisbon"),
    ("Hungary", "Budapest"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Denmark", "Copenhagen"),
    ("Finland", "Helsinki"), ("Turkey", "Ankara"), ("India", "Delhi"), ("Canada", "Ottawa"), ("Australia", "Canberra"),
    ("Cuba", "Havana"), ("Kenya", "Nairobi"), ("Peru", "Lima"), ("Chile", "Santiago"), ("Iran", "Tehran"),
    ("Iraq", "Baghdad"), ("Syria", "Damascus"), ("Israel", "Jerusalem"), ("Scotland", "Edinburgh"), ("Wales", "Cardiff"),
    ("Belgium", "Brussels"), ("Netherlands", "Amsterdam"), ("Mexico", "Mexico"), ("Korea", "Seoul"), ("Thailand", "Bangkok"),
    ("Vietnam", "Hanoi"), ("Philippines", "Manila"), ("Afghanistan", "Kabul"), ("Pakistan", "Islamabad"),
    ("Argentina", "Buenos"), ("Brazil", "Brasília"), ("Ukraine", "Kiev"), ("Romania", "Bucharest"), ("Bulgaria", "Sofia"),
    ("Serbia", "Belgrade"), ("Croatia", "Zagreb"), ("Lebanon", "Beirut"), ("Jordan", "Amman"), ("Ethiopia", "Addis"),
    ("Nigeria", "Lagos"), ("Ghana", "Accra"), ("Morocco", "Rabat"), ("Algeria", "Algiers"), ("Tunisia", "Tunis"),
    ("Libya", "Tripoli"), ("Sudan", "Khartoum"), ("Uganda", "Kampala"), ("Jamaica", "Kingston"), ("Venezuela", "Caracas"),
    ("Colombia", "Bogotá"), ("Ecuador", "Quito"), ("Bolivia", "La"), ("Indonesia", "Jakarta"), ("Malaysia", "Kuala"),
    ("Singapore", "Singapore"), ("Nepal", "Kathmandu"), ("Bangladesh", "Dhaka"), ("Mongolia", "Ulaanbaatar"),
    ("Iceland", "Reykjavík"), ("Switzerland", "Bern"), ("Czech", "Prague"), ("Slovakia", "Bratislava"), ("Latvia", "Riga"),
    ("Lithuania", "Vilnius"), ("Estonia", "Tallinn"), ("Belarus", "Minsk"), ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"),
    ("Taiwan", "Taipei"), ("Somalia", "Mogadishu"), ("Zimbabwe", "Harare"), ("Zambia", "Lusaka"), ("Angola", "Luanda"),
    ("Mozambique", "Maputo"), ("Senegal", "Dakar"), ("Mali", "Bamako"), ("Qatar", "Doha"), ("Oman", "Muscat"),
    ("Yemen", "Sanaa"), ("Kuwait", "Kuwait"), ("Saudi", "Riyadh"), ("Haiti", "Port"), ("Panama", "Panama"), ("Uruguay", "Montevideo"),
    ("Paraguay", "Asunción")]

COUNTRY_ADJ = [("France", "French"), ("Germany", "German"), ("Italy", "Italian"), ("Spain", "Spanish"), ("Japan", "Japanese"),
    ("China", "Chinese"), ("Russia", "Russian"), ("England", "English"), ("Egypt", "Egyptian"), ("Greece", "Greek"),
    ("Ireland", "Irish"), ("Austria", "Austrian"), ("Poland", "Polish"), ("Portugal", "Portuguese"), ("Hungary", "Hungarian"),
    ("Norway", "Norwegian"), ("Sweden", "Swedish"), ("Denmark", "Danish"), ("Finland", "Finnish"), ("Turkey", "Turkish"),
    ("India", "Indian"), ("Canada", "Canadian"), ("Australia", "Australian"), ("Cuba", "Cuban"), ("Mexico", "Mexican"),
    ("Korea", "Korean"), ("Brazil", "Brazilian"), ("Argentina", "Argentine"), ("Scotland", "Scottish"), ("Wales", "Welsh"),
    ("Britain", "British"), ("America", "American"), ("Israel", "Israeli"), ("Iran", "Iranian"), ("Iraq", "Iraqi"),
    ("Pakistan", "Pakistani"), ("Afghanistan", "Afghan"), ("Ukraine", "Ukrainian"), ("Romania", "Romanian"),
    ("Serbia", "Serbian"), ("Croatia", "Croatian"), ("Belgium", "Belgian"), ("Netherlands", "Dutch"), ("Switzerland", "Swiss"),
    ("Thailand", "Thai"), ("Vietnam", "Vietnamese"), ("Indonesia", "Indonesian"), ("Philippines", "Filipino"),
    ("Chile", "Chilean"), ("Peru", "Peruvian"), ("Colombia", "Colombian"), ("Venezuela", "Venezuelan"), ("Nigeria", "Nigerian"),
    ("Kenya", "Kenyan"), ("Ethiopia", "Ethiopian"), ("Morocco", "Moroccan"), ("Algeria", "Algerian"), ("Syria", "Syrian"),
    ("Lebanon", "Lebanese"), ("Iceland", "Icelandic"), ("Bulgaria", "Bulgarian"), ("Africa", "African"), ("Europe", "European"),
    ("Asia", "Asian"), ("Rome", "Roman"), ("Paris", "Parisian"), ("Jamaica", "Jamaican"), ("Mongolia", "Mongolian"),
    ("Tibet", "Tibetan"), ("Persia", "Persian"), ("Arabia", "Arab"), ("Malaysia", "Malaysian"), ("Bangladesh", "Bangladeshi"),
    ("Nepal", "Nepalese"), ("Somalia", "Somali"), ("Sudan", "Sudanese"), ("Ghana", "Ghanaian"), ("Uganda", "Ugandan"),
    ("Latvia", "Latvian"), ("Lithuania", "Lithuanian"), ("Estonia", "Estonian"), ("Slovakia", "Slovak"), ("Czech", "Czech"),
    ("Georgia", "Georgian"), ("Armenia", "Armenian"), ("Haiti", "Haitian"), ("Taiwan", "Taiwanese"), ("Tunisia", "Tunisian")]

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NUMWORDS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
ANTONYMS = [("good", "bad"), ("high", "low"), ("big", "small"), ("large", "small"), ("long", "short"), ("old", "new"),
    ("young", "old"), ("hot", "cold"), ("early", "late"), ("first", "last"), ("north", "south"), ("east", "west"),
    ("south", "north"), ("west", "east"), ("left", "right"), ("up", "down"), ("in", "out"), ("before", "after"),
    ("open", "closed"), ("black", "white"), ("white", "black"), ("dark", "light"), ("rich", "poor"), ("strong", "weak"),
    ("male", "female"), ("female", "male"), ("men", "women"), ("man", "woman"), ("king", "queen"), ("father", "mother"),
    ("mother", "father"), ("son", "daughter"), ("brother", "sister"), ("husband", "wife"), ("boy", "girl"),
    ("win", "lose"), ("won", "lost"), ("positive", "negative"), ("major", "minor"), ("upper", "lower"), ("inner", "outer"),
    ("internal", "external"), ("maximum", "minimum"), ("increase", "decrease"), ("start", "end"), ("begin", "end"),
    ("true", "false"), ("yes", "no"), ("public", "private"), ("modern", "ancient"), ("war", "peace"), ("day", "night"),
    ("summer", "winter"), ("winter", "summer"), ("heaven", "hell"), ("life", "death"), ("birth", "death"),
    ("buy", "sell"), ("import", "export"), ("input", "output"), ("success", "failure"), ("friend", "enemy"),
    ("he", "she"), ("his", "her"), ("him", "her"), ("Mr", "Mrs")]

BRACKETS = [("(", ")"), ("[", "]"), ("{", "}"), (" (", ")"), (" [", "]"), (" {", "}"), ('"', '"'), (" \"", "\""), ("<", ">"), (" <", ">")]


def _sp(pairs):
    return [(" " + a, " " + b) for a, b in pairs]


def _succ(seq):
    return [(" " + seq[i], " " + seq[i + 1]) for i in range(len(seq) - 1)]


def build(subset_strings):
    S = set(subset_strings)
    rel = {
        "country_capital": _sp(COUNTRY_CAPITAL),
        "capital_country": [(b, a) for a, b in _sp(COUNTRY_CAPITAL)],
        "country_adj": _sp(COUNTRY_ADJ),
        "adj_country": [(b, a) for a, b in _sp(COUNTRY_ADJ)],
        "month_next": _succ(MONTHS),
        "day_next": _succ(DAYS),
        "numword_next": _succ(NUMWORDS),
        "ordinal_next": _succ(ORDINALS),
        "digit_next": [(str(i), str(i + 1)) for i in range(9)],
        "antonym": _sp(ANTONYMS),
        "bracket_close": BRACKETS,
    }
    # morphology, mined from the subset itself
    words = [s for s in subset_strings if s.startswith(" ") and s[1:].isalpha() and s[1:].islower() and len(s) >= 5]
    rel["plural"] = [(w, w + "s") for w in words if w + "s" in S][:300]
    rel["singular"] = [(b, a) for a, b in rel["plural"]]
    rel["past_ed"] = [(w, w + "ed") for w in words if w + "ed" in S][:300]
    rel["ing"] = [(w, w + "ing") for w in words if w + "ing" in S][:300]
    rel["capitalize"] = [(w, " " + w[1].upper() + w[2:]) for w in words if " " + w[1].upper() + w[2:] in S][:300]
    rel["lowercase"] = [(b, a) for a, b in rel["capitalize"]]
    rel["nospace"] = [(w, w[1:]) for w in words if w[1:] in S][:300]   # " word" -> "word"
    out = {}
    for k, v in rel.items():
        v = [(a, b) for a, b in v if a in S and b in S and a != b]
        if len(v) >= 4:
            out[k] = v
    return out
