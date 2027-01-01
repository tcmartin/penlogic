"""Hand-written word data for the relation benchmarks and the known-operation library.

Ground truth only. The library's known relations come from these lists (as a lookup op) and, separately,
from weight-derived tables; the benchmark measures both.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")

IRREG_PAST = dict(x.split(":") for x in """go:went eat:ate run:ran see:saw take:took give:gave write:wrote sing:sang swim:swam
buy:bought think:thought bring:brought teach:taught drive:drove speak:spoke fly:flew break:broke choose:chose
forget:forgot catch:caught fall:fell begin:began become:became build:built come:came do:did draw:drew drink:drank
feel:felt find:found get:got grow:grew have:had hear:heard hold:held keep:kept know:knew leave:left lose:lost
make:made meet:met pay:paid ride:rode ring:rang rise:rose say:said sell:sold send:sent shake:shook shoot:shot
sit:sat sleep:slept spend:spent stand:stood steal:stole strike:struck swear:swore tear:tore tell:told throw:threw
understand:understood wake:woke wear:wore win:won bite:bit blow:blew dig:dug feed:fed fight:fought freeze:froze
hang:hung hide:hid lead:led lend:lent light:lit mean:meant seek:sought shine:shone sink:sank slide:slid
spin:spun spring:sprang sting:stung stink:stank swing:swung weep:wept bleed:bled breed:bred creep:crept
flee:fled forgive:forgave kneel:knelt deal:dealt dream:dreamt""".split())
REG_VERBS = """walk play jump talk call ask work look use want help start turn move live believe happen
open close clean cook dance kiss laugh learn listen love marry need paint pick plant pull push rain
rest save smile smell stay stop try wait wash watch wish worry carry cry study hurry reply kick kill
climb cross fill finish follow hate join kick knock land like mark match melt miss offer order own
pack park pass pray prefer print promise protect punch receive record relax remember repeat return
roll rush search share shout show sign solve spell spill start step suggest support surprise taste
thank touch train travel trust visit vote wander warn whisper wonder yell""".split()


def reg_past(v):
    if v.endswith("e"):
        return v + "d"
    if v.endswith("y") and v[-2] not in "aeiou":
        return v[:-1] + "ied"
    if v in ("stop", "plan", "drop", "ship", "step", "shop", "rob", "hug", "beg", "nod", "rub", "grab", "trip", "slip", "chat", "pat", "hop", "mop"):
        return v + v[-1] + "ed"
    return v + "ed"


def ing(v):
    if v in ("be", "see", "flee", "agree", "free"):
        return v + "ing"
    if v.endswith("ie"):
        return v[:-2] + "ying"
    if v.endswith("e") and not v.endswith("ee"):
        return v[:-1] + "ing"
    if v in ("stop", "run", "swim", "sit", "get", "put", "cut", "hit", "shop", "plan", "drop", "begin", "win", "dig", "step", "set", "let", "spin", "shut", "rob", "hug", "beg", "nod", "rub", "grab", "trip", "slip", "chat", "hop", "mop"):
        return v + v[-1] + "ing"
    return v + "ing"


PAST = dict(IRREG_PAST)
PAST.update({v: reg_past(v) for v in REG_VERBS})
ING = {v: ing(v) for v in list(IRREG_PAST) + REG_VERBS}

IRREG_PLURAL = dict(x.split(":") for x in """child:children foot:feet tooth:teeth mouse:mice man:men woman:women goose:geese person:people
leaf:leaves knife:knives wife:wives life:lives wolf:wolves half:halves loaf:loaves shelf:shelves thief:thieves
calf:calves ox:oxen cactus:cacti fungus:fungi crisis:crises analysis:analyses phenomenon:phenomena
criterion:criteria sheep:sheep fish:fish deer:deer potato:potatoes tomato:tomatoes hero:heroes echo:echoes""".split())
NOUNS = """cat dog house car tree book city baby party country church box bus dish glass boy girl table chair
window door river mountain bird horse cow pig duck key toy day road bridge king queen friend student
teacher doctor farmer animal flower apple banana orange egg cup plate spoon fork watch bottle bag hat
shoe shirt coat ring star planet ocean lake island forest field garden school hospital bank shop market
computer phone camera game song story letter word idea problem question answer lady family body
company army factory library hobby puppy berry cherry city fox kiss wish bench beach brush class dress
prize quiz match lunch""".split()


def reg_plural(n):
    if n.endswith(("s", "x", "z", "ch", "sh")):
        return n + "es"
    if n.endswith("y") and n[-2] not in "aeiou":
        return n[:-1] + "ies"
    return n + "s"


PLURAL = {n: reg_plural(n) for n in NOUNS}
PLURAL.update(IRREG_PLURAL)

COMPARATIVE = dict(x.split(":") for x in """big:bigger small:smaller fast:faster slow:slower tall:taller short:shorter old:older young:younger
hot:hotter cold:colder good:better bad:worse happy:happier easy:easier hard:harder strong:stronger weak:weaker
rich:richer poor:poorer long:longer high:higher low:lower large:larger wide:wider deep:deeper heavy:heavier
light:lighter dark:darker bright:brighter clean:cleaner dirty:dirtier quick:quicker loud:louder quiet:quieter
cheap:cheaper safe:safer close:closer far:farther near:nearer warm:warmer cool:cooler thin:thinner fat:fatter
sad:sadder wet:wetter dry:drier busy:busier funny:funnier pretty:prettier ugly:uglier smart:smarter
soft:softer sweet:sweeter simple:simpler nice:nicer late:later early:earlier""".split())
SUPERLATIVE = {a: (c[:-2] + "est" if c.endswith("er") else {"better": "best", "worse": "worst", "farther": "farthest"}.get(c, c))
               for a, c in COMPARATIVE.items()}
SUPERLATIVE.update({"good": "best", "bad": "worst", "far": "farthest"})

CAPITAL = dict(x.split(":") for x in """France:Paris Japan:Tokyo Italy:Rome Germany:Berlin Spain:Madrid Russia:Moscow Egypt:Cairo
Greece:Athens Kenya:Nairobi Peru:Lima Norway:Oslo Sweden:Stockholm Poland:Warsaw Austria:Vienna Ireland:Dublin
Portugal:Lisbon Cuba:Havana Thailand:Bangkok Iran:Tehran Iraq:Baghdad Chile:Santiago Finland:Helsinki
Denmark:Copenhagen Hungary:Budapest Belgium:Brussels Ukraine:Kyiv Turkey:Ankara Canada:Ottawa
Australia:Canberra China:Beijing India:Delhi Vietnam:Hanoi Colombia:Bogota Venezuela:Caracas
Afghanistan:Kabul Syria:Damascus Lebanon:Beirut Nepal:Kathmandu England:London Scotland:Edinburgh
Wales:Cardiff Mexico:Mexico Brazil:Brasilia Argentina:Buenos Korea:Seoul Philippines:Manila
Indonesia:Jakarta Malaysia:Kuala Pakistan:Islamabad Bangladesh:Dhaka Nigeria:Abuja Ghana:Accra
Ethiopia:Addis Morocco:Rabat Algeria:Algiers Tunisia:Tunis Libya:Tripoli Sudan:Khartoum Israel:Jerusalem
Jordan:Amman Qatar:Doha Romania:Bucharest Bulgaria:Sofia Serbia:Belgrade Croatia:Zagreb Switzerland:Bern
Netherlands:Amsterdam Czech:Prague Slovakia:Bratislava Iceland:Reykjavik Estonia:Tallinn Latvia:Riga
Lithuania:Vilnius Belarus:Minsk Georgia:Tbilisi Armenia:Yerevan Mongolia:Ulaanbaatar Cambodia:Phnom
Uganda:Kampala Zimbabwe:Harare Zambia:Lusaka Senegal:Dakar Jamaica:Kingston Ecuador:Quito Bolivia:Sucre
Uruguay:Montevideo Paraguay:Asuncion Panama:Panama""".split())
LANGUAGE = dict(x.split(":") for x in """France:French Germany:German Spain:Spanish Italy:Italian Japan:Japanese China:Chinese
Russia:Russian Brazil:Portuguese Portugal:Portuguese Greece:Greek Poland:Polish Sweden:Swedish Norway:Norwegian
Finland:Finnish Turkey:Turkish Korea:Korean Netherlands:Dutch Israel:Hebrew Iran:Persian Mexico:Spanish
Egypt:Arabic Hungary:Hungarian Denmark:Danish Thailand:Thai Vietnam:Vietnamese Ukraine:Ukrainian
Romania:Romanian Bulgaria:Bulgarian Serbia:Serbian Croatia:Croatian Czech:Czech Iceland:Icelandic
Estonia:Estonian Latvia:Latvian Lithuania:Lithuanian Indonesia:Indonesian Malaysia:Malay Argentina:Spanish
Chile:Spanish Peru:Spanish Cuba:Spanish Colombia:Spanish Austria:German England:English Australia:English
Ireland:English Canada:English Pakistan:Urdu Bangladesh:Bengali Ethiopia:Amharic Kenya:Swahili
Georgia:Georgian Armenia:Armenian Mongolia:Mongolian Cambodia:Khmer Nepal:Nepali""".split())
ADJECTIVE = dict(x.split(":") for x in """France:French Germany:German Spain:Spanish Italy:Italian Japan:Japanese China:Chinese
Russia:Russian Brazil:Brazilian Portugal:Portuguese Greece:Greek Poland:Polish Sweden:Swedish Norway:Norwegian
Finland:Finnish Turkey:Turkish Korea:Korean Netherlands:Dutch Israel:Israeli Iran:Iranian Mexico:Mexican
Egypt:Egyptian Hungary:Hungarian Denmark:Danish Thailand:Thai Vietnam:Vietnamese Ukraine:Ukrainian
Canada:Canadian Australia:Australian India:Indian Ireland:Irish England:English Scotland:Scottish
Kenya:Kenyan Peru:Peruvian Cuba:Cuban Chile:Chilean Argentina:Argentine Colombia:Colombian
Austria:Austrian Belgium:Belgian Switzerland:Swiss Nigeria:Nigerian Pakistan:Pakistani Iraq:Iraqi
Syria:Syrian Lebanon:Lebanese Morocco:Moroccan Ethiopia:Ethiopian Ghana:Ghanaian Romania:Romanian""".split())

MONTHS = "January February March April May June July August September October November December".split()
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
NUMWORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth".split()
NEXT_MONTH = {MONTHS[i]: MONTHS[(i + 1) % 12] for i in range(12)}
PREV_DAY = {DAYS[i]: DAYS[(i - 1) % 7] for i in range(7)}
NEXT_DAY = {DAYS[i]: DAYS[(i + 1) % 7] for i in range(7)}
NEXT_NUMWORD = {NUMWORDS[i]: NUMWORDS[i + 1] for i in range(len(NUMWORDS) - 1)}
NUMWORD_DIGIT = {NUMWORDS[i]: str(i) for i in range(len(NUMWORDS))}
NUM_ORDINAL = {NUMWORDS[i + 1]: ORDINALS[i] for i in range(len(ORDINALS))}

GENDER = dict(x.split(":") for x in """king:queen man:woman boy:girl father:mother son:daughter brother:sister husband:wife
uncle:aunt nephew:niece actor:actress prince:princess lord:lady sir:madam waiter:waitress god:goddess
host:hostess hero:heroine emperor:empress duke:duchess male:female gentleman:lady grandfather:grandmother
grandson:granddaughter stepfather:stepmother boyfriend:girlfriend monk:nun wizard:witch bull:cow
stallion:mare rooster:hen groom:bride mr:mrs he:she him:her his:hers""".split())

# semantic categories for made-up label tasks (Pan et al.'s "abstract labels", with word inputs)
CATEGORIES = {
    "animal": "dog cat horse cow pig sheep goat lion tiger bear wolf fox rabbit deer mouse rat elephant monkey zebra giraffe camel donkey squirrel kangaroo".split(),
    "fruit": "apple banana orange grape lemon cherry peach pear plum mango melon berry strawberry pineapple apricot lime coconut kiwi papaya fig".split(),
    "color": "red blue green yellow purple orange pink brown black white gray violet crimson scarlet turquoise beige maroon navy teal magenta".split(),
    "vehicle": "car truck bus train bicycle motorcycle boat ship plane airplane helicopter tractor van taxi scooter tram subway jeep wagon canoe".split(),
    "body": "hand foot head arm leg finger toe knee elbow shoulder neck nose mouth ear eye lip chin ankle wrist thumb".split(),
    "tool": "hammer saw drill wrench screwdriver pliers chisel axe shovel rake hoe knife scissors ladder file clamp trowel spade crowbar mallet".split(),
    "emotion": "happy sad angry afraid joyful anxious calm excited nervous proud ashamed jealous lonely bored grateful hopeful furious upset cheerful gloomy".split(),
    "job": "doctor teacher nurse lawyer farmer engineer pilot chef baker plumber carpenter dentist artist writer soldier driver banker judge scientist mechanic".split(),
    "clothing": "shirt pants dress skirt coat jacket hat scarf glove sock shoe boot sweater blouse vest tie belt uniform gown hoodie".split(),
    "weather": "rain snow wind storm fog hail sunshine thunder lightning drizzle blizzard hurricane tornado frost cloud breeze sleet mist gale heatwave".split(),
    "instrument": "piano guitar violin drum flute trumpet harp cello clarinet saxophone trombone banjo organ harmonica accordion ukulele tuba oboe bass bagpipes".split(),
    "furniture": "chair table sofa bed desk shelf cabinet couch stool dresser bench wardrobe bookcase cupboard armchair ottoman crib mattress drawer sideboard".split(),
    "sport": "football soccer tennis golf baseball basketball hockey rugby cricket boxing swimming skiing cycling volleyball wrestling fencing rowing archery surfing badminton".split(),
    "drink": "water milk coffee tea juice wine beer soda lemonade whiskey vodka cocoa rum gin cider brandy champagne smoothie espresso latte".split(),
    "metal": "iron gold silver copper tin lead zinc nickel aluminum steel bronze brass platinum titanium chromium mercury cobalt uranium tungsten magnesium".split(),
    "building": "house school church hospital castle palace tower barn cottage temple mosque museum library factory warehouse stadium hotel prison cabin mansion".split(),
    "number": "one two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty hundred thousand million billion".split(),
    "country": "France Japan Italy Germany Spain Russia Egypt Greece Kenya Peru Norway Sweden Poland Austria Ireland Portugal Cuba Thailand Canada Brazil".split(),
    "vegetable": "carrot potato onion cabbage lettuce spinach broccoli celery pea bean corn cucumber pumpkin garlic radish turnip beet leek kale squash".split(),
    "bird": "eagle hawk owl sparrow robin crow pigeon parrot duck goose swan penguin ostrich falcon vulture peacock turkey chicken seagull pelican".split(),
}


def antonyms():
    out = {}
    sec = None
    for line in open(os.path.join(DATA, "relations_penlogic.txt")):
        p = line.split()
        if not p:
            continue
        if p[0].startswith("="):
            sec = p[0]
            continue
        if sec == "=ant" and len(p) >= 2 and p[0] not in out:
            out[p[0]] = p[1:]
    for a, b in [("hot", "cold"), ("big", "small"), ("fast", "slow"), ("happy", "sad"), ("good", "bad"), ("up", "down"),
                 ("light", "dark"), ("rich", "poor"), ("strong", "weak"), ("early", "late"), ("hard", "soft"), ("high", "low"),
                 ("full", "empty"), ("wet", "dry"), ("long", "short"), ("loud", "quiet"), ("young", "old"), ("true", "false"),
                 ("inside", "outside"), ("win", "lose"), ("buy", "sell"), ("love", "hate"), ("day", "night"), ("black", "white")]:
        out.setdefault(a, [b])
    return out
