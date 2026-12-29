"""Rules v1.2: v1.1 plus repairs for the failures found on the development sets and on the retired blind set.

    extract(utterance) -> {"is_transaction": False}
                       or {"is_transaction": True, "type", "amount", "category", "date", "merchant"}
    analyze(utterance) -> the intermediate decisions

v1 and v1.1 stay frozen (rule_based_extractor.py, rules_v11.py). v1.2 was written on 2026-10-14 from dataset_dev.json,
dataset_dev2.json and dataset_test2.json, which was the blind set until 2026-10-13 and was retired after its failures
were read (it is development data now). It was NOT written from dataset_test.json or from the new blind set
dataset_test3.json, and no vocabulary was added that appears only in the test3 scenario cards.

Repairs relative to v1.1 (each follows a failure seen on the development data):
  * polite-request queries ("Can you tell me ... on what?", "Please tell me", "show me") are queries, but "how much" is only a
    question when the speaker is not saying they forgot or will not give that number ("I forgot how much it cost, just note it")
  * somebody else's income ("my friend got a bonus of 20000") is vetoed like somebody else's spending
  * a money noun may follow an amount ("25000 salary", "3000 rent")
  * statements of no spending ("no spending today", "nothing bought", "kuch bhi nahi", "no kharcha") are not events
  * a number with a non-money unit ("log that I walked eight thousand steps") is not an amount
  * "I will tell you the amount later" and "I don't wanna tell you" are not plans to spend
  * a trailing apology no longer hides a self-correction ("80 ... no no, 100 rupees. Sorry." is 100)
  * price-talk and offer vetoes no longer reject an utterance that also contains an event cue or a log request
  * "Add." and "Add five hundred rupees for petrol" are log requests; more words may follow an amount ("500. Note down.")
  * "sell" (as well as "sold") is income, "shoe", onion, potato, samosa, "current bill" and some merchants are known,
    a share of a bill is accepted as a statement of the speaker's own payment
  * dates: month abbreviations ("Feb"), ordinal words ("fourteenth"), and "pichle Saturday" meaning last Saturday

What v1.1 changed relative to v1 (each item follows a failure group seen on the development sets):
  * spoken amounts: a real parser for colloquial Indian forms ("five fifty" 550, "twenty five hundred" 2500,
    "eleven hundred thirty" 1130, "one thousand three fifty" 1350, "two and a half thousand" 2500)
  * amount choice: the amount actually paid wins over a bill total when a discount is mentioned
  * type: income cues cover payers who pay the speaker (tenant, client, company, friend returning money),
    sales and interest; a domestic helper's salary paid BY the speaker is an expense
  * vetoes: other people's spending, standing facts and unit prices, negations without an apostrophe,
    requests to correct an entry, "just so you know" style statements
  * event cues: more verbs (took, got, had, gave, put ...) but only when an amount is present, plus telegraphic
    statements ("chai and a bun today, 25") and log requests ("note it down")
  * category vocabulary: the extended category guide (README, 2026-10-13)
"""
import re
import sys

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTH_ABBR = {"jan": "January", "feb": "February", "mar": "March", "apr": "April", "jun": "June", "jul": "July",
              "aug": "August", "sep": "September", "sept": "September", "oct": "October", "nov": "November", "dec": "December"}
MONTH_RE = "|".join(MONTHS + sorted(MONTH_ABBR, key=len, reverse=True))      # full names and abbreviations
WEEKDAY_RE = "|".join(WEEKDAYS)
WEEKDAY_ABBR = ["mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun"]     # never a merchant ("on Sat")
_ORD_UNITS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
              "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth"]
ORDINAL_WORDS = {w: i + 1 for i, w in enumerate(_ORD_UNITS)}
ORDINAL_WORDS.update({f"twenty-{w}": 20 + i + 1 for i, w in enumerate(_ORD_UNITS[:9])})
ORDINAL_WORDS.update({"thirtieth": 30, "thirty-first": 31})
ORDINAL_RE = "|".join(re.escape(w).replace(r"\-", "[- ]") for w in sorted(ORDINAL_WORDS, key=len, reverse=True))
DAY_RE = r"(?:\d{1,2}|" + ORDINAL_RE + r")"


def _full_month(token):
    token = token.lower()
    return token.capitalize() if token in MONTHS else MONTH_ABBR[token]


def _day_number(token):
    token = re.sub(r"(?:st|nd|rd|th)$", "", token.lower()) if token[:1].isdigit() else token.lower().replace(" ", "-")
    return int(token) if token.isdigit() else ORDINAL_WORDS[token]

# ------------------------------------------------------------------ vetoes: the utterance is not one completed event by the speaker

QUERY_START = re.compile(r"^\s*(?:how|what|when|where|which|why|who|should|do i|did i|have i|am i|"
                         r"is my|show|tell|list|give me|check)\b")
QUERY_ANYWHERE = re.compile(r"\b(?:what did|what was|when did|tell me|show me|let me know|"
                            r"(?:can|could|would|will) you (?:please )?(?:tell|show|check|find|list)|on what|on which|"
                            r"which thing|what thing)\b|\b(?:what|which)\b[^.?!]{0,40}\b(?:spent|spend|earned|paid)\b")
# "how much" asks a question, except when the speaker says they cannot or will not give that number
# ("I forgot how much it cost", "how much I paid I don't remember", "don't ask how much")
HOW_MUCH = re.compile(r"\bhow (?:much|many)\b")
_CANNOT = (r"(?:forg[eo]t(?:ten)?|(?:do not|don'?t|did not|didn'?t|can'?t|cannot|won'?t|will not|not|never)\s+"
           r"(?:want to |wanna |going to )?(?:remember\w*|recall\w*|sure|know\w*|tell\w*|say\w*|ask\w*|mention\w*|share))")
AMOUNT_WITHHELD = re.compile(r"\b" + _CANNOT + r"\b[^.?!]{0,40}\bhow (?:much|many)\b|\bhow (?:much|many)\b[^.?!]{0,40}\b" + _CANNOT + r"\b")
EDIT_DELETE = re.compile(r"\b(?:chang\w*|delet\w*|remov\w*|updat\w*|edit\w*|cancel\w*|undo|correction|"
                         r"(?:please\s+)?correct\s+(?:it|this|that|the|my)|fix\s+(?:it|this|that|the|my)|"
                         r"modify|replac\w*)\b|"
                         r"\b(?:the|my|that|this|yesterday's|today's|last)\s+(?:\w+\s+)?entr(?:y|ies)\b")
HABITUAL = re.compile(r"\b(?:usually|often|generally|typically|always|every (?:day|week|month|morning|evening)|every time i)\b")
# first-person modals only ("I thought he will forget" is not a plan), hypotheticals only with an action verb,
# and "I don't want to tell you the amount" is about disclosure, not an intention to spend
_NOT_A_PLAN = r"(?!\s+(?:tell|say|let|inform|share|give|send|call|confirm|update|check|add|note|mention|reveal|disclose)\b)"
PLAN = re.compile(r"\b(?:i|we)\s*(?:'ll|will|shall|would|should|might|may|could)\b" + _NOT_A_PLAN + r"|\bgoing to\b|\bgonna\b|\bplanning to\b|"
                  r"\bplan to\b|\bwant to\b" + _NOT_A_PLAN + r"|\bwanna\b" + _NOT_A_PLAN + r"|\bneed to\b|"
                  r"\bhave to\b|\bhas to\b|\bgot to\b|\bif i\s+(?:buy|spend|pay|get|take|go|order|purchase)\b|\bremind me\b|"
                  r"\btomorrow\b|\bnext (?:week|month|year)\b|\bthought about\b|\bthinking (?:about|of|to)\b|\bconsidering\b|"
                  r"\bwondering\b|\bmaybe\b|\bperhaps\b|\bnot decided\b|\bstill thinking\b|\bhaven'?t decided\b|\byet to decide\b")
NEG_VERB = (r"(?:spend|spent|pay|paid|buy|bought|purchase|purchased|order|ordered|get|got|take|took|give|gave|"
            r"receive|received|earn|earned)")
NEGATION = re.compile(r"\b(?:didn'?t|did not|haven'?t|havent|have not|hasn'?t|hasnt|has not|hadn'?t|had not|dint|"
                      r"never|not yet|yet to|wasn'?t|wasnt|won'?t|wont)\s+(?:\w+\s+){0,2}" + NEG_VERB + r"\b"
                      r"|\b(?:not|no)\s+(?:yet\s+)?(?:paid|bought|received|got|spent)\b")
# "no wait, 350" / "make that 100" / "it was 250": the value after the last marker is the real one
CORRECTION = re.compile(r"\b(?:no,?\s+wait|wait,?\s+no|no,?\s+actually|oh,?\s+actually|actually,?\s+make (?:that|it)|"
                        r"make (?:that|it)|sorry,?\s+i mean|i mean|no,?\s+no|illa,?\s+illa|sorry|mhanje|matlab|it was)\b")
SHARE = re.compile(r"\bmy (?:share|part|half|portion)\b")

THIRD = (r"(?:my\s+)?(?:brother|sister|bhai|bhaiya|didi|wife|husband|son|daughter|father|mother|dad|mom|papa|mummy|uncle|"
         r"aunt|cousin|friends?|colleagues?|neighbou?rs?|boss|he|she|they|someone)")
OTHERS_SPEND = re.compile(r"\b" + THIRD + r"\s+(?:\w+\s+){0,2}(?:spent|paid|bought|purchased|ordered|treated)\b"
                          r"|\b" + THIRD + r"\s+(?:\w+\s+){0,2}gave\b(?!\s+(?:me|back|my))")
# somebody else's income ("my friend got a bonus of 20000") is not the speaker's, whatever income word it contains
OTHERS_RECEIVE = re.compile(r"\b" + THIRD + r"\s+(?:\w+\s+){0,2}(?:got|received|earned|won)\b(?!\s+(?:me|back|my)\b)")
PRESENT_FACT = re.compile(r"\bper\s+(?:month|year|week|day|litre|liter|kg|kilo|unit|piece|dozen)\b"
                          r"|\b(?:a|every)\s+(?:month|year|week|day|litre|liter|kg|kilo)\b"
                          r"|\b(?:costs|priced at|price is|is the price|charges)\b")
INFORMATIONAL = re.compile(r"\b(?:just (?:informing|so you know)|so you know|keep (?:that|this) in mind|for your information|fyi)\b")
# a hedged claim ("I think I spent too much") is an opinion, not a record
OPINION = re.compile(r"\bi\s+(?:think|feel|guess|believe|suppose)\b")
# price or offer talk is not a payment unless the speaker also says they paid or spent
PRICE_TALK = re.compile(r"\b(?:prices?|rates?|inflation|hike|gone up|went up|goes up|increased?|decreased?)\b")
OFFER = re.compile(r"\b(?:off|discount|rebate|sale|offer|deal)\b")
SPEND_VERBS = re.compile(r"\b(?:spent|paid|bought|purchased|ordered|booked|recharged|donated|subscribed)\b")
# statements that nothing was spent ("no spending today, nothing bought", "kuch bhi nahi", "no kharcha")
NO_SPEND = re.compile(r"\b(?:no|nothing|nil|zero)\s+(?:\w+\s+){0,2}?(?:spending|spent|expenses?|purchase[sd]?|bought|kharcha|payments?)\b"
                      r"|\bnothing\s+(?:i\s+)?(?:bought|purchase[sd]?|spent|paid|buy)\b|\bkuch bhi nahi\b|\bkharcha nahi\b")
# a number with a non-money unit ("eight thousand steps") is a quantity, not an amount, unless the text also talks about paying
_NUMW = (r"(?:\d[\d,\.]*|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
         r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|lakh)")
NON_MONEY = re.compile(r"\b" + _NUMW + r"(?:\s+(?:" + _NUMW + r"|and))*\s+(?:steps?|kilomet\w+|kms?|miles?|minutes?|hours?|"
                       r"calories|laps|reps|pages|floors|degrees|percent|people|persons|likes|followers|runs|goals|wickets|points)\b")
MONEY_MARKER = re.compile(r"₹|\brs\b|\brupees?\b|\bbucks?\b|\binr\b|\b(?:paid|spent|bought|cost|costs|earned|received|credited)\b")


def veto_reason(low):
    has_correction = CORRECTION.search(low) is not None
    if QUERY_START.search(low) or QUERY_ANYWHERE.search(low) or (HOW_MUCH.search(low) and not AMOUNT_WITHHELD.search(low)):
        return "query"
    if EDIT_DELETE.search(low):
        return "edit_delete"
    if HABITUAL.search(low):
        return "habitual"
    if PLAN.search(low):
        return "plan"
    if NEGATION.search(low) and not has_correction:
        return "negation"
    if NO_SPEND.search(low):
        return "no_spend"
    if NON_MONEY.search(low) and not MONEY_MARKER.search(low):
        return "non_money_quantity"
    if PRESENT_FACT.search(low) and not re.search(r"\b(?:paid|spent|bought|took|gave|got)\b", low):
        return "present_fact"
    if PRESENT_FACT.search(low) and re.search(r"\b(?:costs|price is|is the price|priced at)\b", low):
        return "present_fact"
    if INFORMATIONAL.search(low):
        return "informational"
    if OPINION.search(low):
        return "opinion"
    if ((PRICE_TALK.search(low) or OFFER.search(low)) and not STRONG_CUE.search(low) and not MEDIUM_CUE.search(low)
            and not LOG_REQUEST.search(low) and not INCOME_CUES.search(low)):
        return "price_or_offer_talk"
    if OTHERS_SPEND.search(low) and not _income_from_other(low):
        return "others_spend"
    if OTHERS_RECEIVE.search(low):
        return "others_receive"
    return None


# ------------------------------------------------------------------ amount

ONES = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
     "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "lac": 100000, "lacs": 100000}
VAGUE_BEFORE = {"few", "couple", "several", "some", "many", "hundreds", "thousands"}
NUMBER_WORDS = set(ONES) | set(TENS) | set(SCALES)

# a number followed by a word outside this set is a quantity ("3 shirts", "5000 steps"), not money
ALLOWED_NEXT = {
    "rupees", "rupee", "rs", "inr", "bucks", "buck",
    "on", "for", "at", "to", "from", "in", "as", "by", "with", "via", "per", "each", "of",
    "today", "yesterday", "tonight", "this", "last", "and", "but", "so", "or", "then", "when", "after", "before",
    "because", "which", "that", "the", "a", "an", "i", "my", "it", "there", "here", "total", "altogether",
    "just", "only", "was", "is", "were", "came", "comes", "credited", "arrived", "got", "went", "hit",
    "cost", "costs", "has", "had", "online", "also", "both", "together", "worth", "please", "pls", "kindly",
    "ya", "na", "yaar", "ok", "okay", "now", "again", "too", "all", "cash", "upi", "gpay", "card", "he", "she",
    "they", "we", "you", "thank", "thanks", "bhai", "sir", "madam", "like", "around", "about", "ago", "back",
    "wala", "only.", "no", "yes", "um", "uh", "hmm", "ah", "ayyo", "arre", "basically",
    "note", "add", "write", "put", "ji", "aji", "ka", "ki", "ke", "ko", "se", "mein", "hai", "tha", "thi", "bas", "sirf",
    "wait", "sorry", "down",
    # money nouns that follow an amount ("25000 salary", "1150 refund", "3000 rent")
    "salary", "wages", "stipend", "pension", "bonus", "cashback", "refund", "interest", "rent", "bill", "fees", "fee", "emi",
    "tip", "deposit", "advance", "payment", "premium", "tax",
}

NUM_RE = re.compile(
    r"(?<![\w.,])((?:₹|rs\.?|inr)\s*)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"(?:\s?(k|lakhs?|lacs?|thousand)(?![a-z])|(?!\w))")
MONEY_WORD_AFTER = re.compile(r"^\s*(?:rupees?|rs|inr|bucks?)\b")
PAID_BEFORE = re.compile(r"\b(?:paid|pay|paying|spent|spend|gave|give|given|took|take)\s*$")
CUE_BEFORE = re.compile(r"\b(?:for|on|of|paid|spent|cost|costs|was|is|to|around|about|at|that|it|total|came to)\s*$")
DISCOUNT = re.compile(r"\b(?:off|discount|rebate|cashback)\b")


def _next_word_ok(after):
    m = re.match(r"[\s,.-]*([a-z']+)", after)
    return m is None or m.group(1) in ALLOWED_NEXT


def _digits_value(int_part, frac, suffix):
    base = int(int_part.replace(",", ""))
    value = float(f"{base}.{frac}") if frac else float(base)
    if suffix in ("k", "thousand"):
        value *= 1000
    elif suffix and suffix.startswith(("lakh", "lac")):
        value *= 100000
    return int(value) if value.is_integer() else value


def _small(vals):
    """Value of number words below one hundred, or the colloquial 'digit + tens' hundreds ("five fifty" is 550)."""
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    if len(vals) == 2 and vals[0] in TENS.values() and 1 <= vals[1] <= 9:
        return vals[0] + vals[1]
    if 1 <= vals[0] <= 9:
        rest = _small(vals[1:])
        if rest is not None and rest >= 10:
            return vals[0] * 100 + rest
    return None


def parse_spoken(words):
    """Integer value of a run of number words (lowercase), or None when it is not unambiguous."""
    words = [w for w in words if w != "and"]
    if "half" in words:                                   # "two and a half thousand"
        i = words.index("half")
        left = [w for w in words[:i] if w != "a"]
        scale = SCALES.get(words[i + 1]) if i + 1 < len(words) else None
        base = parse_spoken(left) if left else 0
        return int((base + 0.5) * scale) if scale and base is not None else None
    for scale_word in ("lakh", "lakhs", "lac", "lacs", "thousand", "hundred"):
        if scale_word in words:
            i = words.index(scale_word)
            left, right = words[:i], words[i + 1:]
            left_val = 1 if (not left or left == ["a"]) else parse_spoken(left)
            right_val = parse_spoken(right) if right else 0
            if left_val is None or right_val is None:
                return None
            return left_val * SCALES[scale_word] + right_val
    vals = []
    for w in words:
        if w in ONES:
            vals.append(ONES[w])
        elif w in TENS:
            vals.append(TENS[w])
        else:
            return None
    return _small(vals)


def _spoken_candidates(low):
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r"[a-z]+", low)]
    out, i = [], 0
    while i < len(tokens):
        w = tokens[i][0]
        starts = w in NUMBER_WORDS or (w == "a" and i + 1 < len(tokens) and tokens[i + 1][0] in SCALES)
        if not starts:
            i += 1
            continue
        j = i
        while j + 1 < len(tokens):
            gap = low[tokens[j][2]:tokens[j + 1][1]]
            nxt = tokens[j + 1][0]
            joins = nxt in NUMBER_WORDS or nxt in ("and", "half") or (nxt == "a" and j + 2 < len(tokens) and tokens[j + 2][0] in ("half",) + tuple(SCALES))
            if re.fullmatch(r"[\s-]+", gap) and joins:
                j += 1
            else:
                break
        run = tokens[i:j + 1]
        i = j + 1
        while run and run[-1][0] in ("and", "a"):
            run = run[:-1]
        while run and run[0][0] == "and":
            run = run[1:]
        if not run:
            continue
        prev = tokens[tokens.index(run[0]) - 1][0] if tokens.index(run[0]) > 0 else ""
        if prev in VAGUE_BEFORE:
            continue
        value = parse_spoken([t[0] for t in run])
        start, end = run[0][1], run[-1][2]
        if value is None or value < 10 or not _next_word_ok(low[end:]):
            continue
        out.append({"value": value, "start": start, "end": end, "spoken": True})
    return out


def _digit_candidates(low):
    out = []
    ordinal_starts = {m.start() for m in re.finditer(r"\d+(?:st|nd|rd|th)\b", low)}
    for m in NUM_RE.finditer(low):
        start, end = m.start(), m.end()
        if start in ordinal_starts:
            continue
        before, after = low[:start], low[end:]
        if re.search(rf"\b(?:{MONTH_RE})\.?\s*$", before) or re.match(rf"\s*(?:of\s+)?(?:{MONTH_RE})\b", after):
            continue                                       # part of a date ("June 5", "5 June")
        if not (m.group(1) or MONEY_WORD_AFTER.match(after)) and not _next_word_ok(after):
            continue                                       # a quantity or a time, not money
        out.append({"value": _digits_value(m.group(2), m.group(3), m.group(4)), "start": start, "end": end, "spoken": False})
    return out


def find_amount(low):
    cands = _digit_candidates(low)
    spans = [(c["start"], c["end"]) for c in cands]
    cands += [c for c in _spoken_candidates(low) if not any(a <= c["start"] < b for a, b in spans)]
    if not cands:
        return None
    for c in cands:
        before, after = low[:c["start"]], low[c["end"]:]
        score = 0
        if MONEY_WORD_AFTER.match(after) or re.search(r"(?:₹|rs\.?|inr)\s*$", before):
            score += 5
        if PAID_BEFORE.search(before[-14:]):
            score += 3
        elif CUE_BEFORE.search(before[-14:]):
            score += 2
        c["score"] = score
    cands.sort(key=lambda c: c["start"])
    for marker in reversed(list(CORRECTION.finditer(low))):     # the last correction marker that has an amount after it
        later = [c for c in cands if c["start"] >= marker.end()]
        if later:
            cands = later
            break
    share = SHARE.search(low)
    if share:
        after_share = [c for c in cands if c["start"] >= share.end()]
        if after_share:
            return after_share[0]["value"]
    if DISCOUNT.search(low) and len(cands) > 1:
        # "bill 1130, 130 off, so I paid 1000": the amount that follows "paid" is the amount paid, the discount is not
        for c in cands:
            if re.search(r"\b(?:off|discount|rebate)\b", low[c["end"]:c["end"] + 14]):
                c["score"] -= 10
        paid = [c for c in cands if PAID_BEFORE.search(low[:c["start"]][-14:]) or re.search(r"\b(?:so|finally)\s+(?:i\s+)?(?:paid|pay)\s*$", low[:c["start"]][-20:])]
        if paid:
            return paid[-1]["value"]
    best = max(c["score"] for c in cands)
    return next(c["value"] for c in cands if c["score"] == best)


# ------------------------------------------------------------------ type: income or expense

INCOME_CUES = re.compile(
    r"\b(?:got paid|earned|received|credited|cashback|refund(?:ed)?|bonus|interest|pocket money|reimburs\w+|sent me|gave me|paid me|"
    r"gave back|paid back|returned me|returned my|return my|cleared my|came in|"
    r"(?:friend|brother|sister|cousin|colleague|neighbou?r|bhai|didi|dad|mom)\s+(?:\w+\s+){0,2}(?:returned|repaid)|"
    r"(?:returned|repaid)\b[^.]{0,40}\b(?:borrowed|lent|owed)|(?:borrowed|lent|owed)\b[^.]{0,40}\b(?:returned|repaid)|"
    r"salary (?:of|got|was|has|came|is)?\s*(?:credited|received|came|in|of)|my (?:monthly )?salary)\b|"
    r"\b(?:sold|sell|selling)\b|\btenant\b|"
    r"\b(?:client|company|college|employer|office|bank|customer|buyer)\b[^.]{0,40}\b(?:paid|transferred|sent|gave|return\w*|reimburs\w+|cleared|put|credited)\b|"
    r"\btransferred\b[^.]{0,30}\b(?:my account|to me|in my account)\b")
EXPENSE_OVERRIDE = re.compile(
    r"\b(?:gave|paid|give|pay|given)\s+(?:my|the|our)\s+\w+\s+(?:her|his|their|the)?\s*(?:monthly\s+)?(?:salary|pay)\b"
    r"|\b(?:maid|helper|cook|kaamwali|servant)\b[^.]{0,40}\b(?:salary|pay)\b")


def _income_from_other(low):
    """Money coming to the speaker from another party (tenant, client, friend giving back, interest)."""
    return INCOME_CUES.search(low) is not None and EXPENSE_OVERRIDE.search(low) is None


def income_signal(low):
    if EXPENSE_OVERRIDE.search(low):
        return "expense"
    if INCOME_CUES.search(low):
        return "income"
    return None


# ------------------------------------------------------------------ category (the extended guide's vocabulary)

# priority 0: an item noun; priority 1: a generic verb or noun that only decides when no item is named
CATEGORY_PATTERNS = [
    ("transport", 0, r"travel card|metro card|bus pass|travel pass|toll|e-?rickshaw|rickshaw|auto|cab|taxi|metro|bus|train|railway|flight|petrol|diesel|fuel|fare|transport(?:ation)?"),
    ("entertainment", 0, r"ott|streaming|netflix|hotstar|prime video|movies?|cinema|film|concert"),
    ("groceries", 0, r"groceries|grocery|vegetables?|veggies|fruits?|milk|rice|atta|dal|flour|eggs?|mutta|anda|bread|tomato(?:es)?|onions?|potato(?:es)?|coriander|dhonia|supermarket|provisions|sugar"),
    ("food", 0, r"food|lunch|dinner|breakfast|tea|chai|coffee|snacks?|meals?|biryani|pizza|burger|cake|bun|sandwich|samosas?|chips|cold drink|cool drink|juice|ice cream|thali|restaurant|cafe|takeaway"),
    ("shopping", 0, r"clothes|clothing|shirts?|t-?shirts?|jeans|kurta|saree|dress|jacket|shoes?|sandals|handbag|backpack|school bag|watch|phone cover|screen guard|accessories"),
    ("utilities", 0, r"electric(?:ity)?(?: bill)?|current bill|broadband|wifi|internet|water bill|gas (?:cylinder|bill)|phone bill|mobile bill|mobile plan|prepaid|postpaid|dth"),
    ("other", 0, r"medicines?|medical|doctor|dentist|hospital|haircut|salon|rent|gifts?|donat\w+|repair|laundry|tuition|school fees|fees|insurance|premium|gym|membership|plumber|electrician|tailor|stitch\w*|newspaper|stationery|maid|kaamwali|domestic"),
    ("utilities", 1, r"recharg\w*"),
    ("other", 1, r"subscri\w+"),
]
CATEGORY_RES = [(label, prio, re.compile(r"\b(?:" + pat + r")\b")) for label, prio, pat in CATEGORY_PATTERNS]
PAY_WORDS = re.compile(r"\b(?:salary|freelance|wages|paycheck|stipend|client)\b")


def find_category(low, txn_type="expense"):
    if txn_type == "income":
        return "salary" if PAY_WORDS.search(low) and not re.search(r"\b(?:rent|interest|refund|cashback)\b", low) else None
    best = None
    for label, prio, rx in CATEGORY_RES:
        m = rx.search(low)
        if m and (best is None or (prio, m.start()) < best[0]):
            best = ((prio, m.start()), label)
    return best[1] if best else None


# ------------------------------------------------------------------ date and merchant

UNPARSED_TIME = re.compile(
    rf"\bon (?:{WEEKDAY_RE})\b|\bdays? (?:ago|back)\b|\b(?:this|last) (?:year|weekend)\b|"
    r"\bthis (?:week|month)\b|\bthe (?:\d{1,2}(?:st|nd|rd|th)|first|second|third|last) of\b")


FOREIGN_TIME = re.compile(r"\b(?:kal|kaal|kali|parso|parson|raat|subah|shaam|pichle|pichhle)\b")


def find_date(low):
    if re.search(r"\bday before yesterday\b", low):
        return "day before yesterday"
    if re.search(r"\byesterday\b|\blast night\b", low):
        return "yesterday"
    m = re.search(rf"\b(?:last|pichle|pichhle) ({WEEKDAY_RE})\b", low)
    if m:
        return "last " + m.group(1).capitalize()
    if re.search(r"\blast week\b", low):
        return "last week"
    if re.search(r"\blast month\b", low):
        return "last month"
    m = re.search(rf"\b({MONTH_RE})\.?\s+({DAY_RE})(?:st|nd|rd|th)?\b", low)
    if m:
        return f"{_full_month(m.group(1))} {_day_number(m.group(2))}"
    m = re.search(rf"\b({DAY_RE})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_RE})\b", low)
    if m:
        return f"{_full_month(m.group(2))} {_day_number(m.group(1))}"
    m = re.search(rf"\b(?:in|during|of|for)\s+({MONTH_RE})\b", low)
    if m:
        return _full_month(m.group(1))
    if re.search(r"\btoday\b|\bthis (?:morning|afternoon|evening)\b|\btonight\b|\bjust now\b", low):
        return "today"
    if UNPARSED_TIME.search(low) or FOREIGN_TIME.search(low):
        return None            # a time the date set cannot express, or a word like "kal" (yesterday or tomorrow): abstain
    return "today"


GAZETTEER = re.compile(
    r"\b(?:swiggy|zomato|uber|ola|rapido|amazon|flipkart|reliance|big bazaar|d-?mart|jio|airtel|paytm|google pay|"
    r"phonepe|myntra|bigbasket|blinkit|zepto|starbucks|olx|zara|irctc|netflix|hotstar|bata|bookmyshow|lifestyle|star bazaar|"
    r"dominos|domino's|mcdonald'?s|kfc|subway|pizza hut)\b")
CAPITALIZED_MERCHANT = re.compile(r"\b(?:at|from|on)\s+((?:[A-Z][\w'&.-]*)(?:\s+[A-Z][\w'&.-]*)*)")
GAZETTEER_DISPLAY = {"phonepe": "PhonePe", "olx": "OLX", "irctc": "IRCTC", "kfc": "KFC", "bookmyshow": "BookMyShow",
                     "dmart": "D-Mart", "d-mart": "D-Mart", "bigbasket": "BigBasket"}


def find_merchant(text, low):
    m = CAPITALIZED_MERCHANT.search(text)
    if m:
        name = m.group(1).strip().rstrip(".,")
        if (name.lower() not in MONTHS + list(MONTH_ABBR) + WEEKDAYS + WEEKDAY_ABBR
                and name.lower() not in ("i", "rs", "inr", "ott")):
            return name
    g = GAZETTEER.search(low)
    if g:
        return GAZETTEER_DISPLAY.get(g.group(), g.group().title())
    return None


# ------------------------------------------------------------------ event cues

STRONG_CUE = re.compile(r"\b(?:spent|spend|paid|bought|buy|purchased|purchase|ordered|grabbed|picked up|earned|received|"
                        r"got paid|recharged|topped up|subscribed|donated|tipped|booked|credited|log|note down|put down)\b")
MEDIUM_CUE = re.compile(r"\b(?:took|take|taken|gave|give|given|got|get|had|put|charged|charge|cost|costs|came to|comes to|"
                        r"sold|returned|reimbursed|cleared|transferred|sent|filled|came)\b")
LOG_REQUEST = re.compile(r"\b(?:note (?:it|this|that)?\s*down|note this|note that|add(?!\s+(?:to|up|on)\b)|please add|"
                         r"write (?:it|this)|put (?:it|this) under|log (?:it|this)|just add)\b")
COPULA = re.compile(r"\b(?:is|are|am)\b")


def event_cue(low, amount, category, merchant, signal):
    if STRONG_CUE.search(low):
        return "strong"
    if amount is not None:
        if MEDIUM_CUE.search(low):
            return "medium"
        if LOG_REQUEST.search(low):
            return "log"
        if signal == "income" and not COPULA.search(low):      # "my salary is 30000" is a standing fact, not a receipt
            return "income_signal"
        if (category or merchant) and (not COPULA.search(low) or SHARE.search(low)):   # "my share is 400" is the speaker's own payment
            return "telegraphic"
    return None


# ------------------------------------------------------------------ entry points

def analyze(utterance):
    """Every intermediate decision, so a learned candidate can reuse the deterministic parts."""
    text = utterance.strip()
    low = text.lower()
    reason = veto_reason(low)
    amount = find_amount(low)
    signal = income_signal(low)
    txn_type = "income" if signal == "income" else "expense"
    category = find_category(low, txn_type)
    if category is None and signal == "expense":          # pay given to a domestic helper or driver
        category = "other"
    merchant = find_merchant(text, low)
    explicit = signal is not None or SPEND_VERBS.search(low) is not None
    return {"text": text, "low": low, "veto": reason, "amount": amount, "signal": signal, "type": txn_type,
            "type_explicit": explicit, "category": category, "date": find_date(low), "merchant": merchant,
            "cue": event_cue(low, amount, find_category(low, "expense"), merchant, signal)}


def extract(utterance):
    a = analyze(utterance)
    if a["veto"] or a["cue"] is None:
        return {"is_transaction": False}
    return {"is_transaction": True, "type": a["type"], "amount": a["amount"], "category": a["category"],
            "date": a["date"], "merchant": a["merchant"]}


if __name__ == "__main__":
    import json
    for line in sys.argv[1:]:
        print(line, "->", json.dumps(extract(line), ensure_ascii=False))
