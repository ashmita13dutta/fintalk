"""Rule-based baseline for transaction-creation extraction (research/nlu_baseline).

    extract(utterance) -> {"is_transaction": False}
                       or {"is_transaction": True, "type", "amount", "category", "date", "merchant"}

Design principle: when the text is unclear, return None instead of guessing. A missing field only
triggers a clarification question; a wrong one silently corrupts the record.

Rules follow the annotation guide in research/README.md. They were written from the guide and the dev
set only. `description` is not produced (the evaluator does not score it).

Pipeline
  1. Reject utterances that are not one completed event by the speaker: queries, edit/delete
     requests, habits, plans, hypotheticals, negations, someone else's payment.
  2. Find the amount (digits, Rs/rupee markers, k/lakh suffixes, spelled numbers). Numbers that are
     dates, quantities ("3 shirts") or vague ("a few hundred") are not amounts. Self-correction: the
     last-stated value wins. Split bills: "my share/part/half" wins. Never compute amounts.
  3. Require an event cue (spent, paid, bought, ...) or an amount plus a category/merchant.
  4. Fill type, category, date and merchant with keyword rules.

Known blind spots (by design of a rule-based baseline): unseen vocabulary gives category None, unseen
phrasing can miss the event entirely, and only the amount rules understand corrections.
"""
import re
import sys

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTH_RE = "|".join(MONTHS)
WEEKDAY_RE = "|".join(WEEKDAYS)

# ------------------------------------------------------------------ 1. reject non-events

QUERY_START = re.compile(r"^\s*(?:how|what|when|where|which|why|who|should|do i|did i|have i|am i|"
                         r"is my|show|tell|list|give me|check)\b")
QUERY_ANYWHERE = re.compile(r"\b(?:how much|how many|what did|what was|when did)\b")
EDIT_DELETE = re.compile(r"\b(?:change|delete|remove|update|edit|cancel|undo)\b")
HABITUAL = re.compile(r"\b(?:usually|often|generally|typically|always|every (?:day|week|month|time|"
                      r"morning|evening))\b")
PLAN = re.compile(r"\b(?:will|won't|going to|gonna|planning to|plan to|want to|wanna|need to|have to|"
                  r"has to|got to|should|shall|would|might|if i|remind me|tomorrow|"
                  r"next (?:week|month|year)|thought about|thinking (?:about|of)|considering|"
                  r"wondering|maybe|perhaps)\b")
NEGATION = re.compile(r"\b(?:didn't|didnt|did not|never|haven't|have not|hasn't|has not|not)\b")
OTHERS_PAID = re.compile(r"\b(?:friend|he|she|they|someone|dad|mom|boss)\s+(?:paid|bought|treated)\b")
# "no wait, 350" / "make that 100" / "it was 250": the value after the last marker is the real one
CORRECTION = re.compile(r"\b(?:no,?\s+wait|wait,?\s+no|no,?\s+actually|oh,?\s+actually|"
                        r"actually,?\s+make (?:that|it)|make (?:that|it)|sorry,?\s+i mean|i mean|"
                        r"no,?\s+no|it was)\b")
SHARE = re.compile(r"\bmy (?:share|part|half|portion)\b")


def _is_rejected(low):
    has_correction = CORRECTION.search(low) is not None
    if QUERY_START.search(low) or QUERY_ANYWHERE.search(low):
        return True
    if EDIT_DELETE.search(low) or HABITUAL.search(low) or PLAN.search(low) or OTHERS_PAID.search(low):
        return True
    if NEGATION.search(low) and not has_correction:
        return True
    return False


# ------------------------------------------------------------------ 2. amount

ONES = {w: i for i, w in enumerate(
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
     "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"])}
TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
        "eighty": 80, "ninety": 90}
SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "lac": 100000,
          "lacs": 100000}
VAGUE_BEFORE = {"few", "couple", "several", "some", "many"}

# A number followed by a word outside this set is treated as a quantity ("3 shirts", "5000 steps",
# "5 pm"), not money. Deliberately strict: a missed amount is safe, a wrong one is not.
ALLOWED_NEXT = {
    "rupees", "rupee", "rs", "inr", "bucks", "buck",
    "on", "for", "at", "to", "from", "in", "as", "by", "with", "via", "per", "each",
    "today", "yesterday", "this", "last", "and", "but", "so", "or", "then", "when", "after", "before",
    "because", "which", "that", "the", "a", "an", "i", "my", "it", "there", "total", "altogether",
    "just", "only", "was", "is", "were", "came", "comes", "credited", "arrived", "got", "went", "hit",
    "cost", "costs", "has", "had",
}

NUM_RE = re.compile(
    r"(?<![\w.,])((?:₹|rs\.?|inr)\s*)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?"
    r"(?:\s?(k|lakhs?|lacs?|thousand)(?![a-z])|(?!\w))")
CUE_BEFORE = re.compile(r"\b(?:for|on|of|paid|spent|cost|costs|was|is|to|around|about|at|that|it)\s*$")
MONEY_WORD_AFTER = re.compile(r"^\s*(?:rupees?|rs|inr|bucks?)\b")


def _next_word_ok(after):
    m = re.match(r"\s*([a-z']+)", after)
    return m is None or m.group(1) in ALLOWED_NEXT


def _digits_value(int_part, frac, suffix):
    value = float(f"{int(int_part.replace(',', ''))}.{frac}") if frac else float(int(int_part.replace(",", "")))
    if suffix in ("k", "thousand"):
        value *= 1000
    elif suffix and suffix.startswith(("lakh", "lac")):
        value *= 100000
    return int(value) if value.is_integer() else value


def _spelled_value(words):
    total = current = 0
    for w in words:
        if w in ONES:
            current += ONES[w]
        elif w in TENS:
            current += TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        elif w in SCALES:
            total += (current or 1) * SCALES[w]
            current = 0
    return total + current


def _digit_candidates(low):
    out = []
    for m in NUM_RE.finditer(low):
        start, end = m.start(), m.end()
        before, after = low[:start], low[end:]
        if re.search(rf"(?:{MONTH_RE})\s*$", before) or re.match(rf"\s*(?:of\s+)?(?:{MONTH_RE})\b", after):
            continue  # part of a date ("June 5", "5 June")
        if not _next_word_ok(after):
            continue  # a quantity or a time, not money
        score = 0
        if m.group(1) or MONEY_WORD_AFTER.match(after):
            score += 5
        if CUE_BEFORE.search(before[-12:]):
            score += 2
        out.append({"value": _digits_value(m.group(2), m.group(3), m.group(4)),
                    "start": start, "end": end, "score": score})
    return out


def _spelled_candidates(low, digit_spans):
    tokens = [(m.group(), m.start(), m.end()) for m in re.finditer(r"[a-z]+", low)]
    is_num = lambda w: w in ONES or w in TENS or w in SCALES
    out, i = [], 0
    while i < len(tokens):
        if not is_num(tokens[i][0]):
            i += 1
            continue
        j = i
        while j + 1 < len(tokens):
            gap = low[tokens[j][2]:tokens[j + 1][1]]
            nxt = tokens[j + 1][0]
            if re.fullmatch(r"[\s-]+", gap) and (is_num(nxt) or nxt == "and"):
                j += 1
            else:
                break
        run = tokens[i:j + 1]
        while run and run[-1][0] == "and":
            run = run[:-1]
        i = j + 1
        if not run:
            continue
        prev = tokens[tokens.index(run[0]) - 1][0] if tokens.index(run[0]) > 0 else ""
        start, end = run[0][1], run[-1][2]
        if any(ds <= start < de for ds, de in digit_spans):
            continue  # the suffix of a digit amount ("1.5 lakh")
        if prev in VAGUE_BEFORE:
            continue  # "a few hundred", "a couple hundred"
        if run[0][0] in SCALES and prev != "a":
            continue  # bare "hundred" without a multiplier
        value = _spelled_value([w for w, _, _ in run])
        if value < 10 or not _next_word_ok(low[end:]):
            continue
        score = 5 if MONEY_WORD_AFTER.match(low[end:]) else 0
        if CUE_BEFORE.search(low[max(0, start - 12):start]):
            score += 2
        out.append({"value": value, "start": start, "end": end, "score": score})
    return out


def _find_amount(low):
    digits = _digit_candidates(low)
    cands = digits + _spelled_candidates(low, [(c["start"], c["end"]) for c in digits])
    if not cands:
        return None
    markers = list(CORRECTION.finditer(low))
    if markers:
        later = [c for c in cands if c["start"] >= markers[-1].end()]
        cands = later or cands
    share = SHARE.search(low)
    if share:
        after_share = sorted((c for c in cands if c["start"] >= share.end()), key=lambda c: c["start"])
        if after_share:
            return after_share[0]["value"]
    return max(cands, key=lambda c: (c["score"], -c["start"]))["value"]


# ------------------------------------------------------------------ 3. event cue

STRONG_CUE = re.compile(r"\b(?:spent|spend|paid|bought|purchased|ordered|grabbed|picked up|gave|earned|"
                        r"received|got paid|recharged|log|note down|put down)\b")
WEAK_CUE = re.compile(r"\b(?:cost|costs|came to|comes to|expense|income|salary|credited|refund|cashback|"
                      r"bonus|sent me|add|record|buy)\b")  # only count when an amount is present


# ------------------------------------------------------------------ 4. other fields

INCOME_CUE = re.compile(r"\b(?:got paid|earned|received|salary|credited|cashback|income|bonus|refund|"
                        r"sent me)\b")
PAY_WORDS = re.compile(r"\b(?:salary|freelance|wages|paycheck)\b")

CATEGORIES = [
    ("groceries", ["groceries", "grocery", "vegetables", "vegetable", "veggies", "fruits", "fruit",
                   "milk", "supermarket", "provisions"]),
    ("transport", ["transport", "transportation", "auto", "cab", "taxi", "metro", "bus", "train",
                   "petrol", "diesel", "fuel", "fare"]),
    ("food", ["food", "lunch", "dinner", "breakfast", "tea", "coffee", "snack", "snacks", "meal",
              "meals", "restaurant", "chai", "takeaway"]),
    ("shopping", ["clothes", "clothing", "shirt", "shirts", "tshirt", "tshirts", "t-shirt", "t-shirts",
                  "jeans", "shoes", "dress"]),
    ("utilities", ["electricity", "electric bill", "broadband", "wifi", "internet", "recharge",
                   "water bill", "gas bill", "phone bill", "mobile bill"]),
    ("entertainment", ["movie", "movies", "cinema", "film", "concert"]),
    ("other", ["medicine", "medicines", "medical", "doctor", "hospital", "haircut", "salon", "rent",
               "gift", "gifts", "donation", "repair", "laundry", "tuition", "fees", "insurance"]),
]
CATEGORY_RES = [(label, re.compile(r"\b(?:" + "|".join(re.escape(k) for k in words) + r")\b"))
                for label, words in CATEGORIES]

GAZETTEER = re.compile(r"\b(?:swiggy|zomato|uber|ola|amazon|flipkart|reliance|big bazaar|d-?mart|jio|"
                       r"airtel|paytm|google pay|phonepe|myntra|bigbasket|starbucks)\b")
CAPITALIZED_MERCHANT = re.compile(r"\b(?:at|from)\s+((?:[A-Z][\w'&.-]*)(?:\s+[A-Z][\w'&.-]*)*)")

# time expressions the guide's date set does not cover: return None rather than defaulting to "today"
UNPARSED_TIME = re.compile(
    rf"\bon (?:{WEEKDAY_RE})\b|\bdays? (?:ago|back)\b|\b(?:this|last) (?:year|weekend)\b|"
    r"\bthis (?:week|month)\b|\bthe (?:\d{1,2}(?:st|nd|rd|th)|first|second|third|last) of\b")


def _find_type(low):
    return "income" if INCOME_CUE.search(low) else "expense"


def _find_category(low, txn_type):
    if txn_type == "income":
        return "salary" if PAY_WORDS.search(low) else None
    best = None
    for label, rx in CATEGORY_RES:
        m = rx.search(low)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), label)
    return best[1] if best else None


def _find_date(low):
    if re.search(r"\bday before yesterday\b", low):
        return "day before yesterday"
    if re.search(r"\byesterday\b|\blast night\b", low):
        return "yesterday"
    m = re.search(rf"\blast ({WEEKDAY_RE})\b", low)
    if m:
        return "last " + m.group(1).capitalize()
    if re.search(r"\blast week\b", low):
        return "last week"
    if re.search(r"\blast month\b", low):
        return "last month"
    m = re.search(rf"\b({MONTH_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", low) or None
    if m:
        return f"{m.group(1).capitalize()} {int(m.group(2))}"
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({MONTH_RE})\b", low)
    if m:
        return f"{m.group(2).capitalize()} {int(m.group(1))}"
    m = re.search(rf"\b(?:in|during|of|for)\s+({MONTH_RE})\b", low)
    if m:
        return m.group(1).capitalize()
    if re.search(r"\btoday\b|\bthis (?:morning|afternoon|evening)\b|\btonight\b|\bjust now\b", low):
        return "today"
    if UNPARSED_TIME.search(low):
        return None
    return "today"


def _find_merchant(text, low):
    m = CAPITALIZED_MERCHANT.search(text)
    if m:
        name = m.group(1).strip().rstrip(".,")
        if name.lower() not in MONTHS + WEEKDAYS and name.lower() not in ("i", "rs", "inr"):
            return name
    g = GAZETTEER.search(low)
    return g.group().title() if g else None


# ------------------------------------------------------------------ entry point

def extract(utterance):
    text = utterance.strip()
    low = text.lower()
    if _is_rejected(low):
        return {"is_transaction": False}

    amount = _find_amount(low)
    txn_type = _find_type(low)
    category = _find_category(low, txn_type)
    merchant = _find_merchant(text, low)

    has_cue = STRONG_CUE.search(low) is not None or (amount is not None and WEAK_CUE.search(low) is not None)
    # no verb at all: accept only a past-tense statement of a cost ("... was 200"), never a present-tense
    # fact ("rent is 12000 a month")
    past_statement = (amount is not None and (category or merchant) is not None
                      and re.search(r"\b(?:was|were)\b", low) is not None
                      and re.search(r"\b(?:is|are|am)\b", low) is None)
    if not (has_cue or past_statement):
        return {"is_transaction": False}

    return {"is_transaction": True, "type": txn_type, "amount": amount, "category": category,
            "date": _find_date(low), "merchant": merchant}


if __name__ == "__main__":
    import json
    for line in sys.argv[1:]:
        print(line, "->", json.dumps(extract(line), ensure_ascii=False))
