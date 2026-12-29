"""Few-shot next-token scoring with a small local instruct model (research/nlu_baseline).

The model never writes an answer. It reads a fixed few-shot prompt plus one utterance and we read the probabilities it gives to the
first token of each allowed answer, so every output is a distribution over a closed set (no free text to parse, nothing invented).
Two questions:

    event_probs(text) -> {"expense", "income", "none"}                       what kind of statement is it
    cat_probs(text)   -> {"groceries", ..., "other", "none"}                 what was the money for

Three prompt formats were compared on development data (cv_c3.py --compare-formats): "letters" (answer A/B/C ...), "words" (answer
spent / received / neither ...) and "chat" (the same words, the model answering as the assistant of its chat template).

The shared prompt prefix is run once and its attention cache is reused for every utterance. Results are cached on disk
(llm_cache/, keyed by a hash of the model, the format and the text; the cache holds probabilities only, never text).

The few-shot examples are either taken from dataset_dev.json (development data; recorded in DEV_EXAMPLE_IDS so that an evaluation
can leave them out) or written by the developer for this prompt. None comes from a held-out set or a scenario card.
The model is loaded offline from the local Hugging Face cache.
"""
import atexit
import copy
import hashlib
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "llm_cache")
FORMATS = ("letters", "words", "chat")
# the files that were downloaded for each model (the user approved exactly these on 2026-10-14)
MODEL_FILES = ["model.safetensors", "tokenizer.json", "vocab.json", "merges.txt", "config.json", "generation_config.json",
               "tokenizer_config.json", "LICENSE"]

EVENT_LETTERS = {"A": "expense", "B": "income", "C": "none"}
CATEGORY_LETTERS = {"A": "groceries", "B": "transport", "C": "food", "D": "shopping", "E": "utilities",
                    "F": "entertainment", "G": "other", "H": "none"}
EVENT_WORDS = {"A": "spent", "B": "received", "C": "neither"}
CATEGORY_WORDS = {"A": "groceries", "B": "transport", "C": "food", "D": "shopping", "E": "utilities",
                  "F": "entertainment", "G": "other", "H": "unknown"}

_EVENT_HEAD = {
    "letters": """You help a personal-finance app understand what a user said. Read ONE sentence and choose the letter that describes it.

A = The speaker says they already SPENT or PAID money: a purchase or payment that has happened.
B = The speaker says they already RECEIVED money: salary, a refund, a gift, money paid back to them, a sale.
C = Anything else: a question about their money, a request to change or delete a record, a plan, an intention or a hypothetical, a statement that something was NOT paid or bought, a habit or a standing fact, money spent or received by someone else, an opinion or a complaint, or a number that is not money.
""",
    "words": """You help a personal-finance app understand what a user said. Read ONE sentence and say what kind of statement it is.

spent = The speaker says they already SPENT or PAID money: a purchase or payment that has happened.
received = The speaker says they already RECEIVED money: salary, a refund, a gift, money paid back to them, a sale.
neither = Anything else: a question about their money, a request to change or delete a record, a plan, an intention or a hypothetical, a statement that something was NOT paid or bought, a habit or a standing fact, money spent or received by someone else, an opinion or a complaint, or a number that is not money.
"""}
_EVENT_HEAD["chat"] = _EVENT_HEAD["words"]

# (sentence, letter, dev id or None). Sentences with a dev id come from dataset_dev.json; the rest were written for this prompt.
EVENT_SHOTS = [
    ("I paid 450 for medicines yesterday.", "A", "dev-005"),
    ("Could you please list my travel expenses for March?", "C", None),
    ("My salary of 40000 came in today.", "B", "dev-038"),
    ("I will spend 500 on groceries tomorrow.", "C", "dev-055"),
    ("um i spent 200 on uh groceries yesterday", "A", "dev-043"),
    ("My brother bought a new phone for 15000.", "C", None),
    ("Paid 800 for the gym membership, no wait, 900.", "A", None),
    ("Please delete my 500 grocery expense from yesterday.", "C", "dev-050"),
    ("A client paid me 6500 for the work I did.", "B", None),
    ("I haven't paid the electricity bill yet.", "C", None),
    ("I went to the market today and spent 300 on groceries, it was so crowded.", "A", "dev-041"),
    ("How much did I spend on transportation last month?", "C", "dev-046"),
    ("Chai and a bun, 25.", "A", None),
    ("I walked 5000 steps today.", "C", "dev-058"),
    ("Got a cashback of 50 rupees yesterday.", "B", None),
    ("Petrol is 105 a litre now, so costly.", "C", None),
    ("I spent some money on snacks today.", "A", None),
    ("I think I spent too much on eating out.", "C", None),
    ("If I take the longer course it will cost 12000.", "C", None),
    ("I usually spend a lot on transport.", "C", "dev-053"),
    ("No spending today.", "C", None),
    ("I paid 85 for the auto this morning.", "A", None),
]

_CATEGORY_HEAD = {
    "letters": """You help a personal-finance app sort expenses. Read ONE sentence about money the speaker spent and choose the letter of the category of what the money was for.

A = groceries (vegetables, fruit, milk, rice, eggs, bread, household food staples)
B = transport (auto, cab, bus, metro, train, flight, petrol, tolls, fares)
C = food (meals, tea, coffee, snacks, restaurants, food delivery)
D = shopping (clothes, shoes, bags, watches, phone accessories)
E = utilities (electricity, water or gas bill, internet, mobile recharge)
F = entertainment (movies, streaming subscriptions, shows, games)
G = other (anything else that is stated: medicine, rent, a haircut, fees, repairs, insurance)
H = not stated (the sentence does not say what the money was for)
""",
    "words": """You help a personal-finance app sort expenses. Read ONE sentence about money the speaker spent and say the category of what the money was for.

groceries = vegetables, fruit, milk, rice, eggs, bread, household food staples
transport = auto, cab, bus, metro, train, flight, petrol, tolls, fares
food = meals, tea, coffee, snacks, restaurants, food delivery
shopping = clothes, shoes, bags, watches, phone accessories
utilities = electricity, water or gas bill, internet, mobile recharge
entertainment = movies, streaming subscriptions, shows, games
other = anything else that is stated: medicine, rent, a haircut, fees, repairs, insurance
unknown = the sentence does not say what the money was for
"""}
_CATEGORY_HEAD["chat"] = _CATEGORY_HEAD["words"]

CATEGORY_SHOTS = [
    ("I paid 450 for medicines yesterday.", "G", "dev-005"),
    ("Picked up rice and lentils for 420.", "A", None),
    ("I spent 200 today.", "H", "dev-023"),
    ("Auto fare came to 80.", "B", "dev-012"),
    ("Had lunch at the canteen, 120 rupees.", "C", None),
    ("Bought a pair of jeans for 1,800.", "D", None),
    ("Last week I paid 600 for a haircut.", "G", "dev-032"),
    ("Paid the electricity bill, 1,350.", "E", None),
    ("I paid 500.", "H", "dev-024"),
    ("Two movie tickets for 500.", "F", None),
    ("Gave 2,000 as rent.", "G", None),
    ("I paid for transport yesterday.", "B", "dev-021"),
    ("I ordered dinner from Swiggy for 380.", "C", "dev-036"),
    ("I paid one thousand two hundred rupees for the electricity bill.", "E", "dev-015"),
]

DEV_EXAMPLE_IDS = sorted({i for _, _, i in EVENT_SHOTS + CATEGORY_SHOTS if i})


def clean(text):
    return " ".join(str(text).split())


def spec(kind, fmt):
    """(prefix text, suffix template, answer strings whose first token is scored, the class of each answer)."""
    ev = kind == "ev"
    head = (_EVENT_HEAD if ev else _CATEGORY_HEAD)[fmt]
    shots = EVENT_SHOTS if ev else CATEGORY_SHOTS
    letters = EVENT_LETTERS if ev else CATEGORY_LETTERS
    words = EVENT_WORDS if ev else CATEGORY_WORDS
    if fmt == "letters":
        body = "".join(f"\nSentence: {s}\nAnswer: {a}\n" for s, a, _ in shots)
        return head + body, "\nSentence: {t}\nAnswer:", [" " + k for k in letters], list(letters.values())
    classes = list(letters.values())
    answers = list(words.values())
    if fmt == "words":
        body = "".join(f"\nSentence: {s}\nAnswer: {words[a]}\n" for s, a, _ in shots)
        return head + body, "\nSentence: {t}\nAnswer:", [" " + w for w in answers], classes
    # chat: the instructions and examples sit in the system message and the model answers as the assistant
    body = "".join(f"\nSentence: {s}\nAnswer: {words[a]}\n" for s, a, _ in shots)
    system = head + "\nExamples:" + body + "\nAnswer with one word only."
    return (f"<|im_start|>system\n{system}<|im_end|>\n",
            "<|im_start|>user\nSentence: {t}<|im_end|>\n<|im_start|>assistant\n", answers, classes)


def load_model(model_id, dtype="bfloat16", mmap=True):
    """(tokenizer, model) from the local Hugging Face cache.

    With mmap=True the bf16 weights are mapped straight from the checkpoint file instead of being copied into memory: the pages are
    clean file pages, so under memory pressure the operating system drops them and reads them back from disk instead of swapping
    them out (on a PC with a browser open the copied model made the machine thrash, about 11,000 pages per second). The numbers are
    identical because the same bytes are used. Anything unusual about the checkpoint falls back to the standard loader."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    path = snapshot_download(model_id, local_files_only=True, allow_patterns=MODEL_FILES)
    tok = AutoTokenizer.from_pretrained(path)
    if mmap and dtype == "bfloat16":
        try:
            import struct
            st = os.path.join(path, "model.safetensors")
            config = AutoConfig.from_pretrained(path)
            with open(st, "rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_len))
            base = 8 + header_len
            header.pop("__metadata__", None)
            assert base % 2 == 0 and all(m["dtype"] == "BF16" for m in header.values())
            big = torch.from_file(st, shared=False, size=os.path.getsize(st) // 2, dtype=torch.bfloat16)
            state = {}
            for name, m in header.items():
                a, b = m["data_offsets"]
                state[name] = big[(base + a) // 2:(base + b) // 2].view(m["shape"])
            with torch.device("meta"):
                model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
            model.load_state_dict(state, strict=False, assign=True)
            model.tie_weights()
            rot = model.model.rotary_emb                            # a buffer built on the meta device: rebuild it on the CPU
            model.model.rotary_emb = type(rot)(config=config)
            left = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
            assert not left, left
            model.eval()
            model._mmap_loaded = True
            return tok, model
        except Exception as exc:                                    # fall back to the standard loader
            print(f"[llm_scorer] mmap loading failed ({type(exc).__name__}: {exc}); using the standard loader")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype))
    model.eval()
    return tok, model


class Scorer:
    """One model, one prompt format, two questions, probabilities over the answers."""

    def __init__(self, model_id, fmt="words", dtype="bfloat16"):
        import torch
        assert fmt in FORMATS, fmt
        self.torch = torch
        self.model_id, self.fmt = model_id, fmt
        self.tag = model_id.split("/")[-1] + "__" + fmt
        if (model_id, dtype) not in _MODELS:                  # prompt formats of one model share the loaded weights
            _MODELS[(model_id, dtype)] = load_model(model_id, dtype)
        self.tok, self.model = _MODELS[(model_id, dtype)]
        self._state = {}
        self._cache_path = os.path.join(CACHE_DIR, self.tag + ".json")
        self._cache = {}
        if os.path.exists(self._cache_path):
            with open(self._cache_path, encoding="utf-8") as f:
                self._cache = json.load(f)
        self._dirty = False
        self._new = 0
        atexit.register(self.save)

    # ---------------------------------------------------------------- disk cache of probabilities
    def save(self):
        if self._dirty:
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(self._cache_path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(self._cache, f)
            os.replace(self._cache_path + ".tmp", self._cache_path)
            self._dirty = False

    @staticmethod
    def _key(kind, text):
        return kind + ":" + hashlib.sha1(clean(text).encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------- the forward passes
    def _prepare(self, kind):
        if kind not in self._state:
            prefix, suffix, answers, classes = spec(kind, self.fmt)
            ids = self.tok(prefix, return_tensors="pt", add_special_tokens=False).input_ids
            with self.torch.no_grad():
                cache = self.model.model(input_ids=ids, use_cache=True).past_key_values      # no vocabulary logits for the prefix
            first = [self.tok.encode(a, add_special_tokens=False)[0] for a in answers]
            assert len(set(first)) == len(first), ("the first tokens of the answers are not distinct", answers, first)
            self._state[kind] = (cache, suffix, first, classes)
        return self._state[kind]

    def _score_batch(self, kind, texts):
        """Answer probabilities for several utterances in one pass. The prompt prefix is shared; the suffixes are right-padded, which is
        harmless because attention is causal (a real token never looks at the padding after it); only the last real position of each row
        is turned into vocabulary logits."""
        torch = self.torch
        cache, suffix, first, _ = self._prepare(kind)
        enc = [self.tok(suffix.format(t=clean(t)), add_special_tokens=False).input_ids for t in texts]
        rows, width = len(enc), max(len(e) for e in enc)
        ids = torch.zeros((rows, width), dtype=torch.long)
        for i, e in enumerate(enc):
            ids[i, :len(e)] = torch.tensor(e)
        kv = copy.deepcopy(cache)
        if rows > 1:
            kv.batch_repeat_interleave(rows)
        with torch.no_grad():
            hidden = self.model.model(input_ids=ids, past_key_values=kv, use_cache=True).last_hidden_state
            last = hidden[torch.arange(rows), torch.tensor([len(e) - 1 for e in enc])]
            logits = self.model.lm_head(last).float()[:, first]
        return torch.softmax(logits, dim=-1).tolist()

    def prefetch(self, kind, texts, batch_size=8):
        """Answer (and cache) the questions not yet cached, a few utterances per forward pass: with a model that does not fit in free
        memory each pass re-reads the weights from disk, so sharing a pass between utterances is much faster."""
        todo = list(dict.fromkeys(clean(t) for t in texts if self._key(kind, t) not in self._cache))
        for i in range(0, len(todo), batch_size):
            chunk = todo[i:i + batch_size]
            for t, p in zip(chunk, self._score_batch(kind, chunk)):
                self._cache[self._key(kind, t)] = p
            self._dirty = True
            self.save()                                       # a long run survives an interruption

    def _scored(self, kind, text):
        key = self._key(kind, text)
        if key not in self._cache:
            self._cache[key] = self._score_batch(kind, [text])[0]
            self._dirty = True
            self._new += 1
            if self._new % 10 == 0:                           # a long run survives an interruption
                self.save()
        return self._cache[key]

    # ---------------------------------------------------------------- public questions
    def event_probs(self, text):
        return dict(zip(EVENT_LETTERS.values(), (float(v) for v in self._scored("ev", text))))

    def cat_probs(self, text):
        return dict(zip(CATEGORY_LETTERS.values(), (float(v) for v in self._scored("cat", text))))


_SCORERS = {}
_MODELS = {}


def get_scorer(model_id, fmt="words", dtype="bfloat16"):
    if (model_id, fmt, dtype) not in _SCORERS:
        _SCORERS[(model_id, fmt, dtype)] = Scorer(model_id, fmt, dtype)
    return _SCORERS[(model_id, fmt, dtype)]


def release():
    """Drop loaded models (a harness calls this between extractors to give the memory back)."""
    import gc
    for s in _SCORERS.values():
        s.save()
    _SCORERS.clear()
    _MODELS.clear()
    gc.collect()
