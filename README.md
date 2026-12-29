<p align="center">
  <img src="assets/readme/banner.svg" alt="FinTalk: talk to your money" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/core%20dependencies-0-16a34a" alt="No core dependencies">
  <img src="https://img.shields.io/badge/web-React%20%2B%20Vite-4f46e5?logo=react&logoColor=white" alt="React and Vite">
  <img src="https://img.shields.io/badge/storage-SQLite-003B57?logo=sqlite&logoColor=white" alt="SQLite">
  <img src="https://img.shields.io/badge/runs-100%25%20local-0891b2" alt="Runs locally">
</p>

**FinTalk is a money diary you can talk to.** Say what you spent, ask where it went, and fix mistakes in plain English.
No forms, no menus, no cloud account.

<p align="center">
  <img src="assets/readme/demo.svg" alt="Animated FinTalk conversation" width="90%">
</p>

## ✨ What you can say

| You want to | Just say |
|---|---|
| ➕ Add an expense or income | *"I spent 200 rupees on groceries"* |
| ✏️ Fix a mistake | *"No, it was 250"* |
| ❓ Ask about your money | *"How much did I spend last month?"* |
| 🗑️ Delete something | *"Delete the last transaction"* (it asks first) |
| ↩️ Change your mind | *"undo"* |

## 🖥️ The web app

Chat on the left, live totals on the right. The microphone is optional, and you check the text before it is sent.

<p align="center">
  <img src="assets/readme/web-app.png" alt="FinTalk web page with a conversation, totals and recent entries" width="100%">
</p>

## 🚀 Try it in one minute

Needs Python 3.10 or newer. Nothing to install for the terminal version.

```bash
git clone https://github.com/ashmita13dutta/fintalk.git
cd fintalk
python run_fintalk.py
```

<details>
<summary><b>Web page</b> (needs Node.js)</summary>

```bash
cd web
npm install
npm run build
cd ..
python run_web.py
```

Then open http://127.0.0.1:8765. Add `--db :memory:` for a throwaway ledger.

</details>

<details>
<summary><b>Microphone</b> (optional)</summary>

```bash
pip install "faster-whisper==1.2.1" "av<17"
```

It also needs a Whisper model (`base` by default) already in your local cache. FinTalk downloads nothing while running.

</details>

<details>
<summary><b>Tests</b></summary>

```bash
pip install pytest
python -m pytest
```

149 pass, plus 1 expected failure that records a known wrong answer.

</details>

## 🧠 How it works

<p align="center">
  <img src="assets/readme/flow.svg" alt="How a sentence becomes a ledger entry" width="100%">
</p>

Speech is turned into text by an optional local Whisper model.

No language model writes the replies or does the sums. Every number you see comes straight from the ledger.

## 🛡️ Careful with your money

- **Never guesses an amount.** If it is missing, FinTalk asks.
- **Reads every entry back** so you can catch mistakes.
- **Asks before deleting**, and before saving a duplicate or a very large amount.
- **Stores paise as integers**, so totals have no rounding errors.
- **Keeps a change history**, which is what makes `undo` work.

## 📊 The research behind it

FinTalk is also a research project: does a learned model really beat hand-written rules at understanding spending
sentences? Each extractor ran **once** on a blind set of 54 examples.

| Extractor | Unsafe outputs | Fully correct |
|---|:---:|:---:|
| Rules v1 | 4 | 28 / 54 |
| Rules v1.1 | 1 | 37 / 54 |
| **Rules v1.2** (used in the app) | **0** | **39 / 54** |
| Rules v1.1 + embedding classifier | 1 | 38 / 54 |
| Rules v1.2 + Qwen2.5-0.5B | 0 | 39 / 54 |

**The takeaway:** neither learned layer improved on the rules on this data.

**The fine print:** the blind set was written by language models from scenario cards, not by real speakers, and 54
examples is small. Full details are in the [experiment log](docs/experiments.md).

## 🚧 Honest status

| Ready | Partly | Not built yet |
|---|---|---|
| Text conversation, ledger, corrections, queries, web page | English speech input (accuracy not measured in the app) | Hindi, Bengali, Hinglish · spoken replies · accounts and encryption |

## 🗂️ Project map

```
src/fintalk/   the brain: understanding, dates, conversation, ledger
web/           React + Vite web page
tests/         automated tests
research/      experiments and benchmarks
docs/          architecture, decisions, experiment log
```

Read more: [architecture](docs/architecture.md) · [decisions](docs/decisions.md) · [experiments](docs/experiments.md)


## 📄 Licence

[MIT](LICENSE) for the code. Third-party data keeps its own licence (see below).

---

<sub>FLEURS sentences listed in <code>research/asr/</code> are from the FLEURS dataset (Google), CC-BY-4.0. The NPTEL-based
evaluation set is not redistributed here.</sub>
