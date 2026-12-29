# Annotation guide: English transaction-creation extraction (INR)

You will label short utterances, each written by a different person speaking to a voice assistant that tracks personal money.
Label what the TEXT says. Follow this guide literally. If the guide does not decide a case, make your best judgment and add a flag.

### Record format

```json
{"id": "x-001", "tag": "spelled_amount", "source": "claude_draft", "utterance": "...",
 "expected": {"is_transaction": true, "type": "expense", "amount": 350, "category": "groceries",
              "description": "vegetables", "date": "yesterday", "merchant": null}}
```
A non-transaction has `"expected": {"is_transaction": false}` and nothing else. An optional
`"flags": [...]` field (after `source`) marks examples that need special handling, see *Flags* below.

### Labeling conventions

Labels describe what the **text says**, not what the speaker might have meant.

| Field | Convention |
|---|---|
| `is_transaction` | `true` iff the utterance reports or asks to log **one completed** financial event by the speaker, even if fields are missing ("I spent on groceries", "Log my grocery expense"). `false` for queries, edit/delete requests, plans, hypotheticals, negations, habits, someone else's payment, opinions, and any number that isn't money. |
| `type` | `expense` or `income`. Money received of any kind (salary, freelance, bonus, gift, refund, rent received) is `income`. Placeholder convention, to revisit with the taxonomy. |
| `amount` | Number in rupees. Spelled numbers become digits; `2.5k` is 2500. `null` if no amount is stated or it is vague ("a little", "some money", "a few hundred", "a couple hundred"). A quantity is not an amount ("3 shirts" has `amount: null`). Never a guess. |
| `category` | Closed list: `groceries`, `transport`, `food`, `shopping`, `utilities`, `entertainment`, `other`, or `null`. Income may also use `salary` (pay: salary, freelance payment); otherwise income is `null`. `null` = the utterance does not say what it was for. `other` = it says what, and it isn't in the list. A merchant alone does not set a category ("500 at Big Bazaar" is `null`). This list is a placeholder for testing extraction, **not** the final taxonomy. |
| `description` | The item word or phrase as spoken, lowercase, without articles ("groceries", "auto fare", "freelance work"). `null` if none was spoken. |
| `date` | Default `"today"` when no date is spoken (also "this morning/afternoon/evening"). Otherwise one of: `yesterday`, `day before yesterday`, `last week`, `last month`, `last <Weekday>`, `<Month>`, `<Month> <day>`. Resolution to a calendar date is out of scope. |
| `merchant` | A named business as spoken, original capitalization ("Big Bazaar", "Swiggy"). Generic places ("the market") and people ("the auto driver") are `null`. |

Category guide for annotators: **groceries** = groceries, vegetables, fruits, milk;
**transport** = auto, cab, metro, bus, train, petrol, fare; **food** = lunch, dinner, tea, coffee,
snacks; **shopping** = clothes, shirts, t-shirts; **utilities** = electricity bill, broadband, phone
recharge; **entertainment** = movie tickets; **salary** (income only) = salary, freelance payment;
**other** = anything else that is stated (medicine, rent, haircut).

**Category guide extension**: **groceries** also covers staples such as rice, eggs, bread and tomatoes; **transport** also covers tolls, rickshaws and e-rickshaws, train tickets and travel-card top-ups; **food** also covers any prepared or packaged food and drink (biryani, cake, sandwich, chips, cold drink); **shopping** also covers accessories such as a phone cover or screen guard, and shoes, jeans, kurtas and bags; **utilities** also covers a water bill and a mobile plan recharge; **entertainment** also covers a streaming (OTT) subscription; **other** also covers tailoring or stitching, insurance, stationery, a newspaper subscription, a gym membership, a donation, a dentist or doctor visit, school fees, a plumber or repair, and a domestic helper's pay.

**Category guide extension 2**: **other** also covers courier and postage charges, household supplies not named above (candles, matches, cleaning items) and gifts. Spectacles and other eyewear are **not** decided (health or accessory): they stay flagged.

**Additional conventions**

- **Never compute amounts.** The amount is a number stated in the text; no sums, splits or other arithmetic.
- **Self-correction: the last-stated value wins** ("500 for the cab, wait no, it was 450" gives 450), including spelled numbers.
- **"around N" / "about N" is N.**
- **"last night" is `yesterday`.**
- **One lakh is 100,000** ("1.5 lakh" gives 150000).

**Further conventions**

- **Spoken amounts are read the way an Indian English speaker means them:** "twenty five hundred" is 2500, "five fifty" is 550, "one sixty five" is 165, "a hundred fifty" is 150, "thirty two hundred" is 3200, "seventy five hundred" is 7500, "one thousand three fifty" is 1350.
- **Extra words addressed to the assistant** ("note this down", "please add it as expense", "hey") do not change the label. The type is decided by what happened: money paid out is `expense`, money received is `income`.

## Flags
Add the codes that apply to a record's "flags" list (usually none):
- out_of_scope_code_mixed: the utterance relies on a non-English word for a field (for example 'kal' for yesterday, or a whole phrase in another language). Still give your best label.
- out_of_scope_currency: the amount is in a currency other than rupees
- out_of_scope_multi_event: the utterance reports more than one financial event; label the FIRST event only
- out_of_scope_date: the date cannot be expressed in the allowed date set (for example 'the 1st of this month', 'a few days back')
- guide_gap_split_bill: a shared bill where it is not clear which amount is the speaker's own
- guide_gap_income_source: money received where it is unclear whether it is income (for example a loan repayment)
- guide_gap_category: the category is unclear under the category guide (for example parking, tolls)
- guide_gap_date: the date wording is not covered (for example a bare weekday name)
- ambiguous: a reasonable annotator could label this differently even with the guide
