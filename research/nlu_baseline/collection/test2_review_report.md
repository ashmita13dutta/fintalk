# test2 label review (for the dataset owner)

These labels come from the majority of three blind annotators. Check them against the guide in research/README.md, fix anything wrong in dataset_test2.json, then freeze: `python evaluate.py --freeze test2 --note "..."`.
Items with flags are excluded from headline scores. `annotator_disagreement` means the three annotators did not all agree.

| id | card | source | flags | utterance | label |
|---|---|---|---|---|---|
| test2-001 | A1 | sim01_llm | - | Okay, note this down, today morning I took onion and potato from the market, ninety rupees total. Onion is again getting costly, I tell you. | expense amount=90 category=groceries date=today merchant=None |
| test2-002 | A1 | sim19_llm | out_of_scope_code_mixed | Note down. Alu piyaj, 90 toka. | expense amount=90 category=groceries date=today merchant=None |
| test2-003 | A2 | sim01_llm | - | Please add one entry, electricity bill, rupees eighteen hundred, I have paid it online today evening itself. It came on the higher side this time, what to do. | expense amount=1800 category=utilities date=today merchant=None |
| test2-004 | A2 | sim19_llm | - | Ei, current bill 1800, online pay korilu. Add. | expense amount=1800 category=utilities date=today merchant=None |
| test2-005 | A3 | sim01_llm | - | Add five hundred rupees for petrol, I got it filled in my bike while coming back home. Prices are just going up and up, no? | expense amount=500 category=transport date=today merchant=None |
| test2-006 | A3 | sim19_llm | - | Aji bike petrol 500. Note down. | expense amount=500 category=transport date=today merchant=None |
| test2-007 | A4 | sim01_llm | - | I bought vegetables today but how much I paid, that I am not remembering now. Just add it, amount I will tell you later. | expense amount=None category=groceries date=today merchant=None |
| test2-008 | A4 | sim19_llm | - | Vegetable buy today. Price forget... monot nai. Add. | expense amount=None category=groceries date=today merchant=None |
| test2-009 | A5 | sim01_llm | - | Note this down please, salary got credited today in my bank account, forty-five thousand. Thank God it came on time. | income amount=45000 category=salary date=today merchant=None |
| test2-010 | A6 | sim02_llm | - | Hey, umm, today I took rickshaw, it was eighty rupees only... no no sorry, hundred rupees only. | expense amount=100 category=transport date=today merchant=None |
| test2-011 | A6 | sim20_llm | - | Aaj auto ride 80 rupees... no no, 100 rupees. Sorry. | expense amount=100 category=transport date=today merchant=None |
| test2-012 | A7 | sim02_llm | - | Hey, can you please tell me how much kharcho I have done on food this month? | not a transaction |
| test2-013 | A7 | sim20_llm | - | Umm, this month food how much I spent, tell me. | not a transaction |
| test2-014 | A8 | sim02_llm | - | Hey, one entry I made earlier today was by mistake only, please remove that one. | not a transaction |
| test2-015 | A8 | sim20_llm | - | The wrong one I put in today, remove it please. | not a transaction |
| test2-016 | A9 | sim02_llm | - | Hey, have you noticed how costly vegetables have become these days? Mongvari is too much, no? | not a transaction |
| test2-017 | A9 | sim20_llm | - | Vegetable bhaav very much high now-a-days, no? Tomato, onion, everything costly. | not a transaction |
| test2-018 | A10 | sim02_llm | - | Hey, so today I went to the mall with my friend, it was so crowded, bahu bhid, you cannot imagine. Then I bought one T-shirt, eight hundred ninety-nine rupees only. | expense amount=899 category=shopping date=today merchant=None |
| test2-019 | A10 | sim20_llm | - | Today I went to mall with my friend, you know, very very crowded, aga. Bought one T-shirt for 899 rupees. | expense amount=899 category=shopping date=today merchant=None |
| test2-020 | B1 | sim21_llm | - | Yesterday I went by metro to market, ticket 45 rupees only. | expense amount=45 category=transport date=yesterday merchant=None |
| test2-021 | B2 | sim03_llm | guide_gap_category | Um, last Saturday I buy one pair shoe from Bata, like, two thousand four hundred and ninety nine rupees | expense amount=2499 category=shopping date=last Saturday merchant=Bata |
| test2-022 | B2 | sim21_llm | out_of_scope_code_mixed | Pichle Saturday I bought one pair joote at Bata, 2,499 only. | expense amount=2499 category=shopping date=last Saturday merchant=Bata |
| test2-023 | B3 | sim03_llm | - | Day before yesterday, um, I give three fifty rupees at the medical dokan for medicine | expense amount=350 category=other date=day before yesterday merchant=None |
| test2-024 | B3 | sim21_llm | out_of_scope_code_mixed | Day before yesterday I have paid 350 rupees only at medical store, for dawai. | expense amount=350 category=other date=day before yesterday merchant=None |
| test2-025 | B4 | sim03_llm | out_of_scope_currency | Today, um, I pay two fifty taka | expense amount=250 category=None date=today merchant=None |
| test2-026 | B4 | sim21_llm | out_of_scope_code_mixed | Aaj I paid 250 rupees only, bas. | expense amount=250 category=None date=today merchant=None |
| test2-027 | B5 | sim03_llm | - | Yesterday, uh, I sell my old cycle to neighbour, like, three thousand five hundred rupees | income amount=3500 category=None date=yesterday merchant=None |
| test2-028 | B5 | sim21_llm | out_of_scope_code_mixed | Kal I have sold my old cycle to padosi, 3,500 rupees I got. | income amount=3500 category=None date=yesterday merchant=None |
| test2-029 | B6 | sim04_llm | - | Um, so I bought groceries yesterday, no no sorry, day before yesterday, like for six hundred rupees. | expense amount=600 category=groceries date=day before yesterday merchant=None |
| test2-030 | B6 | sim22_llm | - | Please note, I bought groceries for ₹600 yesterday. Nahi, sorry, not yesterday, the day before yesterday. | expense amount=600 category=groceries date=day before yesterday merchant=None |
| test2-031 | B7 | sim04_llm | - | Can you tell me, um, like, last week I spent maximum money on what? | not a transaction |
| test2-032 | B7 | sim22_llm | - | Please tell me, last week, on which thing I spent maximum money? | not a transaction |
| test2-033 | B8 | sim04_llm | - | So basically I am, I am thinking to buy one laptop next week, um, twenty thousand rupees, but not bought yet, okay, just planning. | not a transaction |
| test2-034 | B8 | sim22_llm | - | Next week I am thinking to buy a laptop, for ₹20,000. I have not bought it yet, only planning. | not a transaction |
| test2-035 | B9 | sim04_llm | - | Today lunch, my friend paid for all of us, like everybody, so um, I didn't have to pay anything, basically zero. | not a transaction |
| test2-036 | B9 | sim22_llm | - | Today for lunch my friend paid for everyone, so I paid nothing. Just informing you. | not a transaction |
| test2-037 | B10 | sim04_llm | - | Hey, um, the cricket match was superb, like what a game, and then on the way out I got samosas, forty rupees only. | expense amount=40 category=food date=today merchant=None |
| test2-038 | B10 | sim22_llm | - | Today's match was really great, so much mazaa. While coming out, I bought samosas for 40 rupees. | expense amount=40 category=food date=today merchant=None |
| test2-039 | C1 | sim05_llm | - | um today lunch in canteen, like one twenty rupees | expense amount=120 category=food date=today merchant=None |
| test2-040 | C1 | sim23_llm | - | Hello, okay, so today I ate lunch at the canteen downstairs in my office, it came to 120 rupees, please add it. | expense amount=120 category=food date=today merchant=None |
| test2-041 | C2 | sim05_llm | - | yesterday night booked, um, booked two movie tickets in BookMyShow, total seven hundred | expense amount=700 category=entertainment date=yesterday merchant=BookMyShow |
| test2-042 | C2 | sim23_llm | - | Yesterday night, I mean kal raat, I booked two tickets for a film on BookMyShow, 700 rupees all together, add that. | expense amount=700 category=entertainment date=yesterday merchant=BookMyShow |
| test2-043 | C3 | sim05_llm | annotator_disagreement | fourteenth Feb we went restaurant with family, basically spent fifteen hundred there | expense amount=1500 category=food date=February 14 merchant=None |
| test2-044 | C3 | sim23_llm | - | On 14th February my family and I went out to a restaurant, it cost 1,500 rupees, please note. | expense amount=1500 category=food date=February 14 merchant=None |
| test2-045 | C4 | sim05_llm | - | um dinner today with three friends, total bill was sixteen hundred but my share is four hundred only | expense amount=400 category=food date=today merchant=None |
| test2-046 | C4 | sim23_llm | - | Today, me and three friends, we had dinner, the bill was 1,600 total, my share was 400, so I paid 400. | expense amount=400 category=food date=today merchant=None |
| test2-047 | C5 | sim05_llm | - | um received six thousand on last Friday, basically freelance payment from client | income amount=6000 category=salary date=last Friday merchant=None |
| test2-048 | C5 | sim23_llm | - | Last Friday the payment came in from one of my freelance clients, 6,000 rupees, please note that. | income amount=6000 category=salary date=last Friday merchant=None |
| test2-049 | C6 | sim06_llm | - | um okay, note this down, I spent chala on groceries today, like a lot, but I don't wanna tell exact number, just put it as big amount, basically | expense amount=None category=groceries date=today merchant=None |
| test2-050 | C6 | sim24_llm | - | Hello ji, today grocery shopping, bahut paisa gone, too much. Exact I not telling, you just write grocery | expense amount=None category=groceries date=today merchant=None |
| test2-051 | C7 | sim06_llm | - | um the one I added earlier, it's showing three hundred rupees, but it should be three fifty, like three fifty, so can you change that, fix it na | not a transaction |
| test2-052 | C7 | sim24_llm | - | Sorry ji, before I said 300 rupees, that is galat, it is 350 rupees only. Please change kar do | not a transaction |
| test2-053 | C8 | sim06_llm | - | um okay, for fun only, log that I walked like eight thousand steps today, eight thousand, yeah | not a transaction |
| test2-054 | C8 | sim24_llm | - | Arre, today I walk 8000 step, full day in shop. Just like that I am telling | not a transaction |
| test2-055 | C9 | sim06_llm | - | um, no spending today, like nothing bought, zero, basically | not a transaction |
| test2-056 | C9 | sim24_llm | - | Ji, today nothing I purchase, kuch bhi nahi. No kharcha today | not a transaction |
| test2-057 | C10 | sim06_llm | - | okay, add a reminder to pay house rent, um, twelve thousand rupees, on the first next month, yeah | not a transaction |
| test2-058 | C10 | sim24_llm | - | Please ji, remind me next month 1st date, rent 12,000 rupees only I have to give. You can do na? | not a transaction |
