# test3 label review (for the dataset owner)

These labels come from the majority of three blind annotators. Check them against the guide in research/README.md and fix anything wrong in dataset_test3.json BEFORE it is frozen; once frozen, a change needs a new freeze note. Items with flags are excluded from headline scores. `annotator_disagreement`: the three annotators did not all agree. `annotator_card_mismatch`: the majority label differs from the facts the scenario card intended (the contributor may simply not have said them).

| id | card | source | flags | utterance | label |
|---|---|---|---|---|---|
| test3-001 | J1 | sim41_llm | - | hey, 1 kilo apple and 1 litre milk this morning, 230 total | expense amount=230 category=groceries date=today merchant=None |
| test3-002 | J1 | sim48_llm | out_of_scope_code_mixed | hello? you listening na? ok... today morning I buy 1 kilo apple and 1 litre doodh, 230 rupees total. apple so costly now baap re | expense amount=230 category=groceries date=today merchant=None |
| test3-003 | J2 | sim41_llm | - | hey, delhi to jaipur flight last wednesday, 4800 | expense amount=4800 category=transport date=last Wednesday merchant=None |
| test3-004 | J2 | sim48_llm | out_of_scope_code_mixed | maagchya Wednesday la I go Delhi to Jaipur in aeroplane, ticket ₹4,800. first time I sit in flight, ears was paining so much | expense amount=4800 category=transport date=last Wednesday merchant=None |
| test3-005 | J3 | sim41_llm | - | hey mobile bill 699, paid online today | expense amount=699 category=utilities date=today merchant=None |
| test3-006 | J3 | sim48_llm | out_of_scope_code_mixed | aaj mobile bill bharla online, 699. dada show me how to pay in phone, first time I do myself only | expense amount=699 category=utilities date=today merchant=None |
| test3-007 | J4 | sim41_llm | - | hey, highway dhaba dinner tonight, 275 rupees | expense amount=275 category=food date=today merchant=None |
| test3-008 | J4 | sim48_llm | - | tonight dinner at one dhaba, highway wala, I pay 275 rupees. food khup tikhat but tasty, my mouth still burning | expense amount=275 category=food date=today merchant=None |
| test3-009 | J5 | sim41_llm | - | hey, airline refund came today, 1150, for that cancelled ticket | income amount=1150 category=None date=today merchant=None |
| test3-010 | J5 | sim48_llm | - | today refund come from airline, 1150, for the cancel ticket. I was thinking paise gone only... ok note kar na | income amount=1150 category=None date=today merchant=None |
| test3-011 | J6 | sim42_llm | out_of_scope_code_mixed | Kal I paid the courier, uh, one hundred fifteen, no sorry, one hundred thirty five rupees only. | expense amount=135 category=other date=yesterday merchant=None |
| test3-012 | J6 | sim44_llm | - | Um yesterday I paid the courier guy like ₹115, no wait, sorry ₹135, can you note it down? | expense amount=135 category=other date=yesterday merchant=None |
| test3-013 | J7 | sim42_llm | - | Hi, sorry, could you please check how much amount went out for grocery last week? | not a transaction |
| test3-014 | J7 | sim44_llm | - | Hi, um, could you please tell me how much I spent on grocery stuff last week? Thank you. | not a transaction |
| test3-015 | J8 | sim42_llm | - | Actually, the credit card bill is still lying unpaid, I didn't do it yet. | not a transaction |
| test3-016 | J8 | sim44_llm | - | Um so, I haven't paid my credit card bill yet, like, I still have to, basically. | not a transaction |
| test3-017 | J9 | sim42_llm | - | Just for fun, today I went cycling, twelve kilometres only. | not a transaction |
| test3-018 | J9 | sim44_llm | - | Haha random, but I cycled 12 km today, um, just for fun. | not a transaction |
| test3-019 | J10 | sim42_llm | - | It was a rainy evening, and the bijli was gone for one hour, so I paid one hundred five rupees only for candles and matches from the corner shop. | expense amount=105 category=other date=today merchant=None |
| test3-020 | J10 | sim44_llm | - | Okay so it was a rainy evening, um, and the current went off for like 1 hour, so I paid ₹105 for candles and matchbox at the corner dokan. | expense amount=105 category=other date=today merchant=None |
| test3-021 | K1 | sim37_llm | - | So today I went to the village fair, ate one plate chaat, it cost sixty rupees. | expense amount=60 category=food date=today merchant=None |
| test3-022 | K1 | sim45_llm | - | Today at the fair... the village fair, one plate chaat, 60 rupees | expense amount=60 category=food date=today merchant=None |
| test3-023 | K2 | sim37_llm | - | On the fifth of June I paid two thousand seven hundred and fifty rupees, it was for my daughter's exam fees. | expense amount=2750 category=other date=June 5 merchant=None |
| test3-024 | K2 | sim45_llm | - | Paid my daughter exam fees, 2750, that was on 5th... 5th June | expense amount=2750 category=other date=June 5 merchant=None |
| test3-025 | K3 | sim37_llm | annotator_card_mismatch, guide_gap_category | Yesterday I purchased new glasses, I am not able to recall the exact amount right now. | expense amount=None category=shopping date=yesterday merchant=None |
| test3-026 | K3 | sim45_llm | annotator_card_mismatch, guide_gap_category | Bought new spectacles yesterday, how much it was... forgot, don't remember the amount | expense amount=None category=shopping date=yesterday merchant=None |
| test3-027 | K4 | sim37_llm | - | Last week I spent a good amount on Diwali gifts, but I would rather not disclose the figure. | expense amount=None category=other date=last week merchant=None |
| test3-028 | K4 | sim45_llm | - | Deepavali gifts last week, spent a lot... how much, that I'm not saying | expense amount=None category=other date=last week merchant=None |
| test3-029 | K5 | sim37_llm | - | Today I got my mobile screen changed, it was forty seven hundred rupees. | expense amount=4700 category=other date=today merchant=None |
| test3-030 | K5 | sim45_llm | - | Mobile screen, the display I mean, got it changed today, 4700 | expense amount=4700 category=other date=today merchant=None |
| test3-031 | K6 | sim40_llm | - | um hello, okay so basically last Saturday I took tickets for kabaddi match, like sixteen fifty it was, you write that | expense amount=1650 category=entertainment date=last Saturday merchant=None |
| test3-032 | K6 | sim43_llm | - | Hey, um, last Saturday only I paid 1650 for kabaddi match tickets, basically note it down | expense amount=1650 category=entertainment date=last Saturday merchant=None |
| test3-033 | K7 | sim40_llm | - | okay um the milk bill basically, normally every month it comes around nineteen fifty like that | not a transaction |
| test3-034 | K7 | sim43_llm | - | Um, my paal bill normally comes to 1950 per month, like that only | not a transaction |
| test3-035 | K8 | sim40_llm | - | um can you like remind me next week for property tax, seven thousand two hundred I have to pay, you can do reminder? | not a transaction |
| test3-036 | K8 | sim43_llm | - | Hey, seri, can you remind me next week for property tax, its 7200 rupees | not a transaction |
| test3-037 | K9 | sim40_llm | - | okay so my sister, she bought one fridge, um, fifty eight thousand she paid, basically | not a transaction |
| test3-038 | K9 | sim43_llm | - | My sister bought fridge for 58k, um, like, just note that | not a transaction |
| test3-039 | K10 | sim40_llm | - | um that sofa, like if I take that one it will be thirty two thousand, basically thirty two thousand it will cost | not a transaction |
| test3-040 | K10 | sim43_llm | - | Hey, if I buy that sofa, um, it will cost 32000 rupees, like, just so you know | not a transaction |
| test3-041 | L1 | sim38_llm | - | hey, bigbasket groceries last sunday, 1450 | expense amount=1450 category=groceries date=last Sunday merchant=bigbasket |
| test3-042 | L1 | sim46_llm | - | Okay, please note this down, last Sunday I placed one grocery order on BigBasket, 1450 rupees only. | expense amount=1450 category=groceries date=last Sunday merchant=BigBasket |
| test3-043 | L2 | sim38_llm | - | hey, cab with friend, we split it, my half 190 | expense amount=190 category=transport date=today merchant=None |
| test3-044 | L2 | sim46_llm | - | Kindly add cab fare 190 rupees only, I and my friend took one cab, total was 380 so we did half-half. | expense amount=190 category=transport date=today merchant=None |
| test3-045 | L3 | sim38_llm | - | hey, cousin gave 2600 today, marriage gift | income amount=2600 category=None date=today merchant=None |
| test3-046 | L3 | sim46_llm | - | Add this one, today I received 2,600 rupees only from my cousin, as a wedding gift. | income amount=2600 category=None date=today merchant=None |
| test3-047 | L4 | sim38_llm | - | hey, rs 125, bus ticket to airport this morning | expense amount=125 category=transport date=today merchant=None |
| test3-048 | L4 | sim46_llm | - | Note this down, today in the morning I went to the airport by bus, ticket was 125 rupees only. | expense amount=125 category=transport date=today merchant=None |
| test3-049 | L5 | sim38_llm | - | hey, bought a watch last week, 2350 rupees | expense amount=2350 category=shopping date=last week merchant=None |
| test3-050 | L5 | sim46_llm | - | Please add, I purchased one wristwatch last week, ₹2,350 only. | expense amount=2350 category=shopping date=last week merchant=None |
| test3-051 | L6 | sim39_llm | - | Hello... please show me my earning for this month, how much I got, I mean. Thank you. | not a transaction |
| test3-052 | L6 | sim47_llm | - | kindly show my income of this month | not a transaction |
| test3-053 | L7 | sim39_llm | - | Sorry, can you please delete the taxi entry of yesterday... that one only. | not a transaction |
| test3-054 | L7 | sim47_llm | - | please delete taxi entry of yesterday | not a transaction |
| test3-055 | L8 | sim39_llm | - | The lunch... the lunch entry has come as one forty five, but actually it is one seventy five. Please correct it. | not a transaction |
| test3-056 | L8 | sim47_llm | - | lunch entry 145 is galat please correct it to 175 | not a transaction |
| test3-057 | L9 | sim39_llm | - | Um, this is nothing to do with money, I know... but I had three litres of water today. Three litres! Good, no? | not a transaction |
| test3-058 | L9 | sim47_llm | - | today i have drunk full 3 litres of water | not a transaction |
| test3-059 | L10 | sim39_llm | - | Achha, you know the match... thirty eight thousand people came, in the stadium! Imagine. | not a transaction |
| test3-060 | L10 | sim47_llm | - | arre 38,000 people were there in the stadium for the match | not a transaction |
