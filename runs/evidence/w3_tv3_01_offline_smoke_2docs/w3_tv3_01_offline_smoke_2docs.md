# Offline prompt-construction smoke test — 2 llm_subset documents

- Document IDs in split order: `['1_19ecbplus', '3_1ecbplus']`
- Methods: Dr.ECI Explorer (3 prompt variants), Vanilla, CoT
- API calls: **0**. This checks input/prompt construction only, not API inference.

## Document 1: `1_19ecbplus`

- Pair ID: `1_19ecbplus::e1::e2`
- Source span: `Checks Into`
- Target span: `Rehires`

### Dr.ECI / causal

```text

"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,

Question: Is there a causal relationship between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Dr.ECI / causation

```text

"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,
Question: Is there causation between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Dr.ECI / causality

```text

"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,

Question: Is there causality between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Vanilla

```text
Question: Is there a causal relationship between Checks Into and Rehires?
```

### CoT

```text
Question: Is there a causal relationship between Checks Into and Rehires. Let's think step by step?
```

- Offline construction succeeded for all five prompt forms.

## Document 2: `3_1ecbplus`

- Pair ID: `3_1ecbplus::e1::e2`
- Source span: `Pulls On`
- Target span: `Handcuffs`

### Dr.ECI / causal

```text

"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,

Question: Is there a causal relationship between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Dr.ECI / causation

```text

"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,
Question: Is there causation between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Dr.ECI / causality

```text

"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,

Question: Is there causality between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Vanilla

```text
Question: Is there a causal relationship between Pulls On and Handcuffs?
```

### CoT

```text
Question: Is there a causal relationship between Pulls On and Handcuffs. Let's think step by step?
```

- Offline construction succeeded for all five prompt forms.

## Summary

- Documents: 2
- Prompt records rendered: 10
- No API/model calls or token cost.
