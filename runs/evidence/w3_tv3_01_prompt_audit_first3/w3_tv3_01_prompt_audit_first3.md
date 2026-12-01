# Explorer Prompt Audit — first 3 llm_subset documents

- Split source: `data/manifest/splits.json` → `llm_subset.docs`
- Document IDs (ordered): `['1_19ecbplus', '3_1ecbplus', '3_3ecbplus']`
- Scope: first pair of each document; all three Explorer prompt variants.
- Mode: offline; no model/API calls.

## Document 1: `1_19ecbplus`

- Pair ID: `1_19ecbplus::e1::e2`
- Source trigger reconstructed from spans: `Checks Into`
- Source trigger manifest field: `Checks Into`
- Source trigger normalized from span: `Checks Into`
- Source span/normalized trigger alignment: **MATCH**
- Source span/manifest field alignment: **MATCH**
- Target trigger reconstructed from spans: `Rehires`
- Target trigger manifest field: `Rehires`
- Target trigger normalized from span: `Rehires`
- Target span/normalized trigger alignment: **MATCH**
- Target span/manifest field alignment: **MATCH**

### Marked context

```text
http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
```

### Prompt variant `causal`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,

Question: Is there a causal relationship between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Prompt variant `causation`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,
Question: Is there causation between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Prompt variant `causality`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . usmagazine . com / celebrity - news / news / lindsay - lohan - checks - into - betty - ford - clinic - rehires - attorney - shawn - holley - 201335 Lindsay Lohan <source event>Checks<source event> <source event>Into<source event> Betty Ford Clinic , <target event>Rehires<target event> Attorney Shawn Holley MAY 3 , 2013 AT 1 : 10PM The 26 - year troubled starlet narrowly avoided jail time by checking into a second rehab center following her quick exit from Morningside Recovery in Newport Beach , Calif . on Thursday , May 2 . Santa Monica Chief Deputy City Attorney Terry White confirmed to the The Associated Press that Lohan has checked into an approved rehab facility . A source tells The Associated Press that the Liz & Dick star is now receiving treatment at the Betty Ford Center in Rancho Mirage , Calif . where she has spent time before . Lohan caused a stir on Thursday after she checked out of Morningside Recovery after only a few minutes , risking jail time with a probation violation . Now that Lohan is back at Betty Ford Center , she has also decided to rehire her former attorney Shawn Holley , who had been at her side during many of her courtroom appearances . During Lohan's stay at the famed Betty Ford Center in 2010 , Lohan was accused of attacking a female staffer , but she was not charged .
"source event": Checks Into,
"target event": Rehires,

Question: Is there causality between Checks Into and Rehires ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

## Document 2: `3_1ecbplus`

- Pair ID: `3_1ecbplus::e1::e2`
- Source trigger reconstructed from spans: `Pulls On`
- Source trigger manifest field: `Pulls On`
- Source trigger normalized from span: `Pulls Gun On`
- Source span/normalized trigger alignment: **MISMATCH**
- Source span/manifest field alignment: **MATCH**
- Target trigger reconstructed from spans: `Handcuffs`
- Target trigger manifest field: `Handcuffs`
- Target trigger normalized from span: `Handcuffs`
- Target span/normalized trigger alignment: **MATCH**
- Target span/manifest field alignment: **MATCH**

### Marked context

```text
http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
```

### Prompt variant `causal`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,

Question: Is there a causal relationship between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Prompt variant `causation`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,
Question: Is there causation between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Prompt variant `causality`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . huffingtonpost . com / 2009 / 11 / 30 / arcade - joseph - comeaux - jr - _ n _ 374452 . html Arcade Joseph Comeaux Jr , Prison Inmate , <source event>Pulls<source event> Gun <source event>On<source event> And <target event>Handcuffs<target event> Guards , Runs Away 11 / 30 / 09 05 : 40 PM ET A convicted sex offender sentenced to life in prison pulled a gun on two guards during a prison transfer Monday and held them hostage temporarily before fleeing on foot in one of the guard's uniforms , authorities said . At the time of the escape , the inmate was in a wheelchair , which he claimed he needed to help move him around , officials said . Comeaux , 49 , took the officers' weapons and handcuffed them together in the back of the vehicle before fleeing on foot at around 9 a . m . , Lyons said . He was serving a life sentence after being convicted in June 1998 of aggravated sexual assault out of Brazos County , located northwest of Houston . Comeaux was given two extra life sentences after being convicted for stabbing his wife and another person in 1999 while she visited him in prison . She survived the attack . Comeaux also injured a man who was visiting another inmate at the time and tried to stop the attack . The escape triggered a lockdown at Lee College and three campuses in the Goose Creek school district , in and around Baytown .
"source event": Pulls On,
"target event": Handcuffs,

Question: Is there causality between Pulls On and Handcuffs ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

## Document 3: `3_3ecbplus`

- Pair ID: `3_3ecbplus::e1::e2`
- Source trigger reconstructed from spans: `Escaped`
- Source trigger manifest field: `Escaped`
- Source trigger normalized from span: `Escaped`
- Source span/normalized trigger alignment: **MATCH**
- Source span/manifest field alignment: **MATCH**
- Target trigger reconstructed from spans: `Armed`
- Target trigger manifest field: `Armed`
- Target trigger normalized from span: `Armed`
- Target span/normalized trigger alignment: **MATCH**
- Target span/manifest field alignment: **MATCH**

### Marked context

```text
http : / / www . nowpublic . com / world / arcade - joseph - comeaux - jr - texas - child - molester - escaped - and - armed Arcade Joseph Comeaux Jr : Texas Child Molester <source event>Escaped<source event> and <target event>Armed<target event> November 30 , 2009 at 02 : 22 pm Texas inmate Arcade Joseph Comeaux Jr . escaped when he was being transported to a prison in Beaumont from Huntsville . Arcade Joseph Comeaux Jr . is a convicted sex offender serving a life sentence . Comeaux escaped with a 12 - gauge shotgun and 2 semiautomatic pistols . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault .
```

### Prompt variant `causal`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . nowpublic . com / world / arcade - joseph - comeaux - jr - texas - child - molester - escaped - and - armed Arcade Joseph Comeaux Jr : Texas Child Molester <source event>Escaped<source event> and <target event>Armed<target event> November 30 , 2009 at 02 : 22 pm Texas inmate Arcade Joseph Comeaux Jr . escaped when he was being transported to a prison in Beaumont from Huntsville . Arcade Joseph Comeaux Jr . is a convicted sex offender serving a life sentence . Comeaux escaped with a 12 - gauge shotgun and 2 semiautomatic pistols . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault .
"source event": Escaped,
"target event": Armed,

Question: Is there a causal relationship between Escaped and Armed ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Prompt variant `causation`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . nowpublic . com / world / arcade - joseph - comeaux - jr - texas - child - molester - escaped - and - armed Arcade Joseph Comeaux Jr : Texas Child Molester <source event>Escaped<source event> and <target event>Armed<target event> November 30 , 2009 at 02 : 22 pm Texas inmate Arcade Joseph Comeaux Jr . escaped when he was being transported to a prison in Beaumont from Huntsville . Arcade Joseph Comeaux Jr . is a convicted sex offender serving a life sentence . Comeaux escaped with a 12 - gauge shotgun and 2 semiautomatic pistols . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault .
"source event": Escaped,
"target event": Armed,
Question: Is there causation between Escaped and Armed ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

### Prompt variant `causality`

**System**

```text

You are an expert at identifying cause-effect relationships between events in a text. Please answer this question based on the context given to you.
```

**User**

```text

"text": http : / / www . nowpublic . com / world / arcade - joseph - comeaux - jr - texas - child - molester - escaped - and - armed Arcade Joseph Comeaux Jr : Texas Child Molester <source event>Escaped<source event> and <target event>Armed<target event> November 30 , 2009 at 02 : 22 pm Texas inmate Arcade Joseph Comeaux Jr . escaped when he was being transported to a prison in Beaumont from Huntsville . Arcade Joseph Comeaux Jr . is a convicted sex offender serving a life sentence . Comeaux escaped with a 12 - gauge shotgun and 2 semiautomatic pistols . He initially was imprisoned on February 1979 on three 10 - year sentences for rape of a child , aggravated rape of a child , and burglary of a building with the intent to commit theft . His supervision was revoked and he returned to prison in May 1984 with a new charge of indecency with a child , given a new 20 year sentence . Between 1991 and 1998 , Comeaux was in and out of prison on parole violations until he finally returned to prison in June 1999 to serve a life sentence for aggravated sexual assault .
"source event": Escaped,
"target event": Armed,

Question: Is there causality between Escaped and Armed ? 

    Your final answer must be the last line of your reply, exactly one of: {"Answer": "Yes"} or {"Answer": "No"}. No text after it.
```

## Audit conclusion

- Span-to-normalized-trigger checks: 2/3 pairs matched both triggers.
- Manifest trigger text matches reconstructed spans: 3/3 pairs.
- `3_1ecbplus` event 1: manifest trigger is `Pulls On`, while token span/normalized trigger is `Pulls Gun On`; Explorer prompts use token spans and the mismatch is preserved as an audit finding.
- This check verifies span/trigger alignment and prompt construction; it does not replace human review of causal interpretation.
- No API call was made.
