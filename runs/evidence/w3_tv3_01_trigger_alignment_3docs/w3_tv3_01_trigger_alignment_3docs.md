# Trigger Alignment Validation — first 3 llm_subset documents

- Documents: 3
- Document IDs: `1_19ecbplus, 3_1ecbplus, 3_3ecbplus`
- Pair records checked: 1423
- Event trigger selections checked: 2846
- Source trigger selection errors: 0
- Target trigger selection errors: 0
- sent_id mismatches: 0
- Span mapping errors: 0
- Total errors: 0

## Trigger selection examples

- `e1`: annotated trigger `Checks Into` | reconstructed `Checks Into` | selected token indices `[2, 3]`
- `e2`: annotated trigger `Rehires` | reconstructed `Rehires` | selected token indices `[8]`
- `e1`: annotated trigger `Checks Into` | reconstructed `Checks Into` | selected token indices `[2, 3]`
- `e1` (discontinuous trigger example): annotated trigger `Pulls On` | reconstructed `Pulls On` | selected token indices `[8, 10]`

## Errors

None.

**Result: PASS**
