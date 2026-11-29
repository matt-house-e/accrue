# Writing prompts for accrue

Read this when the sample answers are off, or before writing a `system_prompt_header`.

## What accrue already sends

You write field specs. Accrue builds the prompt around them, so don't repeat what it already says. For each row the model gets:

- **System message, the same for every row** (which is what lets providers cache it): a role line ("You are a structured data enrichment engine..."), your `system_prompt_header` under a `# Context` heading, a key to the spec fields in use, output rules, and every field spec inside `<field_specifications>`.
- **User message, different per row**: the whole row as JSON inside `<row_data>`, the outputs of `depends_on` steps inside `<prior_results>`, and a one-line reminder of the keys to return.

Three consequences:

- There are no `{column}` placeholders. Refer to columns by name in plain words ("the complaint in `customer_message`").
- One output rule lets the model use what it reliably knows when the row doesn't contain the answer. That suits research and is wrong for extraction. For extraction set `outside_knowledge=False` on the step, which swaps the rule for "use only what you are given". That greatly reduces filling from memory but isn't a guarantee, so check extraction that matters. (On accrue 1.8.0 and earlier the rule read "use your general knowledge" and there was no switch: say "Use only the text in the row" in the header, which OpenAI models follow and Claude and Gemini models often don't.)
- JSON formatting, key names and enum matching are already covered. Spend your words on what the fields mean.

To read the exact prompt, look at `plan.steps[i].system_prompt` after a `plan()`.

## The header: context the model can't guess

`system_prompt_header` is for what is true of the whole job: who the output is for, what the rows are, the definitions and thresholds that several fields share. Keep it identical for every row; anything row-specific belongs in the data.

```python
system_prompt_header="""The rows are support tickets from a UK broadband provider. The tags feed a weekly
report on what customers contact us about, so two people reading the same ticket should pick the same tag.
Use only the ticket text. If a ticket covers two topics, choose the one the customer wants fixed."""
```

Say why a rule exists, as above ("so two people reading the same ticket should pick the same tag"). Current models follow a reason better than a bare rule, and capitals or "IMPORTANT" make them over-apply it. This holds for Claude, GPT and Gemini models alike; there is no need for a different style per provider. Light structure (a short list, or XML-style tags around a block of definitions) helps when the header is long.

`system_prompt=` replaces accrue's generated instructions altogether. Then you must ask for JSON with the field names yourself. It is rarely needed.

## Field prompts

- **Define the edges.** Most disagreement is on boundary cases, so put the rule there: "Enterprise = over 1,000 employees or over $100M revenue. If only one is known, use it."
- **Enums: describe each member when the names alone are ambiguous**, and include one for "none of these" or "not stated".
- **`examples`** show the form you want (`["5 years", "Lifetime frame, 1 year locks"]`). Two or three varied ones are enough; the model copies their style closely.
- **`bad_examples`** rule out a style you have seen go wrong (`["a lot", "large company"]`). Don't list the phrases you want for missing data there.
- **`format`** for dates and codes: `"YYYY-MM-DD"`.
- **Length**: "one sentence, under 25 words". Long free text costs output tokens on every row.
- **Don't ask the model to reason step by step in a field.** Reasoning models already do it before answering, so it is paid for twice. A short `*_reason` field (one sentence) is fine when a person will read it.

## Missing answers

The generated schema requires a value for every field, so "return null" in a prompt does nothing for an enum, number, boolean or date. Use the routes in SKILL.md ("When the answer isn't there"): an enum member, a refusal phrase plus `"default": None` for free text, or a custom `schema=` with `X | None`.

For free text, the phrases accrue recognises and replaces with the `default` are: `unknown`, `n/a`, `not available`, `not specified`, `not applicable`, `unable to determine`, `cannot determine`, `insufficient data`, `not enough information`, `no data`, `no information`, `data not available`, `information not available`, and an empty string. Ask for one of them by name:

```python
"warranty": {
    "prompt": "Warranty as stated, e.g. '5 years'. Write `not specified` if the listing says nothing about it.",
    "examples": ["5 years", "Lifetime frame, 1 year locks"],
    "default": None,
}
```

## Worked examples

Classification:

```python
LLMStep("tag",
    system_prompt_header="Tickets from a UK broadband provider. Use only the ticket text.",
    fields={
        "topic": {
            "prompt": "What the customer wants dealt with. If two apply, the one they want fixed.",
            "enum": ["Billing", "Connection fault", "Engineer visit", "Cancellation", "Account access", "Other"],
        },
        "urgency": {
            "prompt": "High = no service, a repeat contact about the same problem, or a threat to leave. "
                      "Low = a question or a thank-you. Medium = everything else.",
            "enum": ["High", "Medium", "Low"],
        },
    },
    model="gpt-6-luna",
)
```

Scoring with a reason:

```python
LLMStep("qualify",
    system_prompt_header="We sell fleet-management software to logistics and freight firms running 50 or more vehicles.",
    fields={
        "icp_fit": {
            "prompt": "Strong = logistics or freight operator likely to run 50+ vehicles. "
                      "Possible = runs vehicles but size or sector is unclear. Weak = anything else. "
                      "Unknown = the name and domain say nothing about what the company does.",
            "enum": ["Strong", "Possible", "Weak", "Unknown"],
        },
        "icp_reason": "One sentence naming the evidence for the rating.",
    },
    model="gpt-6-luna",
)
```

## When answers are wrong

| What you see | Likely cause | Fix |
|--------------|--------------|-----|
| One enum value on nearly every row | Members overlap, or the rule is missing | Define each member; add boundary cases |
| Plausible values where the data has none | No way to say "not stated" | Add the missing-answer route for that field type |
| Facts that aren't in the row | The model is filling gaps from memory | `outside_knowledge=False` on the step; not a guarantee, so check extraction that matters |
| The same input tagged differently across runs | The case is ambiguous | Tighten the rule, or vote with `merge_runs` |
| Later fields ignored or sloppy | Too many unrelated fields in one step | Split into steps by concern |
| Rows failing with a "truncated at max_tokens" error | Reasoning used the budget | Raise `max_tokens`, lower effort (providers.md) |
