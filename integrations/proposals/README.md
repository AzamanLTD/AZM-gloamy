# Restaurant proposal validator

This directory contains a strict, standalone validator for proposals produced by an untrusted source, such as a language model. It uses only the Python standard library (3.10 or later) and is not connected to any other part of this repository.

It accepts two kinds of proposal: search text for a menu lookup, and a draft of counted stock. Its only output is an immutable typed value or a rejection. It performs no lookup, stock change, file access or network request.

## Usage

```python
from proposals.proposal_validator import MenuLookup, ProposalRejected, parse_proposal

try:
    proposal = parse_proposal(raw_text)
except ProposalRejected as error:
    print(error.code.value, error.path)  # contains no proposal text
else:
    if isinstance(proposal, MenuLookup):
        print(proposal.query)
    else:
        for line in proposal.lines:
            print(line.item_name, line.count, line.unit.value)
```

Pass the original `str` or `bytes`. A decoded object is refused because decoding can silently discard duplicate keys.

## Accepted proposals

```json
{"version": 1, "kind": "menu_lookup", "query": "jollof rice"}
```

```json
{
  "version": 1,
  "kind": "stock_count_draft",
  "lines": [
    {"item_name": "Rice", "count_basis": "absolute", "count": "12.5", "unit": "kg"}
  ]
}
```

- Every field shown is required, and no other field is allowed.
- `count` is an unsigned decimal string below one million, with at most three decimal places. It is the total on hand, not a change. Zero is a valid count; an unknown count must be left out by omitting the line.
- `unit` is one of `piece`, `portion`, `bottle`, `can`, `pack`, `bag`, `carton`, `crate`, `kg`, `g`, `l` or `ml`. Only the last four accept fractions.
- Names use Latin letters, digits and limited punctuation, up to 80 characters and six digits.
- A draft has 1 to 50 lines and names each item once. One invalid line rejects the whole draft.
- Input is limited to 16 KiB and is never repaired.

## Trust boundary

A successful result means that the proposal is **well formed**. It does not mean that it is true, authorised or confirmed.

The format has no field for a price, permission, destination, identifier, confirmation or payment, so a proposal cannot supply one as structured data. The calling application remains responsible for the following:

1. Take the restaurant and the user's permissions from its own authenticated session.
2. Resolve each name against its own records, and ask a person when there is no single match.
3. Read prices from its own records.
4. Show a stock draft to an authorised person beside the current count, and obtain confirmation through its own interface before any write.
5. Treat text as untrusted after validation: use parameterised queries, escape it on display, and never use it as an instruction, command or address.

Text checks block web addresses, markup, control characters, common currency words and long numbers. They are an extra safeguard, not proof of meaning. A name such as "Rice 50" or "approved by manager" can still pass and must carry no authority. Likewise, `count_basis` records what the source claims; only a person can confirm that a count was taken.

The result classes do not validate when constructed directly. Only values returned by `parse_proposal` have been checked.

## Tests

From the repository root:

```sh
python -I -B -m unittest discover -s integrations/proposals -t integrations
```

## Optional local menu suggestions

The separate local_menu module ranks the current published dish names on CPU. Build a LocalMenu for one menu revision, pass raw menu_lookup JSON to suggest, and discard the index on any change of restaurant, branch or menu. Results are up to three positions in the original sequence. They are unverified suggestions. Never infer ingredients, allergy safety, price or availability, and never automatically order a result. The English filter for common restrictions is deliberately conservative and incomplete.

The optional test uses onnxruntime 1.32.0, tokenizers 1.0.0 and numpy 2.5.5. Set MENU_MODEL_DIR to a local directory with the pinned all-MiniLM-L6-v2 quantized model as model.onnx and its tokenizer.json, then run the same unittest command. Both byte streams must match the sizes and hashes in local_menu.py. No weights are distributed here. The adapter does not download files. A missing or rejected pack should leave ordinary menu search available. The experimental similarity cutoff is not a quality guarantee.
