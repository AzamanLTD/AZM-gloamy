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

The separate local_menu module ranks the current published dish names on CPU. Build a LocalMenu for one menu revision, pass raw menu_lookup JSON to suggest, and discard the index on any change of restaurant, branch or menu. Results are up to three positions in the original sequence. They are unverified suggestions. Never infer ingredients, allergy safety, price or availability, and never automatically order a result.

For devices without the optional model, construct `BasicMenu(dish_names)` from the same local_menu module. Both implementations accept `suggest(raw, available=positions)` and enforce the same restrictions and ambiguity limits. BasicMenu puts exact matches first and keeps published order within each group. It requires only the standard library. Rebuild it whenever the menu changes. A missing availability set means that stock is unknown.

The rules in menu_match.py decide which dishes qualify; the model only orders them. An empty result means "show ordinary menu search", not "the restaurant does not have it".

- Every word of the request must be in the dish name, apart from connecting words and common openings such as "can I get". Plurals, accents and apostrophes are folded. In words of five letters or more, one missing, doubled or swapped letter is accepted if it points to one word on the menu. No synonym or similar dish is offered.
- An exact name comes first. If more than three dishes match, only an exact name is returned; otherwise the request is too vague and the result is empty.
- Requests that mention an allergy, diet, exclusion or health claim are declined, even if a dish name contains the same words. A dish whose name rules something out, such as "Burger without cheese", is never suggested, because a request for "cheese burger" would match it. Reduced claims such as "low carb", "lower-carbohydrate", "low in carbs" and "half sugar" are treated in the same way, in names and in requests.
- Pass `available`, the positions that can be ordered now, to `suggest` to leave out the others. A dish named exactly but unavailable is not replaced by a similar one. Without it, the result says nothing about stock.

The choice between the two implementations and the strict rules have costs:

- BasicMenu needs no download, native library or model memory, and gives the same answer for the same menu, request and stock. It cannot judge which of several wider matches fits best; it lists them in published order. The model does not find more dishes, so installing it only changes that order.
- The rules prefer no suggestion to a wrong one. "Low carb lasagne" is not suggested even to someone who asks for it by name, and a name such as "Half salt and pepper chicken" is left out because "half salt" reads as a reduced claim. Ordinary menu search must still show these dishes.
- One-word or unusual claims such as "diet", "decaf", "nondairy", "unsweetened" and "carb conscious" are not recognised. Such a dish can still be suggested by name, which says nothing about whether the claim is true.

The word lists are English and incomplete. A result never means that a dish suits an allergy or diet: "peanut stew" finds a dish by name, and a dish without "peanut" in its name can still contain it. If the original request was rephrased before it reached this module, a restriction may already be lost, so the caller must check the original wording.

The optional test uses onnxruntime 1.32.0, tokenizers 1.0.0 and numpy 2.5.5. Set MENU_MODEL_DIR to a local directory with the pinned all-MiniLM-L6-v2 quantized model as model.onnx and its tokenizer.json, then run the same unittest command. Both byte streams must match the sizes and hashes in local_menu.py. No weights are distributed here. The adapter does not download files. If the pack is missing or rejected, use BasicMenu.

## Offline model pack

The separate model_pack module keeps the pack used by local_menu in a folder that the application manages. It uses only the Python standard library, makes no network request and runs nothing from the pack.

```python
from pathlib import Path

from proposals.local_menu import BasicMenu
from proposals.model_pack import install_pack, open_menu, remove_packs

store = Path("application-data/menu-packs")
install_pack(Path("local-folder-with-the-pack"), store)  # raises if unusable

# None means that no intact pack is installed. BasicMenu needs none.
menu = open_menu(store, dish_names) or BasicMenu(dish_names)

remove_packs(store)
```

- **Install** reads both files, checks them against the sizes and hashes in local_menu.py, and only then touches the store. It writes the checked bytes to a temporary folder, checks the copy and renames it into place. Any other file in the source folder is ignored. A failed install raises `ValueError` or `OSError`.
- **Open** reads and checks both files under one lock, releases it, and only then parses the checked bytes and encodes the menu. A removal or repair on another thread or process happens entirely before or after the read, and never waits for the model. `open_menu` returns `None` if no intact pack is installed, and raises `ValueError` for an invalid list of dish names.
- **Update** means running a release of this code that pins a different pack and installing that pack. Each pack has its own folder, so a rejected or interrupted update leaves the previous one intact, and returning to the previous release finds its pack again. The new release cannot use the old pack; until its own pack is installed, `installed_pack` and `open_menu` return `None`.
- **Repair** is an ordinary install over a damaged pack. The damaged folder is replaced only after a verified copy is ready.
- **Remove** deletes all managed packs and temporary folders, and keeps the store folder, its lock file and everything else in it. It can be repeated. If a managed folder is a link or contains an unexpected file, it raises `ValueError` before deleting anything, so that a person can look.
- **Overlap** is safe between threads and processes on one machine. Each function holds an exclusive lock on `menu-pack.lock` in the store while it uses the pack files, so a check never sees a half-finished change and no call deletes the temporary folder of a running install. A call waits up to 30 seconds and then raises `TimeoutError`, which is an `OSError`, without changing any pack. If the lock cannot be taken for another reason, the call also fails; nothing runs unlocked. The operating system releases the lock when its holder exits or is killed, so there is no stale lock to clear.

If `open_menu` raises an exception, record it and use `BasicMenu(dish_names)`. An invalid list of dish names raises `ValueError` there too; then leave only ordinary menu search available. No function switches to BasicMenu by itself, so a broken pack is not hidden from the application. A failed install or removal does not affect BasicMenu.

### Limitations

- A pack cannot be changed without changing the code. This is deliberate: a hash supplied beside a file detects damage but does not show who made it.
- Hashes show that the files are the expected ones. They do not show that the model gives good suggestions, or that the native libraries that read it are free of faults.
- Do not delete `menu-pack.lock` while the application runs. On Linux and macOS a running call and a new one could then lock different files. The lock binds only code that uses it: an earlier release of this module or another program ignores it.
- The store must be on a local disk that supports file locks. Network and synchronised folders are untested and may not exclude other machines.
- `installed_pack` and `open_menu` also need write access to the store, to open the lock file. The file is private to the account that created it, so accounts cannot share a store on Linux or macOS.
- `installed_pack` reports the state at one moment; use it for a status display, not to load a menu. A removal can run between it and `LocalMenu(folder, ...)`, which takes no lock. `LocalMenu` then raises an error, because it checks the files itself, and on Windows its reading can make a removal or repair fail. `open_menu` has neither problem.
- `open_menu` can return a menu whose pack was removed while it was loading. Removal frees disk space; it does not withdraw a menu from memory. If removal means that suggestions are switched off, the application must also discard its menus.
- `open_menu` reads and hashes about 23 MB while it holds the lock, on every call. Keep the menu it returns instead of opening it for every search.
- `open_menu` also passes on errors from the model libraries, including `ImportError` if one is not installed. The pack stays installed, so opening it again is likely to fail in the same way.
- The calls block, and waiting calls are not served in order. In a user interface, make them from a background thread. A process forked during a call can keep the lock if its parent is killed; other calls then time out until it exits.
- Old packs stay until `remove_packs` is called, at about 23 MB each. An update therefore needs room for both packs, and an install holds one pack in memory.
- A process killed during installation can leave a temporary folder. The next install or removal deletes it. If it is killed at the moment of a repair, the damaged pack may be gone and must be installed again.
- After a power failure a new pack may be missing or incomplete, depending on the disk. It is then reported as not installed.
- The store must be a folder that only the application can write to. The checks for links prevent accidents, not an attacker who can change the store during a removal. Deletion is ordinary, not secure erasure.
- Removal recognises only the file names pinned by the running release. If a later release renames a file, remove the old pack before updating.
- A menu that is already loaded keeps working from memory after its pack is removed.
