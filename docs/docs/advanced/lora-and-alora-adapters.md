---
title: "LoRA and aLoRA adapters"
description: "Train lightweight adapters on your own labeled data and use them as requirement validators in Mellea programs."
# diataxis: how-to
---

Off-the-shelf language models sometimes fail on domain-specific tasks — particularly
requirement validation over proprietary terminology or specialized classification
schemes not well-represented in general training data. Mellea lets you train a
[LoRA](https://arxiv.org/abs/2106.09685) or
[aLoRA](https://github.com/IBM/activated-lora) adapter on your own labeled dataset
and use it as a requirement validator in any Mellea program.

**Prerequisites:** `pip install "mellea[cli,hf]"`. Training requires a GPU or
Apple Silicon Mac with sufficient VRAM for the chosen base model. Uploading requires a
Hugging Face account.

> **Backend note:** Custom-trained adapters can only be loaded directly into
> `LocalHFBackend`. Ollama can use a custom adapter bundled into a model with a
> Modelfile `ADAPTER` line, but Mellea does not discover custom Ollama adapter
> functions from `adapter_models` alone. Register a composed adapter with its
> `io.yaml` explicitly, then map its name to the bundled model tag. See
> [Adapter functions](./intrinsics.md) for the supported catalogue-adapter
> workflow.
>
> Granite Switch models ship with pre-trained adapter functions embedded in the
> model weights. Use them through `OpenAIBackend` with a served checkpoint, or
> through `LocalHFBackend` with a local checkpoint and
> `load_embedded_adapters=True`. See [Adapter functions](./intrinsics.md) for details.

## LoRA vs aLoRA

Both adapter types fine-tune a base model on your data. The difference is inference cost:

| | LoRA | aLoRA |
| --- | --- | --- |
| Inference overhead | Processes full context each call | Activated at a single token — minimal overhead |
| Best for | General fine-tuning | Fast inner-loop checks, requirement validation |
| Training time | Similar | Similar |

For requirement validation in Mellea (short binary checks inside a generation loop),
aLoRA is the better choice. Use `--adapter lora` if you need a more general fine-tune
and can absorb the inference cost.

## Data format

Training data is a `.jsonl` file with one JSON object per line. Each object must have:

- `item` — the input text to classify
- `label` — the string classification label

```json
{"item": "Observed black soot on intake. Seal seems compromised under thermal load.", "label": "piston_rings"}
{"item": "Rotor misalignment caused torsion on connecting rod. High vibration at 3100 RPM.", "label": "connecting_rod"}
{"item": "Combustion misfire traced to a cracked mini-carburetor flange.", "label": "mini_carburetor"}
{"item": "Stembolt makes a whistling sound and does not complete the sealing process.", "label": "no_failure"}
```

Labels can be any strings. The adapter learns to predict the label from the item text.

### Training prompt

`m alora train` turns each row into one training example by joining the `item`, a fixed
`Requirement:` line, and the invocation prompt, and then appending the `label`:

```text
{item}
Requirement: <|end_of_text|>
{invocation_prompt}{label}
```

During training, the `label` is the correct answer that follows the invocation prompt,
and the model learns to predict it. At inference there is no label: the model generates
one after the invocation prompt. The loss is computed only on what follows the
invocation prompt, so the invocation prompt marks the boundary between the input the
model reads and the answer it learns. The `Requirement:` line and the
`<|end_of_text|>` token are fixed in `m alora train` and cannot be changed with
`--promptfile`.

For example, with the default invocation prompt, this row of the data file:

```json
{"item": "Combustion misfire traced to a cracked mini-carburetor flange.", "label": "mini_carburetor"}
```

becomes this training example:

```text
Combustion misfire traced to a cracked mini-carburetor flange.
Requirement: <|end_of_text|>
<|start_of_role|>check_requirement<|end_of_role|>mini_carburetor
```

The model reads everything up to and including the invocation prompt as context. Only
`mini_carburetor` counts toward the loss. The invocation prompt is not part of the data
file: `m alora train` adds the same one to every row.

The default invocation prompt is `<|start_of_role|>check_requirement<|end_of_role|>`.
At inference time the same prompt has to be present again: see
[How training maps to `io.yaml`](#how-training-maps-to-ioyaml).

## Train an adapter

```bash
m alora train data.jsonl \
  --basemodel ibm-granite/granite-3.2-8b-instruct \
  --outfile ./checkpoints/my_adapter \
  --adapter alora \
  --epochs 6 \
  --learning-rate 6e-6 \
  --batch-size 2 \
  --max-length 1024 \
  --grad-accum 4
```

The trained adapter weights are saved to `./checkpoints/my_adapter/`.

### Parameters

| Flag | Type | Default | Description |
| ---- | ---- | ------- | ----------- |
| `datafile` | `str` | required | Path to `.jsonl` training file |
| `--basemodel` | `str` | required | Hugging Face model ID or local path |
| `--outfile` | `str` | required | Directory to save adapter weights |
| `--adapter` | `str` | `alora` | Adapter type: `alora` or `lora` |
| `--device` | `str` | `auto` | Device: `auto`, `cpu`, `cuda`, or `mps` |
| `--epochs` | `int` | `6` | Number of training epochs |
| `--learning-rate` | `float` | `6e-6` | Learning rate |
| `--batch-size` | `int` | `2` | Per-device batch size |
| `--max-length` | `int` | `1024` | Max tokenized sequence length |
| `--grad-accum` | `int` | `4` | Gradient accumulation steps |
| `--promptfile` | `str` | None | JSON file overriding the invocation prompt |

You can use the default invocation prompt for any adapter, because what the adapter
learns comes from your `item` and `label` pairs, not from the invocation prompt.
Provide `--promptfile` only if you need a different invocation prompt, for example to
match an existing adapter's invocation sequence, or because the default already appears
in your data or prompts. The file must contain `{"invocation_prompt": "..."}`.
`m alora train` does not validate it: it passes your string to the underlying training
and aLoRA libraries as is. A custom invocation prompt should follow these guidelines:

- **It comes last.** It sits directly before the label, after the item and the fixed
  `Requirement:` line. Nothing follows it except the label.
- **It is found by its token ids.** Training tokenizes the invocation prompt on its own
  and searches each example for those exact token ids. An example where they are not
  found is left out of the loss, with a warning, so check that no such warning appears
  during training. Plain text or whitespace at either end can merge with adjacent text,
  such as a leading newline with the previous newline or the final characters with the
  start of the label, so the ids differ inside the example. Special tokens at both ends,
  as in the default, avoid this. The prompt must not contain the tokenizer's
  end-of-sequence token (`<|end_of_text|>` for Granite), because training masks that
  token before searching. An item long enough for `--max-length` to cut off the prompt
  is also left out.
- **It is unique.** Training and activation both use the last match, so a copy inside an
  `item` does not move them, but a copy later in the prompt does. If you set
  `invocation_text` in your `io.yaml` to the invocation prompt, a copy inside the item
  also makes the rewriter raise, because that check requires exactly one occurrence.
- **For an aLoRA, it is used again at inference.** The adapter activates only when the
  same token sequence appears in the prompt, so the same string has to go into
  `instruction` in your `io.yaml`.

To check a custom invocation prompt before a training job, run this example script on your
longest row, with the tokenizer of your `--basemodel`. It prints `True`, then `True True`,
when the prompt is safe:

```python
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("ibm-granite/granite-4.1-3b")  # your --basemodel
invocation = "<|start_of_role|>check_requirement<|end_of_role|>"  # your invocation prompt
item, label = "Combustion misfire traced to a cracked mini-carburetor flange.", "mini_carburetor"

inv = tok.encode(invocation, add_special_tokens=False)
ids = tok(f"{item}\nRequirement: <|end_of_text|>\n{invocation}{label}{tok.eos_token}").input_ids
print(any(ids[i : i + len(inv)] == inv for i in range(len(ids))))  # must be True
print(tok.eos_token_id not in inv, len(ids) <= 1024)  # both must be True
```

This checks tokenization and length only, against the default `--max-length` of 1024
(use your own value if you changed it). It does not run the trainer, so a warning during
training is still the final word.

## How training maps to `io.yaml`

Whatever you train with has to be reproduced at inference time, because an aLoRA only
activates once its invocation token sequence appears in the prompt (see
[aLoRA activation is not guaranteed by loading](#alora-activation-is-not-guaranteed-by-loading)).
The `io.yaml` you pass to `m alora upload --intrinsic --io-yaml` is how a custom adapter
describes that to Mellea:

| Training-time choice | `io.yaml` counterpart |
| -------------------- | --------------------- |
| Shape of the `label` (for example, a JSON document) | `response_format`: a JSON Schema for the same shape. |
| Invocation prompt | `instruction`: when present, the rewriter appends it as a final user message. It must produce the invocation token sequence the adapter was trained with. |
| Generation settings (for example, a longer answer than a score) | `parameters`, such as `max_completion_tokens`. |
| Base model the adapter was trained on | `model`: a model name, or `null` to use whatever the request carries. |
| Where the invocation prompt must appear | `invocation_text` (optional): a marker string. When set, the rewriter checks that it occurs exactly once across the final messages and raises otherwise, which catches a duplicated or missing invocation prompt before generation. |

`m alora train` only learns from the `item` and `label` fields of your training data, so
the rows above are the `io.yaml` keys that correspond to a training choice. `io.yaml` has
other keys, such as `transformations` (post-processing of the output), `system_prompt`,
`sentence_boundaries` and `docs_as_message` (input formatting). They shape how requests
and responses are handled, not what the adapter learned, and they only need to agree with
training if you trained on an input layout that uses them. `model`, `response_format`
and `transformations` must be present in every `io.yaml`; set `transformations: null` if
you do not post-process the output.

The invocation prompt you trained with reaches the model at inference time only through
`instruction`. Mellea does not add it for you, and neither does the chat template. If
`instruction` is omitted, nothing is appended and the invocation sequence is absent from
the prompt, so the aLoRA never activates. On `LocalHFBackend`, Mellea raises
`AloraActivationError` rather than silently running the base model; other deployments
are not covered by that check (see the section linked above).

Activation needs the invocation sequence to appear, so `instruction` must contain it.
`instruction` cannot reproduce the training prompt exactly, though: `m alora train`
trains on raw text with the label directly after the invocation prompt, while the
rewriter sends `instruction` as a user message, so the chat template wraps it in a user
turn and adds the assistant header after it. Keep the text around the invocation prompt
as close to training as you can. The default invocation prompt of `m alora train`,
`<|start_of_role|>check_requirement<|end_of_role|>`, and the `<|end_of_text|>` below are
Granite chat-template special tokens. An adapter trained with `--promptfile`, or a
published one, has its own invocation text, so use the one yours was trained with.

Training rows are the item text, then `Requirement: <|end_of_text|>`, then the
invocation prompt. An `instruction` that stays close to that:

```yaml
instruction: |-
  {item}
  Requirement: <|end_of_text|>
  <|start_of_role|>check_requirement<|end_of_role|>
```

`{item}` is a placeholder that Mellea fills from the `Intrinsic`'s `intrinsic_kwargs`,
for example `Intrinsic("my-adapter", intrinsic_kwargs={"item": text})`. Without an
`item` keyword argument the rewriter raises `ValueError`. If the same text is also the
last message in the context, it appears in the prompt twice.

The [published `requirement-check` aLoRA](https://huggingface.co/ibm-granite/granitelib-core-r1.0/blob/main/requirement-check/granite-4.1-3b/alora/io.yaml)
follows the same rule with a different, plain-text invocation sequence: its
`instruction` begins `<requirements> {requirement}`, followed by the task description
it was trained with.

## Upload to Hugging Face

```bash
hf auth login  # one-time setup (or set HF_TOKEN)

m alora upload ./checkpoints/my_adapter \
  --name your-org/my-adapter
```

This creates the Hugging Face repository if it does not exist and uploads the adapter
weights. Requires `HF_TOKEN` set or a prior `hf auth login`.

> **Warning:** Before uploading to a public repository, review whether your training
> data includes proprietary, confidential, or personal information. Language models can
> memorize details from small domain-specific datasets.

A plain upload cannot be loaded as a Mellea adapter function: `LocalFileBinding` looks
for weights under `<name>/<base-model>/<lora|alora>/`, not the repository root. If you
intend to use the adapter as a Mellea adapter function (so that it can be loaded by
model ID rather than local path), pass `--intrinsic` and provide an `io.yaml` file:

```bash
m alora upload ./checkpoints/my_adapter \
  --name your-org/my-adapter \
  --intrinsic \
  --io-yaml ./io.yaml
```

## Use the adapter in Mellea

Load the trained adapter into a `LocalHFBackend` by composing an `Adapter`
directly — `LocalFileBinding` accepts an arbitrary `repo_id`, so a locally
trained, non-catalog adapter does not need a dedicated shim class.

```python
from mellea.backends.huggingface import LocalHFBackend
from mellea.backends.adapters import (
    Adapter,
    Identity,
    LocalFileBinding,
    get_io_contract,
)
from mellea.backends.adapters.catalog import AdapterType
from mellea.stdlib.context import ChatContext
from mellea import MelleaSession
from mellea.stdlib.requirements import ALoraRequirement

backend = LocalHFBackend(model_id="ibm-granite/granite-3.2-8b-instruct")

adapter = Adapter(
    identity=Identity(name="custom-failure-check", adapter_type="alora"),
    # get_io_contract falls back to a permissive dict contract for names
    # outside the built-in catalog, so this works for a custom adapter too.
    io_contract=get_io_contract("custom-failure-check"),
    weights=LocalFileBinding(
        name="custom-failure-check",
        adapter_type=AdapterType.ALORA,
        repo_id="your-org/my-adapter",  # HF repo ID or local checkpoint path
        revision="main",  # a custom adapter has no catalog entry to resolve this from
    ),
)
backend.add_adapter(adapter)  # downloads and loads the weights

m = MelleaSession(backend, ctx=ChatContext())

failure_check = ALoraRequirement(
    "The failure mode must not be 'no_failure'.",
    intrinsic_name="custom-failure-check",
)
result = m.instruct(
    "Write a triage summary based on this technician note: {{note}}",
    user_variables={"note": "High vibration at 3100 RPM, connecting rod suspected."},
    requirements=[failure_check],
)
print(str(result))
# Output will vary — LLM responses depend on model and temperature.
```

`ALoraRequirement` routes validation through the adapter with the matching
`intrinsic_name`. Call `backend.add_adapter(adapter)` before the requirement
runs — it registers the custom name so `ALoraRequirement` can resolve it. The
adapter runs at the `check_requirement` prompt position. Its `io.yaml` must
transform the output into the `{"requirement_check": {"score": <float>}}`
response schema; label-only adapter output is not compatible with
`ALoraRequirement`.

## How automatic routing works

Any adapter-function call (`core.requirement_check`, `rag.*`, …) resolves and registers
an adapter for its capability implicitly; you do not have to call
`backend.add_adapter()` yourself. Once a `requirement-check` adapter is registered,
whether explicitly or by an earlier adapter-function call, Mellea automatically routes
`req()` validation calls through it rather than falling back to LLM-as-a-judge.

On a Granite 4.1 model that adapter can be an aLoRA. Which path a `validate()` call takes
therefore depends on the model, and on whether an adapter-function call registered one
earlier in the session. To keep LLM-as-a-judge regardless, set
`backend.default_to_constraint_checking_alora = False` (exception 1 below).

The rule is: use the most specific available method. In practice this means the aLoRA
adapter is preferred whenever one is loaded, with three exceptions:

1. `backend.default_to_constraint_checking_alora` is set to `False` — the adapter
   is loaded but routing is suppressed for the entire backend instance.
2. The requirement uses the `LLMaJRequirement` subtype explicitly — the caller is
   asking for LLM-as-a-judge regardless of what adapters are loaded.
3. The adapter is unavailable (a plain `Requirement` only) — Mellea falls back
   to LLM-as-a-judge automatically. This covers the adapter not being registered
   at all, and an aLoRA that is registered but proven unable to activate for this prompt
   (see [aLoRA activation is not guaranteed by
   loading](#alora-activation-is-not-guaranteed-by-loading)).

If the adapter runs but its output fails schema validation, `validate()` does not
fall back. Instead it surfaces the schema error on `ValidationResult.error` and
fails the check closed (`bool(result)` is `False`), so callers can tell an
unparsable adapter response apart from an ordinary "requirement not met".

The automatic routing matches only an aLoRA. A [prompt fallback](intrinsics.md#prompt-fallback)
registers a `"prompt"` binding, which the routing skips: intrinsic helpers run the prompt,
and `Requirement.validate()` falls back to LLM-as-a-judge. To route validation through
the prompt, register it first with
`backend.resolve_adapter("requirement-check", adapter_types=(AdapterType.PROMPT,))`,
then use an explicit `ALoraRequirement("…")`.

If you want to force the adapter path even when using `generate_from_context`
directly (bypassing the normal `validate()` call), use `ALoraRequirement` from
`mellea.stdlib.requirements` — this bypasses `default_to_constraint_checking_alora`,
but requires a matching adapter to be registered and usable. If the adapter is not
found or cannot activate, Mellea raises `ValueError` rather than falling back. Use a
plain `Requirement` if you want the automatic LLMaJ fallback.

### What the adapter sees

The `requirement-check` adapter judges the last assistant turn of the conversation it is
given, so the routing above only produces useful verdicts if that conversation actually
reaches it. Mellea builds the adapter's message list from the validation context's
`view_for_generation()`, and validation runs over the post-generation context — the same
conversation the model generated into, with the generated output last.

That only works on a context that renders history, which the default session does not
provide: `start_session()` returns a session backed by `SimpleContext`, which retains
`last_output()` but whose `view_for_generation()` is always empty by design. An
adapter-backed requirement has no conversation to judge there, so an explicit
`ALoraRequirement` raises `ValueError` and a plain `Requirement` logs a warning and falls
back to LLM-as-a-judge. Ask for a chat context explicitly:

```python
import mellea

# Adapter-backed requirements need a context that renders the assistant turn.
m = mellea.start_session(context_type="chat")
```

See [What the validator sees](../concepts/requirements-system.md#what-the-validator-sees).

### aLoRA activation is not guaranteed by loading

An aLoRA only takes effect from the point its declared invocation token sequence appears
in the assembled prompt. If that sequence is absent, PEFT switches the adapter off
silently: generation still runs, still returns a well-formed score, and
`list_adapters()`/`active_adapters()` still show the adapter as loaded, but the base
model produced the output, not the adapter. Mellea checks for this, before any model
call runs, for an aLoRA registered as a composed `Adapter` (`LocalFile/PEFT` reality,
e.g. `LocalHFBackend`), and raises `AloraActivationError` (logging a warning the first
time, naming the capability, the base model, and the decoded invocation sequence)
rather than letting a fabricated result reach a caller.

The check applies to an aLoRA on the `LocalFile/PEFT` path (e.g. `LocalHFBackend`),
whether it was resolved automatically by an adapter-function call or registered directly
with `add_adapter()`. It does not apply to a LoRA (which has no invocation sequence to be
absent), nor to server-mediated or embedded deployments, which activate outside Mellea.

- **A composed `Adapter` you registered yourself** with an aLoRA `LocalFileBinding`
  (`add_adapter()` directly, bypassing `resolve_adapter()`'s default).
- **Automatic `Requirement` routing** once such an aLoRA is registered under the
  matching name -- routing itself does not register one. For a plain `Requirement`
  (auto-rerouted as an optimisation), the check being caught falls back to
  LLM-as-a-judge, logging a warning. For an explicit `ALoraRequirement`, it raises
  `ValueError` (chained from the `AloraActivationError`) instead -- consistent with
  how a missing adapter is handled, and for the same reason: a yes/no LLMaJ answer
  cannot be parsed by the adapter's JSON `output_to_bool`.

A direct adapter-function call reaching this check has no fallback layer below it and
lets `AloraActivationError` propagate, so the caller sees a clear error instead of a
silently wrong score -- but today that only happens on one of the two paths above,
not on an unmodified default installation calling `core.check_certainty(...)` or
similar. Server-mediated and embedded adapter deployments activate outside Mellea and
are not covered by this check at all.

## Disable adapter validation

To run without adapter validation (for benchmarking or debugging):

```python
backend.default_to_constraint_checking_alora = False
```

Set it back to `True` to re-enable. This flag is per-backend instance and does not
affect other sessions.

**See also:** [Adapter functions](./intrinsics.md) |
[The Requirements System](../concepts/requirements-system.md) |
[Write Custom Verifiers](../how-to/write-custom-verifiers.md) |
[CLI Reference](../reference/cli.md)
