---
title: "Process Long Documents"
description: "Run a model call over many chunks and combine the results with map_items and tree_combine_items."
sidebar_label: "Process long documents"
# diataxis: how-to
---

**Prerequisites:** [Quick Start](../getting-started/quickstart.md) complete,
`pip install mellea`, Ollama running locally with `granite4.2:3b`.

Some inputs do not fit in one prompt: a long report, a folder of contracts, a
thousand support tickets. The usual answer is the same shape every time. Split the
input into items, make one model call per item, then combine the results.

`mellea.stdlib.mapreduce` provides that shape. You write a **step**, an async
function that makes one model call. The library runs it over your items and handles
order, concurrency, early stopping and grouping. It never reads your items or
outputs.

| Operation | Function | Runs | Use it for |
| --------- | -------- | ---- | ---------- |
| Map | `map_items` | Concurrently, results in input order | One answer per item: summaries, labels, extractions |
| Tree reduce | `tree_combine_items` | Concurrently, level by level | Combining more results than fit in one prompt |

The API is async only. To call it from sync code, see
[Call from sync code](#call-from-sync-code). The functions are also importable from
`mellea.stdlib`. A complete, runnable version of this page is in
[`docs/examples/mapreduce/process_long_document.py`](https://github.com/generative-computing/mellea/blob/main/docs/examples/mapreduce/process_long_document.py).

## Write a step

A step is an `async def` function. It takes an item, a context and a backend, and
returns `(output, context)`. It is usually a thin wrapper around `ainstruct`:

```python
# Requires: mellea
# Returns: tuple[str, Context]
from mellea.core import Backend, Context
from mellea.stdlib import functional as mfuncs


async def summarize(chunk: str, ctx: Context, backend: Backend) -> tuple[str, Context]:
    result, new_ctx = await mfuncs.ainstruct(
        "Summarize the following text in one sentence: {{chunk}}",
        ctx,
        backend,
        user_variables={"chunk": chunk},
    )
    return str(result), new_ctx
```

The step contract is not visible from the signatures alone:

- **Return a finished value.** `ainstruct` waits for the finished value with its
  default strategy. It does not wait with `strategy=None` unless you also pass
  `await_result=True`, and `aact` does not wait by default, so pass
  `await_result=True` or a strategy. A step that returns a model result that is
  still running raises a `TypeError`, because the concurrency limit cannot hold a
  request that keeps running after the step returns. Calling `str()` on a result
  that is still running does not wait for it: it returns `""`, and the check cannot
  catch that.
- **Return `(output, context)` even though the context is dropped.** Map and reduce
  discard the context a step returns. Every step starts from the context you pass
  in (see [Context and conversation history](#context-and-conversation-history)).
- **Do not change shared state.** Steps may run at the same time. Take inputs as
  arguments and give results as return values.
- **Handle your own errors.** One exception ends the whole run
  (see [Handle errors per item](#handle-errors-per-item)).
- **Expect a context warning with a `ChatContext`.** With any context other than
  `SimpleContext`, Mellea logs a "stale contexts" warning on every step call. Here
  it is a false alarm, because every step branches from the same context. `aact`
  turns it off with `silence_context_type_warning=True`. `ainstruct` has no such
  option, so pass `SimpleContext()` when the steps don't need the history (see
  [Context and conversation history](#context-and-conversation-history)), or call
  `aact` with an `Instruction` instead.

## Split a document into items

`mellea.core.chunking` has strategies for splitting text: `ParagraphChunking`,
`SentenceChunking` and `WordChunking`. For a whole document, call both `split` and
`flush`:

```python
# Requires: mellea
# Returns: list[str]
from mellea.core.chunking import ParagraphChunking

splitter = ParagraphChunking()
chunks = splitter.split(document) + splitter.flush(document)
```

`split` holds back the last fragment, because it may not be finished. `flush`
returns only that fragment. Using `split` alone drops the end of your document.

## Map, then reduce

`map_items` calls your step on every item. It is lazy: nothing runs until you
iterate. At most `concurrency` calls run at once, and results come back in input
order.

`tree_combine_items` combines the results. It merges groups of `fan_in` items,
then merges the merged results, until one value is left:

```python
# Requires: mellea
# Returns: str
from mellea.stdlib import map_items, tree_combine_items


async def merge(group: list[str], ctx: Context, backend: Backend) -> tuple[str, Context]:
    result, new_ctx = await mfuncs.ainstruct(
        "Combine these summaries into one short paragraph:\n{{summaries}}",
        ctx,
        backend,
        user_variables={"summaries": "\n".join(group)},
    )
    return str(result), new_ctx


async def summarize_document(chunks: list[str], ctx: Context, backend: Backend) -> str:
    summaries = [
        s async for s in map_items(summarize, chunks, ctx, backend, concurrency=2)
    ]
    return await tree_combine_items(
        merge, summaries, ctx, backend, fan_in=3, concurrency=2
    )
```

Use tree reduce when the combined results would not fit in one prompt. The merge
step must return the same type it receives (`str` in, `str` out), and it must not
depend on how items are grouped, because the groups change from level to level.

When everything fits in one prompt, skip tree reduce and call the merge step once
yourself: `result, _ = await merge(summaries, ctx, backend)`.

## Context and conversation history

Each item runs on its own branch of the `context` you pass in, the same way
`m.clone()` gives each clone its own branch. Branches are not merged, and
`context` itself is unchanged, so `m.ctx` stays as it was after a map or a
reduce. The outputs are what carry each item's work forward: the reduce step
receives them in its prompt.

Two things follow from this:

- **A `ChatContext` sends its whole history with every item.** If `m.ctx` holds a
  long conversation, each of the N step calls resends it. When the steps don't
  need that history, pass `SimpleContext()` to the map instead of `m.ctx`.
- **To keep a result in the conversation, add it yourself.** For example, to make
  the final summary part of the chat so a later question can refer to it:

```python
# Requires: mellea
# Returns: None
from mellea import start_session
from mellea.stdlib.components import Message
from mellea.stdlib.context import ChatContext, SimpleContext

m = start_session(ctx=ChatContext())
summary = await summarize_document(chunks, SimpleContext(), m.backend)
m.ctx = m.ctx.add(Message("assistant", f"Summary of the document:\n{summary}"))
answer = await m.ainstruct("What is the main risk the document mentions?")
```

When each item needs to see what came before it, the items are not independent.
Use a plain loop instead; see [Read in order](#read-in-order).

## Call from sync code

Wrap the call in `asyncio.run`. A sync session can keep making sync calls before and
after:

```python
# Requires: mellea
# Returns: None
import asyncio

from mellea.stdlib.session import start_session

m = start_session()
title = m.instruct(f"Give a three-word title for: {chunks[0]}")
summary = asyncio.run(summarize_document(chunks, m.ctx, m.backend))
print(title, summary)
```

`asyncio.run` cannot be used where an event loop is already running, such as a
Jupyter notebook or inside another `async def`. There, `await` the call directly.

## Handle errors per item

If a step raises, the exception ends the whole run. Collecting 50 chunks from
`map_items`, one failure on chunk 37 means you get none of the other 49 results.
In `tree_combine_items`, a failure at any level discards every level before it.

Catch errors inside the step and return a marker the later steps can skip:

```python
# Requires: mellea
# Returns: tuple[str, Context]
async def summarize(chunk: str, ctx: Context, backend: Backend) -> tuple[str, Context]:
    try:
        result, new_ctx = await mfuncs.ainstruct(
            "Summarize the following text in one sentence: {{chunk}}",
            ctx,
            backend,
            user_variables={"chunk": chunk},
        )
        return str(result), new_ctx
    except Exception as e:
        print(f"chunk failed: {e}")
        return "", ctx  # an empty summary; the merge step skips empty strings
```

Rate limits and timeouts are likely once you have hundreds of chunks, so plan for
this from the start.

## Stop early

To stop as soon as you have an answer, such as finding the first chunk that
mentions something, wrap the generator in `contextlib.aclosing`. When the block
exits, running calls are cancelled and no new calls start:

```python
# Requires: mellea
# Returns: str | None
from contextlib import aclosing


async def first_tram_chunk(chunks: list[str], ctx: Context, backend: Backend) -> str | None:
    flags = map_items(mentions_trams, chunks, ctx, backend, concurrency=2)
    async with aclosing(flags) as it:
        i = 0
        async for hit in it:
            if hit:
                return chunks[i]
            i += 1
    return None
```

`mentions_trams` is a step that returns a `bool`. Steps can return any value, not
only text.

Prefer `aclosing` when you might stop early. A plain `break` also stops new calls
from starting, because `map_items` only starts calls while you are waiting for the
next result. But the calls already running, up to `concurrency` of them, finish
and still cost model time. `aclosing` cancels them.

## Read in order

When later chunks need what earlier chunks found, you don't need a library call.
Loop over the chunks and pass the running notes along yourself:

```python
# Requires: mellea
# Returns: str
from mellea.stdlib.context import SimpleContext


async def take_notes(chunks: list[str], backend: Backend) -> str:
    notes = ""
    for chunk in chunks:
        result, _ = await mfuncs.ainstruct(
            "Notes so far:\n{{notes}}\n\nUpdate the notes with this text:\n{{chunk}}",
            SimpleContext(),
            backend,
            user_variables={"notes": notes, "chunk": chunk},
        )
        notes = str(result)
    return notes
```

## Troubleshooting

| Error | Cause | Fix |
| ----- | ----- | --- |
| `TypeError: step returned a value instead of an awaitable` | A plain `def` step | Make the step `async def` and `await` the model call |
| `TypeError: step returned an uncomputed ModelOutputThunk` | The step returned a result that is still running | Pass `await_result=True` or a strategy to `aact` or `ainstruct` |
| Empty outputs, with no error | The step called `str()` on a result that was still running | Same fix: make the model call wait before converting the result |
| `TypeError: items must be an iterable of items, not str or bytes` | A string passed as `items` | Split the text into chunks first |
| `ValueError: items must not be empty` | `tree_combine_items` got no items | Check that your split produced chunks |
| `ValueError: concurrency must be >= 1` or `fan_in must be >= 2` | An out-of-range argument | Pass `concurrency` of 1 or more and `fan_in` of 2 or more |
| `RuntimeError: asyncio.run() cannot be called from a running event loop` | `asyncio.run` inside a notebook or an `async def` | `await` the call directly |

## See also

- [Async and Streaming](./use-async-and-streaming.md)
- [Use Context and Sessions](./use-context-and-sessions.md)
- [Handling Exceptions](./handling-exceptions.md)
