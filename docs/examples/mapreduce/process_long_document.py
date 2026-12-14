# pytest: e2e, ollama

"""Summarize a long document by running a model call over its chunks.

Demonstrates:
- Splitting a document into chunks with `ParagraphChunking`
- Running one model call per chunk with `map_items` (map)
- Merging the per-chunk summaries into one with `tree_combine_items`
- Handling a failed chunk inside the step so one error does not lose the run
- Stopping early with `contextlib.aclosing` once the first match is found
- An async `main` that awaits the map and combine calls, like the other async examples

Prerequisites:
    ollama serve
    ollama pull granite4.2:3b

Usage:
    uv run python docs/examples/mapreduce/process_long_document.py
"""

import asyncio
from contextlib import aclosing

from mellea.core import Backend, Context
from mellea.core.chunking import ParagraphChunking
from mellea.stdlib import functional as mfuncs, map_items, tree_combine_items
from mellea.stdlib.session import start_session

DOCUMENT = """\
The harbour district was rebuilt after the flood of 1998. New sea walls were raised, and the old fish market moved inland.

Ferry traffic doubled over the next decade. The city added two terminals and a night service for shift workers.

In 2011 the council approved a tram line along the waterfront. Construction ran two years over schedule and cost 40 percent more than planned.

The tram now carries about 30,000 passengers a day. Surveys show most riders are commuters, with tourists making up a fifth of the total.

A cultural quarter grew around the old customs house. It holds three galleries, a small theatre and a weekend food market.

Rents in the quarter have risen sharply. Several long-standing studios have moved to the eastern docks, where space is cheaper.

The city's climate plan sets aside funds for a second sea wall. Work is expected to start next spring and finish within four years.
"""


async def summarize(chunk: str, ctx: Context, backend: Backend) -> tuple[str, Context]:
    """Map step: summarize one chunk in a sentence.

    A step handles its own errors. If one chunk fails, return a marker and keep
    going; otherwise the exception ends the whole run and discards the results.
    """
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
        return "", ctx


async def merge(
    group: list[str], ctx: Context, backend: Backend
) -> tuple[str, Context]:
    """Reduce step: merge a group of summaries into one.

    Its output has the same type as its input items (`str`), and it does not depend
    on how the summaries are grouped, which is what `tree_combine_items` requires.
    """
    kept = [s for s in group if s]
    if not kept:
        return "", ctx
    result, new_ctx = await mfuncs.ainstruct(
        "Combine these summaries into one short paragraph:\n{{summaries}}",
        ctx,
        backend,
        user_variables={"summaries": "\n".join(kept)},
    )
    return str(result), new_ctx


async def mentions_trams(
    chunk: str, ctx: Context, backend: Backend
) -> tuple[bool, Context]:
    """Map step that returns a plain boolean instead of text."""
    result, new_ctx = await mfuncs.ainstruct(
        "Does this text mention trams? Answer only yes or no.\n\n{{chunk}}",
        ctx,
        backend,
        user_variables={"chunk": chunk},
    )
    return str(result).strip().lower().startswith("yes"), new_ctx


async def summarize_document(chunks: list[str], ctx: Context, backend: Backend) -> str:
    # Map: one call per chunk, two at a time, results in input order.
    summaries = [
        s async for s in map_items(summarize, chunks, ctx, backend, concurrency=2)
    ]
    # Reduce: merge groups of three, level by level, until one summary is left.
    return await tree_combine_items(
        merge, summaries, ctx, backend, fan_in=3, concurrency=2
    )


async def first_tram_chunk(
    chunks: list[str], ctx: Context, backend: Backend
) -> str | None:
    # Early stop: when the block exits, `aclosing` cancels the calls still running
    # and discards finished results not yet read, so no more model calls happen
    # once we have an answer.
    flags = map_items(mentions_trams, chunks, ctx, backend, concurrency=2)
    async with aclosing(flags) as it:
        i = 0
        async for hit in it:
            if hit:
                return chunks[i]
            i += 1
    return None


# Create a regular session. Works with functional interface as well.
m = start_session()


async def main() -> None:
    # `split` withholds a trailing fragment that has no terminator yet, and `flush`
    # returns only that fragment, so a whole document needs both.
    splitter = ParagraphChunking()
    chunks = splitter.split(DOCUMENT) + splitter.flush(DOCUMENT)
    print(f"{len(chunks)} chunks")

    title = await m.ainstruct(f"Give a three-word title for: {chunks[0]}")
    print("Title:", str(title))

    # Every step branches from the same base context, so no step sees another's
    # history.
    final = await summarize_document(chunks, m.ctx, m.backend)
    print("\nSummary:\n" + final)
    # Output will vary — LLM responses depend on model and temperature.

    first = await first_tram_chunk(chunks, m.ctx, m.backend)
    print("\nFirst chunk that mentions trams:\n" + (first or "none"))


asyncio.run(main())
