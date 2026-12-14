# Map-Reduce Examples

Examples of running a model call over many items and combining the results with
`mellea.stdlib.mapreduce`. For a walkthrough, see
[Process Long Documents](../../docs/how-to/process-long-documents.md).

## Examples

| File | Description |
| :--- | :--- |
| [`process_long_document.py`](./process_long_document.py) | Splits a document into paragraphs, summarizes each with `map_items`, merges the summaries with `tree_combine_items`, and stops early with `aclosing`, from an async `main`, in the same layout as the `async/` examples. Needs Ollama with `granite4.2:3b`. |
