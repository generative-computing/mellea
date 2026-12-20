# pytest: huggingface, e2e
"""Example of combining RAG adapters in one pipeline.

Runs `rag.check_answerability()` first, generates an answer only when the
documents can answer the question, then checks the answer with
`rag.flag_hallucinated_content()` and `rag.find_citations()`.

Runs the model locally, so it needs a GPU or Apple Silicon Mac; the model and
adapters are downloaded from Hugging Face on first run.

Prerequisites:
    uv sync --extra hf

Usage:
    uv run python docs/examples/intrinsics/rag_pipeline.py
"""

import mellea.stdlib.functional as mfuncs
from mellea import model_ids, start_backend
from mellea.stdlib.components import Document, Message
from mellea.stdlib.components.intrinsic import rag

ctx, backend = start_backend(
    "hf", model_id=model_ids.IBM_GRANITE_4_1_3B, context_type="chat"
)

question = "What is the square root of 4?"
documents = [Document(doc_id="1", text="The square root of 4 is 2.")]

# 1. Stop early if the documents cannot answer the question.
if rag.check_answerability(question, documents, ctx, backend) != "answerable":
    print("The documents do not contain an answer.")
else:
    # 2. Generate an answer grounded in the documents.
    answer, _ = mfuncs.chat(question, ctx, backend, documents=documents)

    # The checks attach the documents themselves, so give them a context that
    # ends at the question, without the copy attached during generation.
    qa_ctx = ctx.add(Message("user", question))

    # 3. Label each sentence of the answer as faithful, partial, unfaithful, or NA.
    print(rag.flag_hallucinated_content(answer.content, documents, qa_ctx, backend))

    # 4. Link each answer sentence to its supporting document sentences.
    print(rag.find_citations(answer.content, documents, qa_ctx, backend))
