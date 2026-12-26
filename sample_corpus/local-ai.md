# Local AI

Local AI is software that runs language and retrieval workloads on the user's own machine instead of a remote service. A local assistant can answer questions while offline, keeps private notes on disk, and does not depend on a paid API key.

## Why run models and indexes locally

Running locally gives predictable latency, full control over stored data, and zero per-token cost. The trade-off is that the machine supplies the CPU, memory, and disk. A well-designed local system therefore prefers compact indexes, streaming reads, and bounded caches.

## Retrieval before generation

Many useful assistants do not need a large neural model at all. A retrieval layer finds the passages that match a question, and a lightweight ranker or template turns those passages into an answer. This approach is transparent: every answer can point back to the source document that produced it.

## Feeding a local knowledge base

A local knowledge base grows when the user adds plain text, Markdown notes, folders of documentation, or images whose text was extracted by OCR. Each new source becomes a node, and sources that share keywords or named concepts are linked together.
