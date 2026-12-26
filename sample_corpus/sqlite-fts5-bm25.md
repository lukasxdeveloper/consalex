# SQLite FTS5 and BM25

SQLite is an embedded relational database stored in a single file. Its FTS5 extension adds full-text search: documents are tokenized, an inverted index maps each term to the rows that contain it, and queries can use prefix matching, phrases, and boolean operators.

## BM25 ranking

BM25 is a probabilistic ranking function. It scores a document higher when a query term appears often in that document, lower when the term is common across the whole collection, and it normalizes for document length so long documents do not win just by being long.

In SQLite the `bm25()` auxiliary function returns a score where more negative values are better matches. Column weights let a search engine boost matches in a title or heading over matches buried in the body text.

## Combining lexical search with a graph

Lexical search answers "which passages contain these words". A knowledge graph answers "which documents are related". Storing extracted entities next to the full-text index lets an application show both the best passage and the neighbouring documents connected by shared concepts.

## Practical tips

- Keep the FTS table in sync when rows are deleted, otherwise stale matches leak into results.
- Sanitize user input before building a MATCH expression, because punctuation can be parsed as query syntax.
- Use write-ahead logging when a web server reads and writes the same database concurrently.
