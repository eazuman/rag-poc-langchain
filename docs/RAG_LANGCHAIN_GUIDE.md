# Understanding This RAG POC — A Teaching Guide

A complete, beginner-friendly walkthrough of how this project works: every LangChain
component used, the full workflow, and how chunking, vectorizing, retrieving, and
**semantic search** actually happen.

---

## Table of Contents

1. [The Big Picture: What RAG Is](#1-the-big-picture-what-rag-is)
2. [LangChain Components Used in This Repo](#2-langchain-components-used-in-this-repo)
3. [Lesson 1 — Chunking](#3-lesson-1--chunking-recursivecharactertextsplitter)
4. [Lesson 2 — The Document Container](#4-lesson-2--the-document-container)
5. [Lesson 3 — Vectorizing / Embeddings](#5-lesson-3--vectorizing--embeddings-openaiembeddings)
6. [Lesson 4 — The Vector Store](#6-lesson-4--the-vector-store-chroma)
7. [Lesson 5 — Semantic Search / Retrieval](#7-lesson-5--semantic-search--retrieval)
8. [Lesson 6 — Prompt + LLM + Output (LCEL Chain)](#8-lesson-6--prompt--llm--output-the-lcel-chain)
9. [The Whole Workflow Together](#9-the-whole-workflow-together)
10. [How LangChain Specifically Helps](#10-how-langchain-specifically-helps)
11. [Glossary](#11-glossary)

---

## 1. The Big Picture: What RAG Is

**RAG = Retrieval Augmented Generation.**

Instead of asking an LLM to answer purely from memory (which can hallucinate), you:

1. **Store** your own document in a searchable form (vectors).
2. When a question comes in, **retrieve** the most relevant pieces.
3. **Augment** the LLM prompt with those pieces.
4. Let the LLM **generate** an answer grounded in that context.

LangChain is the toolkit that provides ready-made building blocks for each step, so you
don't hand-write the glue code.

---

## 2. LangChain Components Used in This Repo

| Component | Package | Role in this repo | File |
|---|---|---|---|
| `RecursiveCharacterTextSplitter` | `langchain-text-splitters` | Chunking: splits raw text into overlapping pieces | `app/main.py` |
| `OpenAIEmbeddings` | `langchain-openai` | Vectorizing: turns text into number vectors | `app/main.py` |
| `Chroma` | `langchain-chroma` | Vector store: saves & searches vectors | `app/vector_store.py` |
| `Document` | `langchain-core` | Data container: text + metadata | `app/main.py` |
| `ChatOpenAI` | `langchain-openai` | The LLM that writes the final answer | `app/main.py` |
| `ChatPromptTemplate` | `langchain-core` | Builds the structured prompt | `app/rag.py` |
| `StrOutputParser` | `langchain-core` | Extracts plain text from the LLM reply | `app/rag.py` |
| LCEL chain (`prompt \| llm \| parser`) | `langchain-core` | Wires prompt → model → output into one callable | `app/rag.py` |
| `BaseChatModel` | `langchain-core` | Type/interface for any chat model | `app/rag.py` |

---

## 3. Lesson 1 — Chunking (`RecursiveCharacterTextSplitter`)

**The problem:** Embedding models and LLMs have size limits, and searching one giant
blob is imprecise. So we cut the document into smaller "chunks."

**The code** (`app/main.py`):

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_text(text)
```

**What "recursive" means:** It tries to split on the *most natural* boundary first, then
falls back. Its default separator priority is roughly:

1. `"\n\n"` (paragraphs)
2. `"\n"` (lines)
3. `" "` (words)
4. `""` (characters)

It keeps each piece under `chunk_size=500` characters, but tries to break at a paragraph
rather than slicing a word in half. This keeps chunks **semantically coherent**.

**Why `chunk_overlap=50`?** Each chunk repeats the last 50 characters of the previous
one. This prevents a sentence that straddles a boundary from losing its meaning — context
"bleeds" across chunks so retrieval doesn't miss an idea split across two pieces.

```mermaid
flowchart LR
    A["Raw document text"] --> B["RecursiveCharacterTextSplitter"]
    B --> C["Chunk 0 (0-500)"]
    B --> D["Chunk 1 (450-950)"]
    B --> E["Chunk 2 (900-1400)"]
    C -.50 char overlap.-> D
    D -.50 char overlap.-> E
```

---

## 4. Lesson 2 — The `Document` Container

Before storing chunks, each one is wrapped in a LangChain `Document` (`app/main.py`):

```python
Document(
    page_content=chunk,
    metadata={
        "chunk_id": ids[idx],
        "doc_id": doc_id,
        "chunk_index": idx,
        "source_file": filename,
    },
)
```

A `Document` is just **text + metadata**:

- `page_content` is what gets embedded and searched.
- `metadata` rides along so that when you retrieve a chunk later, you know *where it came
  from* (which file, which position).

That metadata is what powers the `sources` field in the answer — it gives transparency
so a user can verify where an answer came from.

---

## 5. Lesson 3 — Vectorizing / Embeddings (`OpenAIEmbeddings`)

**The concept:** A computer can't compare the *meaning* of text directly. So we convert
each chunk into a **vector** — a list of numbers (here, 1536 of them) that represents the
meaning of the text in "embedding space." Texts with similar meaning end up as vectors
that point in similar directions.

**The code** (`app/main.py`):

```python
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

**Key insight:** This repo never calls `embeddings.embed()` directly. Instead it hands the
`embeddings` object to the vector store:

```python
vector_store = SingleDocVectorStore(path=str(CHROMA_DIR), embeddings=embeddings)
```

This is the LangChain pattern: **the vector store owns the embedding function.** So when
you add documents OR run a search, Chroma automatically calls `OpenAIEmbeddings` for you.
You never manually turn text into vectors — that is the "LangChain helps" part.

---

## 6. Lesson 4 — The Vector Store (`Chroma`)

Wrapped in a small custom class (`app/vector_store.py`) to keep the rest of the app clean:

```python
self._store = Chroma(
    collection_name=collection_name,
    embedding_function=embeddings,   # store knows how to embed
    persist_directory=path,          # saved to data/chroma_db on disk
)
```

**What Chroma does:**

- **Stores** vectors + text + metadata, persisted to disk
  (`data/chroma_db/chroma.sqlite3`), so your index survives restarts.
- **Indexes** vectors so similarity search is fast.
- **Searches** by embedding your query and comparing.

**Adding documents** (the "write" path):

```python
def add_documents(self, documents, ids):
    self._store.add_documents(documents=documents, ids=ids)
```

Behind the scenes, Chroma embeds each `Document.page_content` via `OpenAIEmbeddings` and
saves the vector.

**The single-doc trick:**

```python
def reset(self):
    self._store.reset_collection()
```

Called on every ingest so only one document is active at a time (matches this POC's
design).

---

## 7. Lesson 5 — Semantic Search / Retrieval

This is the heart of RAG: *how does semantic search happen?*

**The code** (`app/vector_store.py`):

```python
results = self._store.similarity_search_with_relevance_scores(query, k=top_k)
```

**Step by step, what happens when you ask a question:**

1. Your question string (e.g. *"What is this document about?"*) is passed to Chroma.
2. Chroma uses the **same** `OpenAIEmbeddings` to turn the question into a query vector.
3. Chroma compares that query vector against every stored chunk vector using **cosine
   similarity** — it measures the *angle* between vectors. Small angle = similar meaning.
4. It returns the **top `k=3`** closest chunks, each with a relevance **score** (higher =
   more relevant).

**Why this is "semantic" and not keyword search:** A keyword search for *"document about"*
would only match chunks containing those exact words. Semantic search matches by
**meaning** — a chunk could be retrieved even if it shares *zero* words with the question,
as long as the *idea* is close in vector space. That is the superpower of embeddings.

```mermaid
flowchart TD
    Q["Question text"] --> QE["OpenAIEmbeddings: query → vector"]
    QE --> CMP["Chroma: cosine similarity vs all chunk vectors"]
    DB[("Stored chunk vectors")] --> CMP
    CMP --> TOP["Top-k=3 chunks + scores"]
```

### A note on cosine similarity

Cosine similarity measures the angle between two vectors, ignoring their length:

$$\text{similarity}(A, B) = \frac{A \cdot B}{\lVert A \rVert \, \lVert B \rVert}$$

- Value near **1** → vectors point the same way → very similar meaning.
- Value near **0** → vectors are unrelated.

Because it uses the angle (direction) rather than magnitude, it focuses purely on
*meaning*, not on how long the text is.

### What is actually stored in the DB (numbers AND text)

A common misconception is that only the numbers are stored. In reality, Chroma saves
**three things side-by-side** for every chunk:

| Stored together | Example |
|---|---|
| The **vector** (numbers) | `[0.021, -0.044, 0.310, ...]` (1536 numbers) |
| The **original text** | `"LangChain is a framework for..."` |
| The **metadata** | `{chunk_id, doc_id, chunk_index, source_file}` |

Think of each stored row as an ID card: the **vector** is the searchable "fingerprint,"
and the **text** is the real content attached to it.

```
┌─────────────────────────────────────────────┐
│  vector:   [0.021, -0.044, 0.310, ...]       │  ← used for searching
│  text:     "LangChain is a framework..."     │  ← returned to you
│  metadata: {chunk_index: 0, ...}             │  ← extra info
└─────────────────────────────────────────────┘
```

### How the numbers are searched and turned back into text

The search compares **numbers**, but returns **text**. Step by step:

1. **Embed the question** — the embedding model turns your question into a query vector,
   using the *same* model that embedded the chunks (so they live in the same number
   space and can be compared fairly).
   ```
   "What is LangChain?" → Q = [0.88, 0.12, ...]
   ```
2. **Compare numbers** — Chroma measures cosine similarity between `Q` and every stored
   chunk vector. This is pure math on numbers; no AI "reading" happens here.
   ```
   Q vs vector A → 0.95  ✅   Q vs vector B → 0.20  ❌   Q vs vector C → 0.91  ✅
   ```
3. **Rank and take top-k** — sort by similarity, keep the best `k=3`.
4. **Return the TEXT** — because the text was saved next to each vector, Chroma looks up
   the text attached to each winning vector and returns *that* (plus metadata + score).
   You never get raw numbers back — you get the human-readable chunk.

```mermaid
flowchart TD
    Q["Question: 'What is LangChain?'"] --> EMB["Embedding model<br/>question → numbers"]
    EMB --> QV["Query vector Q = [0.88, 0.12, ...]"]
    QV --> CMP["Chroma compares Q's numbers<br/>to every chunk's numbers<br/>(cosine similarity)"]
    DB[("DB rows:<br/>vector + TEXT + metadata")] --> CMP
    CMP --> RANK["Rank by similarity, take top 3"]
    RANK --> OUT["Return the TEXT of those 3 chunks<br/>(not the numbers)"]
```

**Library analogy:** every book has a *barcode* (the vector) and the *actual book* (the
text), stored together. The barcode is how the computer finds the right book quickly — but
when you check out, you walk away with the book, not the barcode.

### How text is stored, and how a question combines multiple chunks

**How a big document becomes vectors:**

```
1000-page document
   │  split into ~500-CHARACTER pieces (note: characters, not tokens, in this repo)
   ▼
Chunk 0, Chunk 1, Chunk 2, ... Chunk 4000
   │  each chunk → embedding model
   ▼
Each chunk becomes ONE vector of exactly 1536 numbers
```

**Key fact:** every chunk becomes **exactly 1536 numbers — always**, regardless of how
long the chunk is. A 10-character chunk and a 500-character chunk both produce 1536
numbers. The vector size is fixed by the embedding model (`text-embedding-3-small` = 1536
dimensions), not by the text length. Those 1536 numbers are a compressed "meaning
fingerprint" of the whole chunk.

**Combining two far-apart chunks (e.g. chunk 12 + chunk 888):** this happens in two
separate stages.

- **Stage 1 — the search finds them independently.** The search does NOT know 12 and 888
  are related. It scores *every* chunk against the question one at a time. If both chunk
  12 and chunk 888 individually match the question's meaning, both score high and both get
  retrieved (when within `top_k`).
  ```
  Q vs chunk 12   → 0.91  ✅
  Q vs chunk 888  → 0.89  ✅
  Q vs chunk 500  → 0.20  ❌
  ```
- **Stage 2 — the LLM relates them.** The retrieved chunks are glued into one context
  block and handed to `ChatOpenAI`. The LLM reads both together and synthesizes a single
  coherent answer. The database never "links" the chunks — it just returns whichever match
  best, and the LLM does the joining.

```mermaid
flowchart TD
    Q2["Question"] --> E2["Embed question → Q vector"]
    E2 --> SC["Score Q against EVERY chunk independently"]
    SC --> PK["Chunk 12 (0.91) + Chunk 888 (0.89)<br/>both rank high → retrieved"]
    PK --> GL["Glue both texts into one context"]
    GL --> LL["LLM reads both together and RELATES them"]
    LL --> AN["Single combined answer"]
```

**Caveat:** with `top_k=3`, only the 3 best-matching chunks are retrieved. If the answer
needed a 4th chunk that ranked lower, it would be missed — which is why `top_k` is a
tuning knob (higher = more context but more noise and cost).

---

## 8. Lesson 6 — Prompt + LLM + Output (the LCEL Chain)

Once we have the relevant chunks, we **generate** the grounded answer. This lives in
`app/rag.py`.

**Step A — Build the prompt template:**

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Question: {question}\n\nContext:\n{context}"),
])
```

`ChatPromptTemplate` is a *fill-in-the-blanks* form. The `{question}` and `{context}`
placeholders get filled at runtime. The `SYSTEM_PROMPT` instructs the model to answer
**only from context** and otherwise say *"I do not know based on the provided document."*
This keeps the answer grounded and reduces hallucination.

**Step B — The LCEL chain (the elegant LangChain part):**

```python
self.chain = prompt | llm | StrOutputParser()
```

**LCEL = LangChain Expression Language.** The `|` pipe operator chains components so the
output of one flows into the next, like a Unix pipe:

- `prompt` takes `{question, context}` → produces a formatted chat prompt
- `llm` (`ChatOpenAI`) takes that prompt → produces a chat message reply
- `StrOutputParser` takes that reply object → extracts the plain `.content` string

```mermaid
flowchart LR
    IN["{question, context}"] --> P["ChatPromptTemplate"]
    P --> L["ChatOpenAI (gpt-4o-mini)"]
    L --> O["StrOutputParser"]
    O --> ANS["Plain text answer"]
```

**Step C — Run it:**

```python
context = "\n\n".join(
    [f"Chunk {idx+1}:\n{hit['text']}" for idx, hit in enumerate(hits)]
)
answer = self.chain.invoke({"question": question, "context": context}).strip()
return {"answer": answer, "sources": hits}
```

The retrieved chunks are joined into one `context` string, fed into the chain, and
`.invoke()` runs the whole pipeline in one call. The response includes both the `answer`
and the `sources` (so the user can verify).

There is also a guard: if nothing is indexed or no chunks match, it returns early without
calling the LLM — saving an API call.

---

## 9. The Whole Workflow Together

Two flows, mapped to the API endpoints in `app/main.py`.

### Ingest flow — `POST /ingest`

```mermaid
flowchart TD
    U["Upload .txt"] --> R["Read + validate UTF-8"]
    R --> S["RecursiveCharacterTextSplitter → chunks"]
    S --> D["Wrap each chunk in Document + metadata"]
    D --> RST["vector_store.reset() (single-doc)"]
    RST --> E["Chroma + OpenAIEmbeddings → embed & store"]
    E --> RESP["Return doc_id, chunks_created"]
```

### Ask flow — `POST /ask`

```mermaid
flowchart TD
    Q["Question"] --> SR["Chroma similarity search (semantic)"]
    SR --> CTX["Build context from top-3 chunks"]
    CTX --> CH["LCEL chain: prompt | ChatOpenAI | StrOutputParser"]
    CH --> A["Grounded answer + sources"]
```

### The other endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service status + number of indexed chunks |
| `GET /debug/chunks` | Inspect stored chunks (and optionally embeddings) for learning/debugging |
| `DELETE /reset` | Clear the vector store (remove all indexed chunks) |

---

## 10. How LangChain Specifically Helps

| Task | Without LangChain you'd write… | LangChain gives you |
|---|---|---|
| **Chunking** | Manual string slicing, boundary logic, overlap math | `RecursiveCharacterTextSplitter` — smart boundary-aware splitting |
| **Vectorizing** | Call OpenAI embeddings API, batch, handle dimensions | `OpenAIEmbeddings` — one object, auto-called by the store |
| **Storing** | Talk to Chroma's low-level API, manage embeddings yourself | `Chroma` wrapper — embeds + stores in one `add_documents` call |
| **Retrieving / semantic search** | Embed query, compute cosine similarity, sort, top-k | `similarity_search_with_relevance_scores` — one method |
| **Prompting + LLM** | String formatting, API calls, parse JSON response | `ChatPromptTemplate \| ChatOpenAI \| StrOutputParser` LCEL chain |

**The recurring theme:** LangChain standardizes interfaces (every embedder, store, and
model follows the same contract) so you can compose them with a `|` and swap
implementations (e.g., Chroma → Pinecone, OpenAI → a local model) with almost no code
change.

---

## 11. Glossary

- **RAG** — Retrieval Augmented Generation. Grounding an LLM's answer in retrieved
  documents.
- **Chunk** — A small slice of the original document, sized for embedding and retrieval.
- **Embedding / Vector** — A list of numbers representing the *meaning* of text.
- **Vector store** — A database that stores vectors and searches them by similarity
  (Chroma here).
- **Cosine similarity** — A measure of the angle between two vectors; used to rank how
  similar two pieces of text are in meaning.
- **Top-k** — The number of most-relevant chunks retrieved for a query (here, 3).
- **LCEL** — LangChain Expression Language; the `|` syntax for composing components into a
  pipeline.
- **Prompt template** — A reusable, fill-in-the-blanks prompt with placeholders.
- **LLM** — Large Language Model; here `gpt-4o-mini` via `ChatOpenAI`.
- **Grounding** — Forcing the model to answer only from provided context to reduce
  hallucination.
