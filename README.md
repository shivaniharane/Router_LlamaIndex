# 🦙🔀 Router Query Engine — Intelligent Multi-Document RAG with LlamaIndex

> Build an AI system that automatically routes every question to the right knowledge base — querying a SQL lecture or a Statistics handbook intelligently, without you needing to specify which document to search.

---

## 📌 Table of Contents

- [What is this project?](#-what-is-this-project)
- [Why does this project exist?](#-why-does-this-project-exist)
- [The Core Idea — Routing as Intelligence](#-the-core-idea--routing-as-intelligence)
- [How it works — Full Pipeline](#-how-it-works--full-pipeline)
- [Flowcharts](#-flowcharts)
- [Project Structure](#-project-structure)
- [Tech Stack & Tools](#-tech-stack--tools)
- [Component Deep Dive](#-component-deep-dive)
- [Selector Types — Single vs Multi](#-selector-types--single-vs-multi)
- [Setup & Installation](#-setup--installation)
- [Running on Google Colab](#-running-on-google-colab)
- [Configuration & Customization](#-configuration--customization)
- [Sample Outputs](#-sample-outputs)
- [Limitations](#-limitations)
- [How Limitations Can Be Resolved](#-how-limitations-can-be-resolved)
- [Key Concepts for Beginners](#-key-concepts-for-beginners)
- [LlamaIndex Router vs Other Routing Approaches](#-llamaindex-router-vs-other-routing-approaches)
- [What to Build Next](#-what-to-build-next)
- [Contributing](#-contributing)

---

## 🧠 What is this project?

This project implements a **Router Query Engine** using LlamaIndex — a system that intelligently decides *which* knowledge base to search based on what the user is asking.

It indexes **two separate PDF documents** into their own vector stores:
- 📘 A **SQL lecture** from MIT OpenCourseWare (database concepts, transactions, queries)
- 📊 A **Statistics handbook** from MIT (variance, probability, distributions)

When you ask a question, the **Router** automatically reads it, decides which document is relevant, and retrieves the answer from the correct source — all without any manual input from you.

```
"What are transactions?"   →  Routes to → SQL Lecture    → "A transaction is..."
"What is variance?"        →  Routes to → Stats Handbook → "Variance measures..."
```

This is the foundation of **production multi-document RAG systems** — where a single AI assistant can intelligently search across many specialized knowledge bases.

---

## 💡 Why does this project exist?

### The problem with single-document RAG:
Standard RAG indexes one document and searches it for every query. This breaks when:
- You have **multiple documents** on different topics
- You want one AI assistant to handle **many subject areas**
- Searching the wrong document returns **irrelevant or misleading answers**

### The problem with searching all documents always:
Searching every document simultaneously for every query is:
- **Slow** — every vector store must be queried
- **Expensive** — embedding comparisons across all chunks
- **Noisy** — irrelevant results from off-topic documents pollute the answer

### What the Router solves:
The Router adds a **decision layer** before retrieval. It reads the question, reads the description of each knowledge base, and picks only the relevant one(s). This gives you:

| Without Router | With Router |
|---|---|
| All documents searched every time | Only the relevant document searched |
| Slow (N vector searches per query) | Fast (1 vector search per query) |
| Noisy results from wrong documents | Clean, topic-specific results |
| Must manually specify which index | Fully automatic routing |
| Breaks with many documents | Scales to many documents |

---

## 🔑 The Core Idea — Routing as Intelligence

The Router is the **traffic controller** of a multi-document RAG system. Its entire job is to answer one question before retrieval begins:

```
"Given this user query and these available knowledge bases,
 which knowledge base(s) should I search?"
```

It answers this by reading the **tool descriptions** you provide:

```python
sql_tool = QueryEngineTool.from_defaults(
    query_engine=load_sql(),
    description="Useful for retrieving specific context related to SQL from the SQL lecture."
    #            ↑ The router reads THIS to decide when to use this tool
)

stats_tool = QueryEngineTool.from_defaults(
    query_engine=load_stats(),
    description="Useful for retrieving specific context related to statistics from the stats handbook."
    #            ↑ The router reads THIS to decide when to use this tool
)
```

The quality of routing **directly depends on the quality of these descriptions**. Clear, specific descriptions → accurate routing. Vague descriptions → wrong routing.

---

## ⚙️ How it works — Full Pipeline

### Phase 1: Document Ingestion (once per document)

```
PDF File (downloaded from MIT OCW)
      │
      ▼
SimpleDirectoryReader
      │  Reads raw PDF bytes, extracts text page by page
      ▼
SentenceSplitter (chunk_size=1024)
      │  Splits text into overlapping sentence-aware chunks
      │  Each chunk ≈ 1024 tokens (roughly 750 words)
      ▼
VectorStoreIndex
      │  Sends each chunk to OpenAI text-embedding-3-small
      │  Stores (chunk text + embedding vector) in memory
      ▼
QueryEngine (.as_query_engine())
      │  Interface to search the index and retrieve answers
      ▼
QueryEngineTool (with description)
      │  Wraps the QueryEngine + adds routing description
      ▼
Ready as a Router tool
```

### Phase 2: Routing & Retrieval (per query)

```
User Question
      │
      ▼
RouterQueryEngine
      │
      ├─── Step 1: LLMSingleSelector
      │           Reads: user question + all tool descriptions
      │           Calls: gpt-4o-mini LLM
      │           Output: "Use tool index 0" (SQL) or "Use tool index 1" (Stats)
      │
      ├─── Step 2: Retrieve from selected tool only
      │           Converts question → embedding vector
      │           Searches the chosen VectorStoreIndex
      │           Returns top-K most similar chunks
      │
      └─── Step 3: Synthesize answer
                  Chunks injected into LLM prompt
                  LLM generates answer grounded in retrieved text
                  Answer returned to user
```

---

## 🗺️ Flowcharts

### Complete System Architecture

```
╔══════════════════════════════════════════════════════════════════════╗
║              Router Query Engine — Full Architecture                  ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  ┌──────────────────────────────────────────────────────────────┐   ║
║  │                  INGESTION PIPELINE (run once)                │   ║
║  │                                                               │   ║
║  │  SQL PDF                          Stats PDF                   │   ║
║  │  (MIT lecture)                    (MIT handbook)              │   ║
║  │      │                                │                       │   ║
║  │      ▼                                ▼                       │   ║
║  │  SimpleDirectoryReader        SimpleDirectoryReader           │   ║
║  │      │                                │                       │   ║
║  │      ▼                                ▼                       │   ║
║  │  SentenceSplitter             SentenceSplitter                │   ║
║  │  (chunk_size=1024)            (chunk_size=1024)               │   ║
║  │      │                                │                       │   ║
║  │      ▼                                ▼                       │   ║
║  │  VectorStoreIndex             VectorStoreIndex                │   ║
║  │  [SQL chunks + embeddings]    [Stats chunks + embeddings]     │   ║
║  │      │                                │                       │   ║
║  │      ▼                                ▼                       │   ║
║  │  sql_tool                     stats_tool                      │   ║
║  │  + description                + description                   │   ║
║  └──────────────────────────────────────────────────────────────┘   ║
║                            │           │                             ║
║                            └─────┬─────┘                            ║
║                                  │                                   ║
║  ┌───────────────────────────────▼──────────────────────────────┐   ║
║  │                  QUERY PIPELINE (per question)                │   ║
║  │                                                               │   ║
║  │  User Question                                                │   ║
║  │       │                                                       │   ║
║  │       ▼                                                       │   ║
║  │  ┌────────────────────────────────────────────────────────┐  │   ║
║  │  │              RouterQueryEngine                          │  │   ║
║  │  │                                                        │  │   ║
║  │  │  LLMSingleSelector ────▶ gpt-4o-mini LLM              │  │   ║
║  │  │  "Which tool fits this query?"                         │  │   ║
║  │  │                │                                       │  │   ║
║  │  │         ┌──────┴──────┐                                │  │   ║
║  │  │         │             │                                │  │   ║
║  │  │      sql_tool    stats_tool   (only one selected)      │  │   ║
║  │  │         │             │                                │  │   ║
║  │  │    Vector Search  Vector Search  (only winner runs)    │  │   ║
║  │  │         │                                             │  │   ║
║  │  │    Top-K Chunks                                        │  │   ║
║  │  │         │                                             │  │   ║
║  │  │    LLM Synthesis ────▶ Final Answer                   │  │   ║
║  │  └────────────────────────────────────────────────────────┘  │   ║
║  └──────────────────────────────────────────────────────────────┘   ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

### Document Ingestion — Step by Step

```
  MIT SQL Lecture PDF
  ┌──────────────────────────────────────────────┐
  │  Page 1: "Database Systems Overview..."       │
  │  Page 2: "SQL Transactions: ACID Properties" │
  │  Page 3: "JOIN operations and indexing..."    │
  │  ...15+ pages...                              │
  └──────────────────────────────────────────────┘
                      │
                      ▼ SimpleDirectoryReader.load_data()
  Raw Document Objects (one per page)
                      │
                      ▼ SentenceSplitter(chunk_size=1024)
  ┌──────────────────────────────────────────────┐
  │  Chunk 1 (1024 tokens):                       │
  │  "Database systems store and retrieve data    │
  │   efficiently. SQL (Structured Query Language)│
  │   is the standard language for relational..." │
  ├──────────────────────────────────────────────┤
  │  Chunk 2 (1024 tokens):                       │
  │  "Transactions group multiple SQL operations  │
  │   into a single atomic unit. ACID properties  │
  │   ensure: Atomicity, Consistency, Isolation..."│
  ├──────────────────────────────────────────────┤
  │  Chunk 3 (1024 tokens):                       │
  │  "JOIN operations combine rows from two or    │
  │   more tables based on a related column..."   │
  └──────────────────────────────────────────────┘
                      │
                      ▼ OpenAIEmbedding("text-embedding-3-small")
                        Each chunk → 1536-dimensional vector

  VectorStoreIndex (in-memory)
  ┌──────────────────────────────────────────────┐
  │  chunk_id │ text          │ embedding         │
  │  ─────────┼───────────────┼───────────────── │
  │  sql_001  │ "Database...  │ [0.12, -0.34,...] │
  │  sql_002  │ "Transactions │ [0.45, -0.11,...] │
  │  sql_003  │ "JOIN opera..." │ [0.23, 0.67,...] │
  └──────────────────────────────────────────────┘
```

---

### Router Decision Flow — LLMSingleSelector

```
  User Query: "What are transactions?"
        │
        ▼
  LLMSingleSelector sends to gpt-4o-mini:
  ┌──────────────────────────────────────────────────────────────┐
  │  System: You are a routing assistant. Choose the best tool.  │
  │                                                               │
  │  Available tools:                                             │
  │  [0] sql_tool:                                               │
  │      "Useful for retrieving specific context related          │
  │       to SQL from the SQL lecture."                           │
  │                                                               │
  │  [1] stats_tool:                                             │
  │      "Useful for retrieving specific context related          │
  │       to statistics from the stats handbook."                 │
  │                                                               │
  │  Query: "What are transactions?"                             │
  │                                                               │
  │  Which tool (0 or 1) best answers this query?                │
  └──────────────────────────────────────────────────────────────┘
        │
        ▼ LLM responds: "0"  (sql_tool)
        │
        ▼
  sql_tool selected → VectorStoreIndex (SQL) searched
        │
        ▼
  Query "What are transactions?" → embedding vector
  Cosine similarity search across SQL chunks
  Top-2 chunks returned:
    - Chunk: "Transactions group multiple SQL operations..."
    - Chunk: "ACID properties ensure atomicity..."
        │
        ▼
  LLM synthesizes with retrieved chunks:
  "A transaction in SQL is a sequence of operations that are
   treated as a single unit of work. Transactions follow
   ACID properties: Atomicity, Consistency, Isolation,
   Durability..."
```

---

### LLMSingleSelector vs LLMMultiSelector

```
  LLMSingleSelector (used in this project):
  ──────────────────────────────────────────
  Query: "What are transactions?"
         │
         ▼
  LLM selects: ONE tool only
         │
    ┌────┴────┐
    │sql_tool │     stats_tool  ← skipped entirely
    └────┬────┘
         │
    SQL answer returned

  Best for: Clear, single-topic questions
  Faster:   Only 1 vector search performed
  Cheaper:  Fewer embedding API calls

  ─────────────────────────────────────────────────────────

  LLMMultiSelector (mentioned in project, easy upgrade):
  ──────────────────────────────────────────────────────
  Query: "How do database query optimizers use statistical
          distributions to estimate row counts?"
         │
         ▼
  LLM selects: MULTIPLE tools
         │
    ┌────┴──────────────┐
    │sql_tool           │stats_tool  ← BOTH selected
    └────┬──────────────┴────┬──────
         │                   │
    SQL chunks          Stats chunks
         │                   │
         └────────┬──────────┘
                  │
         Combined synthesis
         "Database optimizers use histogram-based
          statistical models where variance and
          cardinality estimates..."

  Best for: Cross-domain questions spanning multiple docs
  Slower:   N vector searches performed (one per selected tool)
  More complete: Synthesizes from all relevant sources

  ─────────────────────────────────────────────────────────

  Quick upgrade — only one word changes:
  from llama_index.core.selectors import LLMMultiSelector

  query_engine = RouterQueryEngine(
      selector=LLMMultiSelector.from_defaults(), # ← changed
      query_engine_tools=[sql_tool, stats_tool],
      verbose=True
  )
```

---

### How Embeddings Enable Semantic Search

```
  Query: "What are transactions?"
         │
         ▼  text-embedding-3-small
  Query Vector: [0.44, -0.12, 0.87, 0.23, ...]   (1536 dimensions)

                Cosine Similarity Search
                ┌──────────────────────────────────────────┐
                │  Chunk: "Transactions group multiple..."  │
                │  Vector: [0.45, -0.11, 0.85, 0.24, ...]  │
                │  Similarity: 0.97  ← very high ✅          │
                ├──────────────────────────────────────────┤
                │  Chunk: "JOIN operations combine rows..." │
                │  Vector: [0.23, 0.67, 0.11, -0.34, ...]  │
                │  Similarity: 0.31  ← low ❌               │
                ├──────────────────────────────────────────┤
                │  Chunk: "ACID ensures atomicity..."       │
                │  Vector: [0.43, -0.10, 0.82, 0.20, ...]  │
                │  Similarity: 0.93  ← very high ✅          │
                └──────────────────────────────────────────┘

  Top-2 chunks returned → sent to LLM for synthesis
  Key insight: "atomic database operations" (never used the
  word "transaction") would STILL be retrieved because
  the vectors are semantically close
```

---

### Scaling to Many Documents

```
  This Project (2 documents):          Production System (N documents):
  ──────────────────────────            ────────────────────────────────
  sql_tool                              legal_tool
  stats_tool                            finance_tool
                                        hr_policy_tool
  RouterQueryEngine                     product_manual_tool
  LLMSingleSelector                     support_faq_tool
                                        engineering_spec_tool
  Query → 1 of 2 tools                 ...N tools...

                                        RouterQueryEngine
                                        LLMSingleSelector

                                        Query → 1 of N tools

  SAME CODE — just add more tools to the list:
  query_engine_tools=[tool_1, tool_2, ..., tool_N]
```

---

## 📁 Project Structure

```
router-llamaindex/
│
├── Router_LlamaIndex.ipynb          # Main Colab notebook
├── requirements.txt                  # All Python dependencies
├── README.md                         # This file
│
└── data/                             # Auto-created by notebook
    ├── MIT1_264JF13_lect_15.pdf      # SQL lecture (auto-downloaded)
    └── stats_handout.pdf             # Statistics handbook (auto-downloaded)
```

> ⚠️ The `data/` folder and all downloaded PDFs are temporary in Colab. The in-memory VectorStoreIndex is also lost on session restart — see [Limitations](#-limitations) and fixes.

---

## 🛠️ Tech Stack & Tools

| Tool / Library | Version | Purpose |
|---|---|---|
| **LlamaIndex Core** | ≥ 0.11.0 | Framework — RAG pipeline, routing, indexing |
| **llama-index-llms-openai** | ≥ 0.2.0 | OpenAI LLM integration (gpt-4o-mini) |
| **llama-index-embeddings-openai** | ≥ 0.2.0 | OpenAI embedding integration |
| **OpenAI** | ≥ 1.30.0 | API access — LLM + embeddings |
| **SimpleDirectoryReader** | built-in | PDF loading and text extraction |
| **SentenceSplitter** | built-in | Sentence-aware text chunking |
| **VectorStoreIndex** | built-in | In-memory vector store |
| **RouterQueryEngine** | built-in | Multi-tool routing orchestrator |
| **LLMSingleSelector** | built-in | LLM-based single-tool selector |
| **Python** | 3.10+ | Runtime |
| **Google Colab** | — | Cloud execution environment |

---

### Why LlamaIndex for RAG?

LlamaIndex was **built specifically for RAG**. It has the most comprehensive, production-ready RAG tooling of any framework:

| Feature | LlamaIndex | LangChain | Phidata |
|---|---|---|---|
| Built-in Router | ✅ Native | ⚠️ Manual | ❌ |
| Multiple selectors | ✅ 4+ types | ❌ | ❌ |
| SentenceSplitter | ✅ Native | ⚠️ Basic | ❌ |
| VectorStoreIndex | ✅ 20+ backends | ⚠️ 15+ backends | ✅ LanceDB |
| QueryEngineTool | ✅ Native | ❌ | ❌ |
| Global Settings | ✅ One-line config | ❌ | ❌ |
| Production RAG | ✅ Best-in-class | ⚠️ | ⚠️ |

### Why `text-embedding-3-small`?

OpenAI's `text-embedding-3-small` is used to convert text chunks and queries into vectors:

| Model | Dimensions | Cost | Speed | Quality |
|---|---|---|---|---|
| `text-embedding-3-small` | 1536 | Cheapest | Fastest | Good |
| `text-embedding-3-large` | 3072 | 3× more | Slower | Best |
| `text-embedding-ada-002` | 1536 | Medium | Medium | Legacy |

`text-embedding-3-small` is the **best value** — excellent quality at the lowest cost, ideal for this project's document scale.

### Why `SentenceSplitter` over basic splitting?

```
Basic character splitting (naive):
"Transactions ensure atomicity. This means all operations
 succeed or|"  ← splits mid-sentence
"all fail together. This property is called..."

SentenceSplitter (smart):
"Transactions ensure atomicity. This means all operations
 succeed or all fail together. This property is called
 atomicity."  ← respects sentence boundaries

Result: Better context preservation → better retrieval quality
```

### Why `LLMSingleSelector`?

The Router uses a real LLM call (gpt-4o-mini) to decide which tool to use. This is more accurate than:
- **Keyword matching** — misses synonyms ("variance" vs "spread")
- **Embedding similarity** — comparing query to tool descriptions is less precise
- **Rule-based routing** — too rigid, breaks with new question phrasings

The LLM genuinely **understands** what each tool is for and what the query is asking.

---

## 🔍 Component Deep Dive

### 1. Global Settings

```python
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

Settings.llm = OpenAI(model="gpt-4o-mini")
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small")
```

`Settings` is LlamaIndex's **global configuration object**. Setting `llm` and `embed_model` here means every component — the QueryEngine, the Selector, the VectorStoreIndex — automatically uses these without you needing to pass them explicitly everywhere.

**What each setting controls:**

| Setting | Used by | What happens without it |
|---|---|---|
| `Settings.llm` | RouterQueryEngine, QueryEngine synthesis | Defaults to OpenAI gpt-3.5-turbo if API key set |
| `Settings.embed_model` | VectorStoreIndex (during indexing + querying) | Defaults to text-embedding-ada-002 |

---

### 2. SimpleDirectoryReader

```python
documents = SimpleDirectoryReader(
    input_files=["/content/data/my_file.pdf"]
).load_data()
```

`SimpleDirectoryReader` handles loading documents from disk. It:
- Auto-detects file type (PDF, TXT, DOCX, CSV, etc.)
- Extracts raw text using appropriate parsers
- Returns a list of `Document` objects (one per page for PDFs)
- Can load an **entire directory**: `SimpleDirectoryReader("./data/").load_data()`

---

### 3. SentenceSplitter

```python
splitter = SentenceSplitter(chunk_size=1024)
nodes = splitter.get_nodes_from_documents(documents)
```

`SentenceSplitter` cuts documents into chunks while respecting sentence boundaries:

```
chunk_size=1024:  Each chunk ≤ 1024 tokens  (~750 words)

Too large (e.g., 4096):
  → Fewer, broader chunks
  → Less precise retrieval (irrelevant sentences included)
  → Fewer embedding API calls (cheaper)

Too small (e.g., 128):
  → Many tiny chunks
  → More precise retrieval but loses surrounding context
  → More embedding API calls (more expensive)

1024 is the sweet spot for most technical documents
```

Adding overlap prevents losing context at chunk boundaries:
```python
splitter = SentenceSplitter(
    chunk_size=1024,
    chunk_overlap=200   # last 200 tokens of chunk N are also the first of chunk N+1
)
```

---

### 4. VectorStoreIndex

```python
vector_index = VectorStoreIndex(nodes)
vector_query_engine = vector_index.as_query_engine()
```

`VectorStoreIndex` takes text chunks (nodes) and:
1. Sends each chunk to the embedding model → gets a vector
2. Stores (chunk, vector) pairs in memory
3. On query: embeds the query, computes cosine similarity, returns top-K chunks

The default `as_query_engine()` uses:
- `similarity_top_k=2` — retrieves the 2 most similar chunks
- Response mode: `compact` — combines chunks and synthesizes with LLM

---

### 5. QueryEngineTool

```python
sql_tool = QueryEngineTool.from_defaults(
    query_engine=load_sql(),
    description="Useful for retrieving specific context related to SQL from the SQL lecture."
)
```

`QueryEngineTool` is the **bridge** between the QueryEngine and the Router. It wraps a query engine and adds metadata the Router uses to make decisions:

- `query_engine` — the actual search and synthesis system
- `description` — plain English description of what this tool knows about

**The description is the single most important parameter.** The Router LLM reads it to decide when to use this tool. Write it to be specific:

```python
# ❌ Too vague — router may pick wrong tool
description="Answers questions about the document."

# ✅ Specific — router picks correctly every time
description=(
    "Useful for retrieving specific context about SQL databases, "
    "including transactions, ACID properties, JOIN operations, "
    "indexing, query optimization, and relational database design. "
    "Based on MIT's database systems lecture notes."
)
```

---

### 6. RouterQueryEngine + LLMSingleSelector

```python
query_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[sql_tool, stats_tool],
    verbose=True
)
```

`RouterQueryEngine` orchestrates the full routing pipeline:
1. Receives user query
2. Passes query + tool descriptions to `selector`
3. Selector returns index/indices of selected tool(s)
4. Runs the query against selected tool(s)
5. Returns the synthesized response

`LLMSingleSelector` uses a dedicated LLM call (not the main synthesis LLM) to pick exactly **one** tool. It formats the selection as a structured prompt and parses the LLM's response to get a tool index.

`verbose=True` prints the routing decision:
```
> Selecting query engine 0: "Useful for retrieving specific context related to SQL..."
```

---

## 🔀 Selector Types — Single vs Multi

LlamaIndex provides **4 selector types**:

| Selector | Tools selected | How it decides | Best for |
|---|---|---|---|
| `LLMSingleSelector` | Exactly 1 | LLM call | Clear single-topic queries |
| `LLMMultiSelector` | 1 or more | LLM call | Cross-domain queries |
| `EmbeddingSingleSelector` | Exactly 1 | Embedding similarity | High-volume, cost-sensitive |
| `EmbeddingMultiSelector` | 1 or more | Embedding similarity | High-volume, cross-domain |

### Using LLMMultiSelector (one-line upgrade)

```python
from llama_index.core.selectors import LLMMultiSelector

query_engine = RouterQueryEngine(
    selector=LLMMultiSelector.from_defaults(),  # ← only change
    query_engine_tools=[sql_tool, stats_tool],
    verbose=True
)

# Now cross-domain queries work:
response = query_engine.query(
    "How do database query optimizers use statistical models?"
)
# → Selects BOTH tools, retrieves from both, synthesizes combined answer
```

### Using EmbeddingSingleSelector (no LLM call for routing)

```python
from llama_index.core.selectors import EmbeddingSingleSelector

query_engine = RouterQueryEngine(
    selector=EmbeddingSingleSelector.from_defaults(),  # cheaper, faster
    query_engine_tools=[sql_tool, stats_tool],
    verbose=True
)
# Routing decision uses embedding similarity — no extra LLM call
# Slightly less accurate than LLMSingleSelector but 40% cheaper per query
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher
- An [OpenAI API key](https://platform.openai.com/api-keys)
- pip

### Step 1: Clone the repository
```bash
git clone https://github.com/your-username/router-llamaindex.git
cd router-llamaindex
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Download the PDFs
```bash
mkdir data && cd data

# SQL lecture from MIT OCW
wget https://ocw.mit.edu/courses/1-264j-database-internet-and-systems-integration-technologies-fall-2013/d549b3ecf40310a93fec5da29a293fd5_MIT1_264JF13_lect_15.pdf

# Statistics handbook from MIT
wget https://web.mit.edu/~csvoss/Public/usabo/stats_handout.pdf
```

### Step 4: Set your API key
```bash
echo "OPENAI_API_KEY=sk-your-key-here" > .env
```

### Step 5: Run the notebook
```bash
jupyter notebook Router_LlamaIndex.ipynb
```

---

## ☁️ Running on Google Colab

### Step 1: Upload the notebook
Go to [colab.research.google.com](https://colab.research.google.com) → File → Upload Notebook

### Step 2: Add your OpenAI key to Colab Secrets
1. Click the 🔑 **Secrets** icon in the left sidebar
2. Click **+ Add new secret**
3. Name: `OpenAI` | Value: your OpenAI API key
4. Toggle **Notebook access** ON

### Step 3: Run all cells
Runtime → Run all (`Ctrl+F9`)

> ⏱️ **First-time indexing takes 1–3 minutes** — both PDFs must be downloaded, split into chunks, and embedded via OpenAI's API. Subsequent queries are fast (~2–5 seconds each).

### Step 4: Query the engine
```python
# SQL-related query
response = query_engine.query("What are transactions?")
print(response)

# Stats-related query
response = query_engine.query("What is variance?")
print(response)
```

---

## ⚙️ Configuration & Customization

### Add Your Own Documents
```python
def load_my_document():
    documents = SimpleDirectoryReader(
        input_files=["path/to/my_document.pdf"]
    ).load_data()
    splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)
    nodes = splitter.get_nodes_from_documents(documents)
    vector_index = VectorStoreIndex(nodes)
    return vector_index.as_query_engine()

my_tool = QueryEngineTool.from_defaults(
    query_engine=load_my_document(),
    description="Useful for questions about [describe what your document covers]."
)

# Add to the router
query_engine = RouterQueryEngine(
    selector=LLMSingleSelector.from_defaults(),
    query_engine_tools=[sql_tool, stats_tool, my_tool],  # ← add here
    verbose=True
)
```

### Adjust Retrieval Quality
```python
# Retrieve more chunks for richer context (default is 2)
vector_query_engine = vector_index.as_query_engine(similarity_top_k=5)

# Add chunk overlap to avoid cutting context at boundaries
splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=200)

# Use a more powerful LLM for synthesis
Settings.llm = OpenAI(model="gpt-4o")          # higher quality
Settings.llm = OpenAI(model="gpt-3.5-turbo")   # lower cost
```

### Switch to Embedding-Based Routing (No Extra LLM Call)
```python
from llama_index.core.selectors import EmbeddingSingleSelector

query_engine = RouterQueryEngine(
    selector=EmbeddingSingleSelector.from_defaults(),
    query_engine_tools=[sql_tool, stats_tool],
    verbose=True
)
# Routing via embedding similarity — faster and cheaper but slightly less accurate
```

---

## 📄 Sample Outputs

### Query 1: SQL Domain Question
```
Input:   "What are transactions?"
Routing: > Selecting query engine 0: sql_tool
         (LLM chose SQL tool because query mentions "transactions")

Output:
"A transaction in a database system is a sequence of one or
more SQL operations that are treated as a single unit of work.
Transactions follow the ACID properties:

- **Atomicity**: All operations succeed or all fail together
- **Consistency**: The database remains in a valid state
- **Isolation**: Concurrent transactions don't interfere
- **Durability**: Committed changes persist even after failures

Transactions use BEGIN, COMMIT, and ROLLBACK statements to
control their execution boundaries."
```

### Query 2: Statistics Domain Question
```
Input:   "What is variance?"
Routing: > Selecting query engine 1: stats_tool
         (LLM chose Stats tool because query asks about variance)

Output:
"Variance is a statistical measure that describes how spread
out values in a dataset are from their mean. It is calculated
as the average of the squared differences from the mean:

  Var(X) = E[(X - μ)²]

A **low variance** means data points are clustered closely
around the mean, while a **high variance** indicates that
data points are spread widely. The square root of variance
is called the standard deviation."
```

### Query 3: Wrong Domain (Router Catches It)
```
Input:   "What is the capital of France?"
Routing: > Selecting query engine 0 or 1 (best available match)
         Note: Neither tool is ideal, but the router picks the
         closest match based on tool descriptions.

Output:
"Based on the available documents (SQL lecture and Statistics
handbook), I cannot find information about the capital of France.
The available knowledge bases cover SQL databases and statistics."
```

---

## ⚠️ Limitations

### 1. VectorStoreIndex is In-Memory — Lost on Restart
**What happens:** Both `VectorStoreIndex` objects are built in RAM. When the Colab session ends or the kernel restarts, all indexed data is permanently gone. You must re-run `pdf_knowledge_base.load()` from scratch every session.

**Impact:** Each re-indexing session makes N × (number of chunks) embedding API calls — costing both time and money.

---

### 2. LLMSingleSelector Cannot Query Multiple Documents Simultaneously
**What happens:** `LLMSingleSelector` picks exactly **one** tool per query. If a user asks a cross-domain question like *"How do database systems use statistical models for query optimization?"*, the router picks one document and ignores the other — giving an incomplete answer.

---

### 3. No Chunk Overlap — Context Lost at Boundaries
**What happens:** `SentenceSplitter(chunk_size=1024)` with no `chunk_overlap` creates chunks where the end of one chunk and the start of the next share no content. If a key concept spans a chunk boundary, retrieval may miss half of it.

---

### 4. No Conversation Memory
**What happens:** Every call to `query_engine.query()` is stateless. The router has no memory of previous questions. Follow-up questions like "Can you explain more about the first point?" fail because the router has no context of what "the first point" referred to.

---

### 5. Tool Descriptions are Brief and Generic
**What happens:** The current descriptions (`"Useful for retrieving specific context related to SQL..."`) are minimal. For borderline questions that could belong to either domain, the LLM may route incorrectly because the descriptions don't clearly define the boundary.

---

### 6. LLM Routing Adds Latency and Cost to Every Query
**What happens:** `LLMSingleSelector` makes a dedicated LLM API call (on top of the synthesis call) for every query — just to decide which tool to use. For a simple query, this doubles the number of API calls.

---

### 7. Downloaded PDFs are Temporary on Colab
**What happens:** `wget` downloads files to `/content/data/` which is part of Colab's ephemeral filesystem. Both PDFs vanish when the session ends, requiring re-download every time.

---

### 8. Fixed `similarity_top_k=2` — May Miss Relevant Chunks
**What happens:** The default `as_query_engine()` retrieves only the top-2 most similar chunks. For complex questions requiring broader context (spanning many sections of a document), 2 chunks is insufficient — the answer may be incomplete or missing key details.

---

### 9. No Evaluation — No Way to Measure Routing Accuracy
**What happens:** There is no mechanism to measure whether the router is picking the correct tool or whether the retrieved chunks actually answer the question. In production, you need metrics to catch routing errors.

---

### 10. Only Supports PDFs by Default
**What happens:** `SimpleDirectoryReader` does support multiple formats, but this project only downloads and indexes PDF files. Text files, Word documents, web pages, and other formats are not demonstrated.

---

## 🔧 How Limitations Can Be Resolved

### Fix 1: Persist VectorStoreIndex to Disk with ChromaDB
```python
# pip install chromadb llama-index-vector-stores-chroma
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

# Create a persistent ChromaDB client
chroma_client = chromadb.PersistentClient(path="./chroma_db")

def build_persistent_index(nodes, collection_name):
    chroma_collection = chroma_client.get_or_create_collection(collection_name)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    # If collection already has data, this is instant (no re-embedding)
    return VectorStoreIndex(nodes, storage_context=storage_context)

# Now your index survives restarts!
sql_index = build_persistent_index(sql_nodes, "sql_collection")
```

---

### Fix 2: Enable Multi-Document Queries with LLMMultiSelector
```python
from llama_index.core.selectors import LLMMultiSelector

query_engine = RouterQueryEngine(
    selector=LLMMultiSelector.from_defaults(),   # ← one word change
    query_engine_tools=[sql_tool, stats_tool],
    verbose=True
)

# Cross-domain questions now work:
response = query_engine.query(
    "How do database systems use statistical distributions for optimization?"
)
# → Both tools selected → comprehensive combined answer
```

---

### Fix 3: Add Chunk Overlap to Preserve Context
```python
splitter = SentenceSplitter(
    chunk_size=1024,
    chunk_overlap=200    # ← 200 tokens shared between adjacent chunks
)
nodes = splitter.get_nodes_from_documents(documents)
# No more lost context at chunk boundaries
```

---

### Fix 4: Add Conversation Memory
```python
from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.chat_engine import CondensePlusContextChatEngine

# Wrap the query engine in a chat engine with memory
chat_engine = CondensePlusContextChatEngine.from_defaults(
    retriever=vector_index.as_retriever(),
    memory=ChatMemoryBuffer.from_defaults(token_limit=3000),
    llm=Settings.llm,
    verbose=True
)

# Now supports follow-up questions
response = chat_engine.chat("What are transactions?")
response = chat_engine.chat("Can you give an example?")  # remembers context
```

---

### Fix 5: Write Richer Tool Descriptions
```python
sql_tool = QueryEngineTool.from_defaults(
    query_engine=load_sql(),
    description=(
        "Useful for answering questions about SQL and relational databases. "
        "Topics covered include: SQL syntax, transactions, ACID properties "
        "(Atomicity, Consistency, Isolation, Durability), JOIN operations, "
        "query optimization, indexing strategies, database normalization, "
        "and systems integration. Source: MIT 1.264J lecture notes."
    ),
)

stats_tool = QueryEngineTool.from_defaults(
    query_engine=load_stats(),
    description=(
        "Useful for answering questions about statistics and probability. "
        "Topics covered include: mean, median, mode, variance, standard "
        "deviation, probability distributions (normal, binomial, Poisson), "
        "hypothesis testing, confidence intervals, regression analysis, "
        "and statistical inference. Source: MIT statistics handbook."
    ),
)
```

---

### Fix 6: Use EmbeddingSingleSelector to Reduce API Calls
```python
from llama_index.core.selectors import EmbeddingSingleSelector

# No LLM call for routing — uses embedding similarity instead
query_engine = RouterQueryEngine(
    selector=EmbeddingSingleSelector.from_defaults(),
    query_engine_tools=[sql_tool, stats_tool],
    verbose=True
)
# Each query now costs 1 LLM call (synthesis) instead of 2 (routing + synthesis)
```

---

### Fix 7: Mount Google Drive to Persist PDFs on Colab
```python
from google.colab import drive
drive.mount('/content/drive')

# Download once, store to Drive
! wget -O /content/drive/MyDrive/rag_data/sql_lecture.pdf \
    "https://ocw.mit.edu/..."

# Load from Drive on subsequent sessions
documents = SimpleDirectoryReader(
    input_dir="/content/drive/MyDrive/rag_data/"
).load_data()
```

---

### Fix 8: Increase `similarity_top_k` for Richer Context
```python
# Retrieve more chunks for complex questions
vector_query_engine = vector_index.as_query_engine(
    similarity_top_k=5,           # retrieve top 5 chunks (default: 2)
    response_mode="tree_summarize" # better for longer synthesized answers
)
```

---

### Fix 9: Add RAG Evaluation with RAGAS
```python
# pip install ragas
from ragas import evaluate
from ragas.metrics import (
    faithfulness,          # Is the answer grounded in retrieved chunks?
    answer_relevancy,      # Does the answer address the question?
    context_precision,     # Are retrieved chunks actually relevant?
    context_recall         # Were all relevant chunks retrieved?
)

results = evaluate(
    dataset=your_eval_dataset,  # questions, answers, retrieved contexts
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall]
)
print(results)
```

---

## 📚 Key Concepts for Beginners

### What is RAG?
**RAG (Retrieval-Augmented Generation)** is a technique that gives an LLM access to external documents. Instead of relying only on its training data, the LLM retrieves relevant text from your documents and uses that as context for its answer. This makes answers more accurate, current, and grounded in your specific knowledge base.

### What is a Vector Store?
A vector store is a database optimised for storing and searching **embedding vectors**. Instead of matching keywords, it finds text by semantic similarity — `"transactions"` will match `"atomic operations"` because they have similar meanings, even though they share no words.

### What is an Embedding?
An embedding is a **numerical representation of text meaning**. The OpenAI `text-embedding-3-small` model converts any text into a list of 1536 numbers. Texts with similar meanings produce similar number lists. This is what powers semantic search — the engine compares number lists (vectors) instead of text strings.

### What is Chunking?
PDFs are too long to fit in an LLM's context window whole. **Chunking** splits them into smaller pieces called chunks. Only the chunks most relevant to the query are retrieved — not the whole document.

### What is the Router?
The Router is a **dispatcher**. Before searching any document, it reads the user's question and decides *which* document to search. It's like a librarian who points you to the right shelf before you start reading.

### What is Cosine Similarity?
Cosine similarity measures how **similar two vectors are** — a value from -1 (opposite) to 1 (identical). When you query a vector store, your query is embedded into a vector and compared to every stored chunk vector. The chunks with the highest cosine similarity (closest meaning) are returned.

### What does `verbose=True` show?
With `verbose=True`, the router prints:
```
> Selecting query engine 0: "Useful for retrieving specific context related to SQL..."
```
This tells you which tool was selected and why — essential for debugging routing errors.

---

## ⚖️ LlamaIndex Router vs Other Routing Approaches

| Approach | How routing works | Accuracy | Speed | Cost |
|---|---|---|---|---|
| **LLMSingleSelector** (this project) | LLM reads descriptions, picks one | ⭐⭐⭐⭐⭐ | Medium | Higher |
| **LLMMultiSelector** | LLM reads descriptions, picks multiple | ⭐⭐⭐⭐⭐ | Slower | Higher |
| **EmbeddingSingleSelector** | Embedding similarity to descriptions | ⭐⭐⭐⭐ | Fast | Lower |
| **LangGraph conditional edges** | Python function or LLM decides | ⭐⭐⭐⭐ | Fast | Lower |
| **Keyword rules** | If "sql" in query → sql_tool | ⭐⭐ | Fastest | Free |
| **Manual routing** | User specifies which index | ⭐ | — | Free |

---

## 🚀 What to Build Next

### Level 1 — Strengthen This Project
```python
# Add 3 more MIT OCW lecture PDFs to build a richer knowledge base
documents = SimpleDirectoryReader("./data/").load_data()  # loads ALL PDFs in folder
```

### Level 2 — Add Persistent Storage
```python
# Use ChromaDB so you never re-index the same PDFs again
import chromadb
client = chromadb.PersistentClient(path="./db")
```

### Level 3 — Add Multi-Selector for Cross-Domain Questions
```python
from llama_index.core.selectors import LLMMultiSelector
selector = LLMMultiSelector.from_defaults()
```

### Level 4 — Add a Chat Interface with Memory
```python
from llama_index.core.chat_engine import CondensePlusContextChatEngine
chat_engine = CondensePlusContextChatEngine.from_defaults(...)
```

### Level 5 — Build a Gradio UI
```python
import gradio as gr

def chat(message, history):
    response = query_engine.query(message)
    return str(response)

gr.ChatInterface(chat, title="Multi-Document RAG Router").launch()
```

---

## 🤝 Contributing

Ideas for extending this project:

- 📄 Add more domain documents (law, medicine, engineering)
- 💾 Add ChromaDB or LanceDB for persistent indexing
- 🔀 Switch to `LLMMultiSelector` for cross-domain questions
- 💬 Add a `ChatEngine` wrapper for conversation memory
- 📊 Add RAGAS evaluation to measure routing and retrieval quality
- 🖥️ Build a Gradio or Streamlit UI for interactive querying
- ⚡ Add `EmbeddingSingleSelector` as a cost-saving option
- 📦 Support more document types: DOCX, HTML, CSV, Markdown

To contribute:
```bash
git checkout -b feature/add-persistent-chromadb
git commit -m "Add ChromaDB backend to persist vector indexes across sessions"
git push origin feature/add-persistent-chromadb
# Then open a Pull Request on GitHub
```

---

## 🙏 Acknowledgements

- [LlamaIndex](https://docs.llamaindex.ai/) — for the best-in-class RAG and routing framework
- [OpenAI](https://openai.com/) — for gpt-4o-mini and text-embedding-3-small
- [MIT OpenCourseWare](https://ocw.mit.edu/) — for the freely available SQL lecture PDF
- [MIT](https://web.mit.edu/~csvoss/Public/usabo/stats_handout.pdf) — for the statistics handbook

---

*Built with ❤️ using LlamaIndex and OpenAI*
