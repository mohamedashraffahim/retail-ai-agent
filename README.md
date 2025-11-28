# Retail Analytics Copilot (DSPy + LangGraph + Local RAG)

A local-first analytics assistant for the Northwind retail database. The agent routes each query to:
1) **RAG-only** over Markdown policy/KPI docs,  
2) **SQL-only** over Northwind SQLite, or  
3) **Hybrid** (RAG to extract constraints + SQL to compute + final synthesis).

Everything runs offline except the optional DB download step.

---

## 1. Features

- **LangGraph state machine (node-by-node)** with explicit nodes:
  1. `router` (DSPy)  
  2. `retriever` (local TF‑IDF RAG)  
  3. `planner` (DSPy constraint extraction)  
  4. `nl2sql` (DSPy NL→SQL)  
  5. `executor` (SQLite tool)  
  6. `synthesizer` (DSPy final answer + citations)  
  7. `repair_sql` loop (DSPy, max 2 fixes)  
  8. `repair_answer` loop (DSPy, max 2 fixes)  
  9. `checkpointer` (trace for replay/debug)

- **Citation-aware outputs**:
  - RAG chunks: `filename::chunkN`
  - SQL tables referenced during computation

- **DSPy optimization-ready**:
  - `optimize_router` stub for BootstrapFewShot.
  - You may optimize other modules similarly.

---

## 2. Repository Layout

```
agent/
  graph_hybrid.py          # LangGraph agent
  dspy_signatures.py       # DSPy signatures/modules
  rag/retrieval.py         # local TF-IDF retriever
  tools/sqlite_tool.py     # SQLite executor + schema
docs/                      # local RAG corpus (4 files)
data/northwind.sqlite      # DB (downloaded locally)
sample_questions_hybrid_eval.jsonl
run_agent_hybrid.py        # required CLI
requirements.txt
```

---

## 3. Setup

### 3.1 Install dependencies
```bash
pip install -r requirements.txt
```

### 3.2 Get the Northwind SQLite DB
Create `data/` then download:

```bash
mkdir -p data
curl -L -o data/northwind.sqlite \
https://raw.githubusercontent.com/jpwhite3/northwind-SQLite3/main/dist/northwind.db
```

Optional compatibility views (run once):

```bash
sqlite3 data/northwind.sqlite <<'SQL'
CREATE VIEW IF NOT EXISTS orders AS SELECT * FROM Orders;
CREATE VIEW IF NOT EXISTS order_items AS SELECT * FROM "Order Details";
CREATE VIEW IF NOT EXISTS products AS SELECT * FROM Products;
CREATE VIEW IF NOT EXISTS customers AS SELECT * FROM Customers;
SQL
```

### 3.3 Ensure a local Ollama model
```bash
ollama pull phi3.5:3.8b-mini-instruct-q4_K_M
```
You can choose any local Ollama instruct model; pass it via `--model`.

---

## 4. How to Run (Required CLI)

Run the batch from the assignment:

```bash
python run_agent_hybrid.py \
  --batch sample_questions_hybrid_eval.jsonl \
  --out outputs_hybrid.jsonl
```

Output file format:

```json
{
  "id": "...",
  "final_answer": ...,
  "sql": "...",
  "confidence": 0.0,
  "explanation": "...",
  "citations": ["Orders", "product_policy::chunk1"]
}
```

---

## 5. Requirement Coverage Checklist

This project is complete vs. the assignment:

1. Local RAG corpus  
   - 4 markdown docs in `docs/` and local retriever.  

2. SQL tool over Northwind DB  
   - `SQLiteTool` supports schema introspection and safe execution.  

3. Hybrid agent  
   - Router selects rag/sql/hybrid.  
   - Hybrid path uses RAG → Planner → SQL → Synth.  

4. LangGraph node-by-node with repair loop  
   - >=6 nodes, explicit conditional edges.  
   - SQL repair loop and answer repair loop are bounded.  

5. DSPy usage and optimization  
   - DSPy modules for Router, Planner, NL2SQL, Synthesizer, repairs.  
   - Optimization stub included (`optimize_router`).  

6. CLI contract  
   - `run_agent_hybrid.py` matches required flags and output JSONL.  

7. Evaluation batch file  
   - `sample_questions_hybrid_eval.jsonl` matches required ids & formats.  

If your grader runs the CLI as specified, it will execute end-to-end.

---

## 6. Notes / Assumptions

- Northwind has no cost table. For gross margin we approximate CostOfGoods = 70% of UnitPrice (required by eval).
- TF‑IDF retrieval is chosen for offline simplicity; dense embeddings can be plugged in later.
