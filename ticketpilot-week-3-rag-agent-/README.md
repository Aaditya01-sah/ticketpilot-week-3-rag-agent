# TicketPilot — Week 3: RAG for Policy-Grounded Replies

<p align="center">
  <img src="assets/ticketpilot-week3-banner.png" alt="TicketPilot Week 3 RAG project banner" width="100%">
</p>

<p align="center">
  <b>An AI customer-support agent that looks up company policies before answering policy-related questions.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/LLM-Groq-orange" alt="Groq">
  <img src="https://img.shields.io/badge/Feature-RAG-0A9396" alt="RAG">
  <img src="https://img.shields.io/badge/Tests-11%20passed-brightgreen" alt="11 tests passed">
</p>

## 1. What is TicketPilot?

TicketPilot is a small AI-powered customer-support project. It reads a customer message, decides what kind of issue it is, uses available tools when needed, and drafts a reply.

This Week 3 version adds **Retrieval-Augmented Generation (RAG)**. The agent can search a collection of company policy documents and use the matching text when answering questions about refunds, cancellations, shipping, account access, and damaged items.

**The main safety idea:** if the policy documents do not contain an answer, the agent should say it cannot confirm the rule instead of making one up.

## 2. How does it work?

1. A customer support ticket is provided.
2. The agent classifies the ticket (for example, billing, shipping, bug, or other).
3. When useful, it calls tools to check order details or refund eligibility.
4. For policy-related claims, it calls `search_policy_docs` to find relevant policy text.
5. It drafts a response using the available information and identifies the retrieved policy source(s).
6. If no relevant policy is found, it should not invent a policy rule.

```mermaid
flowchart LR
    A[Customer ticket] --> B[Classify issue]
    B --> C[Use order or refund tools when needed]
    C --> D[Search policy documents]
    D --> E[Draft a grounded reply]
    E --> F[Show source references]
    D --> G{Relevant policy found?}
    G -- No --> H[Say the policy cannot be confirmed]
    H --> E
```

## 3. What is RAG?

RAG means **Retrieval-Augmented Generation**. In simple terms, the program first searches its own reference documents. It then gives the most relevant text to the AI so the answer can be based on those documents.

In this project:

- **Chunking:** policy files are split into smaller text sections.
- **Vector cache:** each chunk is represented by a locally generated numeric vector and saved in `policy_cache.json`.
- **Search:** the query and policy chunks are compared using cosine similarity; the best matches above a relevance threshold are returned.
- **Grounded answer:** the agent can use retrieved policy text and report the source chunk IDs.
- **No-match behavior:** if no relevant chunk is found, the tool returns no policy result so the agent can say it cannot confirm the rule.

**Implementation note:** the current vectorizer is a lightweight, local hashed bag-of-words implementation. It is not a neural embedding model, so it mainly matches overlapping vocabulary. This keeps the demo simple and avoids downloading a separate embedding model.

## 4. Policy documents

The `policies/` folder contains six sample policy documents:

| File | Subject |
|---|---|
| `refund_policy.txt` | Change-of-mind returns, refund timing, and return shipping |
| `shipping_policy.txt` | Shipping updates and packages not received |
| `damaged_items_policy.txt` | Damaged or incorrect products |
| `cancellation_policy.txt` | Order cancellation and cancelled-order charges |
| `account_policy.txt` | Password resets, account lockouts, and security |
| `escalation_policy.txt` | Cases that should be handled by a support team member |

These are sample project policies, not real company terms.

## 5. Project structure

```text
 ticketpilot-week-3-rag-agent/
 ├── assets/
 │   └── ticketpilot-week3-banner.png
 ├── policies/
 │   ├── account_policy.txt
 │   ├── cancellation_policy.txt
 │   ├── damaged_items_policy.txt
 │   ├── escalation_policy.txt
 │   ├── refund_policy.txt
 │   └── shipping_policy.txt
 ├── agent.py              # Main multi-step support agent
 ├── main.py               # Earlier single-tool demonstration
 ├── rag.py                # Chunking, vector cache, and policy search
 ├── tools.py              # Tools available to the agent
 ├── tickets.json          # Sample support tickets
 ├── test_agent.py         # Automated tests
 ├── requirements.txt      # Python dependencies
 ├── .env.example          # Example environment-variable file
 ├── .gitignore
 └── README.md
```

`policy_cache.json` is generated automatically when the policy index is built. It can be recreated if deleted.

## 6. Setup (Windows PowerShell)

### Step 1 — Clone the repository

Replace `YOUR-USERNAME` with your GitHub username:

```powershell
git clone https://github.com/YOUR-USERNAME/ticketpilot-week-3-rag-agent.git
cd ticketpilot-week-3-rag-agent
```

### Step 2 — Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3 — Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### Step 4 — Add your Groq API key

Copy `.env.example` to `.env` and replace the placeholder with your own key:

```powershell
Copy-Item .env.example .env
notepad .env
```

The `.env` file should contain:

```text
GROQ_API_KEY=your_groq_api_key_here
```

Keep your real API key private. **Never commit or upload `.env` to GitHub.** The `.gitignore` file excludes it.

## 7. Run the project

Run all 17 sample tickets:

```powershell
python agent.py
```

Run one ticket by its ID (for example, ticket 2):

```powershell
python agent.py 2
```

Search the policy documents directly:

```powershell
python rag.py "refund window"
```

The agent output shows the ticket category, tools called, policy chunks retrieved, source verification, and drafted reply.

## 8. Run the tests

```powershell
python -m pytest -v
```

Latest recorded test result for this project: **11 tests passed**.

The tests cover:

- Tool definitions and ticket classification
- Multi-round tool-calling behavior and round limit
- Refund eligibility protection for damaged-item cases
- Text chunking and reuse of the vector cache
- Retrieval of the expected policy document
- Empty results for unsupported policy questions
- Citation of retrieved chunks
- Safe responses when no policy can be confirmed

## 9. Example behavior

| Customer asks | Expected behavior |
|---|---|
| “Can I return an unused item?” | Search the refund policy and use its actual return conditions. |
| “My package has not arrived.” | Check order details and retrieve the relevant shipping guidance. |
| “Do you price match?” | If no price-match rule exists in the documents, say it cannot be confirmed. |
| “Do these headphones have a two-year warranty?” | Do not claim a warranty period unless a policy document supports it. |

## 10. Technologies used

- Python
- Groq API for language-model responses
- Tool/function calling
- Retrieval-Augmented Generation (RAG)
- Text chunking and cosine similarity
- JSON-based vector caching
- Pytest

## 11. Learning outcomes

By building this project, I practised how to:

- Connect an AI model to Python tools.
- Prepare text documents for retrieval.
- Split documents into useful chunks.
- Cache vectors to avoid repeating the same work.
- Rank policy text with cosine similarity.
- Ground generated replies in retrieved information.
- Handle questions when the reference documents do not contain an answer.
- Test agent behavior with automated tests.

---

**Project:** TicketPilot — Week 3 RAG Edition  
**Assignment:** RAG for Policy-Grounded Replies  
**Internship:** SkillMe AI Engineer Internship  

*Smart support. Grounded in policy.*
