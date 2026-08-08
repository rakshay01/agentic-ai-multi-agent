# Agentic AI Suite

Three small, independent agentic AI applications built on a shared, **from-scratch** agent orchestration core — no LangChain, LlamaIndex, or AutoGen. Everything an agent does (deciding to call a tool, executing it, feeding the result back, deciding when it's done) is plain, readable Python in `core/agent.py`.

Built to explore: autonomous multi-step task execution, tool use, and LLM orchestration, using [Groq](https://groq.com) for fast LLM inference.

## Why no framework?

Frameworks are great in production, but they hide exactly the mechanics I wanted to actually understand and be able to explain: how tool schemas get sent to the model, how a tool call gets parsed and routed to real code, how results get threaded back into the conversation, and how the loop knows when to stop. This repo is ~350 lines of orchestration code total (`core/`), and every one of those lines is inspectable.

## Architecture

```
                     ┌─────────────────────┐
                     │   core/agent.py      │  <- ReAct-style loop:
                     │   Agent.run(task)     │     ask LLM -> tool call? -> execute -> repeat
                     └─────────┬────────────┘
                               │ uses
                     ┌─────────▼────────────┐
                     │   core/tools.py       │  <- Tool + ToolRegistry:
                     │   ToolRegistry         │     turns Python functions into
                     └─────────┬────────────┘     LLM-callable tool schemas
                               │ populated by
        ┌──────────────┬──────┴───────┬───────────────┐
        ▼              ▼              ▼               ▼
  web_search.py   calculator.py  file_ops.py   code_executor.py
  (DuckDuckGo,    (safe AST-     (sandboxed to  (runs Python in
   no key needed)  based eval)   workspace/)     a subprocess)
```

Three applications sit on top of this core, each wiring up a different subset of tools and a different system prompt:

| App | File | What it demonstrates |
|---|---|---|
| **Research Agent** | `apps/research_agent.py` | Decides its own search strategy, cross-checks sources, writes a cited Markdown report. |
| **Coding Agent** | `apps/coding_agent.py` | Writes code, **actually executes it**, reads real errors, and rewrites/reruns until it passes. |
| **Task Planner Agent** | `apps/task_planner_agent.py` | Explicit 3-stage LLM orchestration: a **Planner** call decomposes a goal into subtasks, an **Executor** agent (reusing `core/agent.py`) runs each subtask with tools, and a **Synthesizer** call merges the results into one report. |

## Setup

```bash
git clone <this-repo-url>
cd agentic-ai-suite
pip install -r requirements.txt
cp .env.example .env   # then edit .env and add your key
# macOS/Linux:
# export GROQ_API_KEY=your_key_here
# Windows PowerShell:
# $env:GROQ_API_KEY = "your_key_here"
```
Get a free Groq API key at [console.groq.com/keys](https://console.groq.com/keys).

## Usage

```bash
# via the unified CLI
python main.py research "How is small modular nuclear reactor tech progressing?"
python main.py code "Write a function that checks if a string is a palindrome, ignoring case/punctuation, and test it on 3 examples"
python main.py plan "Compare Postgres, MySQL, and SQLite for a small startup's first production database"

# or run an app module directly
python -m apps.research_agent "your question here"
```

Reports and generated code land in `workspace/reports/` and `workspace/code/` respectively.

## Testing

The orchestration logic is tested with a **mocked LLM client** (`tests/test_agent.py`) so the agent loop's correctness can be verified without a network call or an API key — it's testing the harness, not the model's intelligence. Tool implementations (sandboxed calculator, file ops, code executor) are tested directly in `tests/test_tools.py`.

```bash
pip install -r requirements.txt
python -m pytest tests/ -v
```

All 14 tests pass without any API key configured.

## Design notes / things I'd highlight in an interview

- **Tool execution never raises** — failures (bad args, missing files, timeouts) are caught and returned as strings so the *agent* can see the failure and react to it, rather than the whole run crashing.
- **File and code tools are sandboxed.** `file_ops.py` resolves every path against a `workspace/` root and rejects anything that would escape it (`../` traversal, absolute paths). `code_executor.py` runs generated code in a separate subprocess with a timeout, not `exec()` in-process.
- **The calculator doesn't use `eval()`.** It parses expressions with `ast` and only permits a whitelist of numeric operators — the LLM's output is untrusted input.
- **`Agent.client` is injectable**, which is what makes the mocked unit tests possible (see `tests/test_agent.py`'s `FakeGroqClient`).
- **Step limits everywhere.** Every agent loop has a `max_steps` budget so a confused model can't loop forever burning API calls.

## Honest limitations

- The code-executor sandbox is process isolation + a timeout, which is fine for a personal demo but **not** a security boundary for running untrusted code from other people.
- `ddgs` (DuckDuckGo search) is unofficial and occasionally rate-limits or changes shape; swapping in a paid search API (Tavily, Serper, Bing) would be the production move.
- No persistent memory across runs — each `agent.run()` call starts fresh. Would be a natural next step (e.g. summarizing past runs into a vector store).

## Repo layout

```
core/            agent loop + tool registry (the reusable orchestration engine)
tools/           individual tool implementations (search, calculator, files, code exec)
apps/            the three independent applications, each a thin composition of core + tools
tests/           unit tests, including a mocked-LLM test of the agent loop itself
workspace/       sandboxed output directory the agents read/write in (gitignored contents)
main.py          unified CLI entry point
```
