"""What ``AGENTS.md`` of a ``besser`` project tells a coding agent about a generated conversational agent."""

CODING_AGENT_GUIDE = """\
## BESSER: a conversational agent from its model

`{dir}/` is generated from the agent of `model.py` by `besser`: a chatbot that runs on the BESSER Agentic
Framework (BAF).

Read `besser info model.py`: the whole agent (intents with their training sentences, LLMs, tools, and each
state with what it says and where it goes). Not `model.py`, the generated code or `--help`.

A conversation is in one state. A user's message is matched to an intent, the state's transition on that
intent leads to the next state, and entering a state runs its replies. Change it with `besser model`: one line
back says what changed, and it writes only a valid model.
- `add-intent opening_hours "When are you open?" "What are your hours?"`, `add-sentences opening_hours "..."`,
  `set-sentences` (replaces them all). Give 3 to 5 different sentences.
- `add-state hours --reply "We are open from 9:00 to 18:00."`
- `add-transition idle hours --intent opening_hours`. Other triggers: `--no-match` (none of the state's
  intents), `--when "age >= 18"` (a session variable), `--on-file application/pdf`, `--condition "def
  is_vip(session): return bool(session.get('vip'))"`. `--when` and `--condition` are checked all the time, not at
  a message: let the state they lead to wait for the user, or the agent goes round for ever. No trigger: at once, after the replies (then it is the
  only transition of the state): `add-transition hours idle`.
  `remove-transition idle hours` (with its trigger when several lead there).
- `set-reply hours "..."` replaces what a state does, `add-reply` adds to it, `remove-reply` empties it;
  `--fallback`: what it does when no transition matches. `--as markdown|html|speech`; `--options Yes No`
  (buttons); `--session-vars` fills `{name}` from `session.get("name")`; `--code "def save(session): ..."`
  runs a function (`session.event.message`, `session.set`, `session.reply`; its imports go inside it).
- An LLM: `add-llm gpt-4o-mini --provider openai`, then `add-reply advice "You are a friendly librarian."
  --as llm` (`chat`: with the conversation so far; `--rag NAME`; `db` or `--sql QUERY`: from a database; `web` with a
  URL); `--save-as KEY` keeps the answer. With an LLM the agent recognizes intents with it; without one it needs PyTorch.
- An LLM that plans and calls functions (or an API): `add-reasoning-state helper --prompt "..."`, `add-transition helper
  helper --no-match` (answers more than one message), `add-tool --code "def find_book(title: str): ..."` (docstring: when
  to call it), `add-skill NAME "instructions"`, `add-workspace NAME PATH`; `set-option helper max_steps=12` changes one.
- `rename LibraryAgent MuseumAgent` (the agent itself), `rename hours opening`, `remove hours` (a state or an intent goes with its transitions), `set-initial welcome`.
- Several changes in one call: `besser model batch - <<'EOF'` with one change per line.

Then `besser apply`: it validates the model and brings `{dir}/` up to it, keeping your edits. Never `--force`
or `overwrite = true`: they discard edits.

Then try it: `besser run {dir} --check --say "When are you open?" --say "Tell me a joke"` starts the agent, says these
messages in one conversation, prints the replies and stops it (`--install` first, once, when a package is missing).
Without an LLM the intents are matched by similarity: say also what no intent covers, and give such sentences an
intent of their own when one answers them wrongly.

Edit one generated file, `{dir}/config.yaml`: API keys, ports and `db1`, the database `db` asks (a backend's SQLite file:
`dialect: sqlite`, `file: ../backend/data/NAME.db`). Never print or commit its keys. `besser run` starts agent and chat page.
"""
