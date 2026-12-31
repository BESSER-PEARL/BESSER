"""What ``AGENTS.md`` of a ``besser`` project tells a coding agent about a generated conversational agent, and what
``besser guide agent`` adds to it."""

CODING_AGENT_GUIDE = """\
## BESSER: a conversational agent from its model

`{dir}/` is generated from the agent of `model.py` by `besser`: a chatbot that runs on the BESSER Agentic
Framework (BAF).

Read `besser info model.py`: the whole agent (intents, LLMs, tools, and each state with what it says and where it goes).
Not `model.py`, the generated code or `--help`. Every other change, with LLMs, tools and buttons: `besser guide agent`.

A user's message is matched to an intent, the state's transition on that intent leads to the next state, and entering
a state runs its replies. Change it only with `besser model`, which writes only a valid model, in one call:
```
besser model batch - <<'EOF'
add-intent ask_price "What does a card cost?" "How much is it?" "Is it free?"
add-state prices --reply "A card costs 10 euros a year."
add-transition idle prices --intent ask_price
add-transition prices idle
EOF
```
Give an intent 3 to 5 different sentences. A transition without a trigger is taken at once, after the replies.

Then `besser apply`: it validates the model and brings `{dir}/` up to it, keeping your edits. Never `--force`
or `overwrite = true`: they discard edits.

Then try it: `besser run {dir} --check --say "How much is a card?" --say "Tell me a joke"` prints the replies and stops
(`--install` first, once, when a package is missing).

Edit one generated file, `{dir}/config.yaml`: API keys and ports. Never print or commit its keys.
"""

CODING_AGENT_TOPIC = """\
## Changing a conversational agent

Each line goes after `besser model`, or is a line of `besser model batch -`. `idle`, `prices` and `ask_price` are those of
the guide's example.
```
add-sentences ask_price "Do I have to pay?"
set-sentences ask_price "What does a card cost?" "How much is it?" "Do I have to pay?"
add-reply prices "Children pay nothing."
add-reply prices "Anything else?" --options Yes No
add-reply prices "See **you**" --as markdown
set-reply prices "{name}, a card costs 10 euros." --session-vars
set-reply idle "Sorry, I did not understand." --fallback
remove-reply idle --fallback
add-state saved --code "def save(session): session.set('asked', session.event.message)"
add-transition idle saved --on-file application/pdf
add-transition saved idle --no-match
add-state adults --reply "You can borrow every book."
add-transition idle adults --when "age >= 18"
add-transition adults idle --no-match
add-state vip --reply "Welcome back."
add-transition idle vip --condition "def is_vip(session): return bool(session.get('vip'))"
add-transition vip idle --no-match
remove-transition idle adults
add-llm gpt-4o-mini --provider openai
add-state advice
add-reply advice "You are a friendly librarian." --as llm --save-as advice
add-rag rules
add-reply advice "Answer from the rules of the library." --rag rules
add-transition advice idle --no-match
add-reasoning-state helper --prompt "Help the user find a book."
add-transition helper helper --no-match
set-option helper max_steps=12
add-tool --code "def find_book(title: str): ..." --description "Finds a book by its title."
add-skill tone "Answer in two sentences."
add-workspace books ./books
set-initial welcome
rename prices fees
remove adults
rename LibraryAgent MuseumAgent
```
- Triggers of `add-transition`: `--intent`, `--no-match` (none of the state's intents), `--when` (a session variable),
  `--on-file`, `--condition`. `--when` and `--condition` are checked all the time, not at a message: let the state they
  lead to wait for the user, or the agent goes round for ever. No trigger: at once, after the replies; then it is the
  only transition of the state. `remove-transition` takes the trigger too when several lead there.
- `set-reply` replaces what a state does, `add-reply` adds to it, `remove-reply` empties it; `--fallback`: what it does
  when no transition matches. `--as markdown`, `html` or `speech`; `--options`: buttons; `--session-vars` fills `{name}`
  from `session.get("name")`; `--code` runs a function (`session.event.message`, `session.set`, `session.reply`; its
  imports go inside it).
- With an LLM: `--as llm`, or `chat` (with the conversation so far), `db` (from a database; with `--sql QUERY`, and no
  text, a fixed query), `web` (the text is a URL), or `--rag NAME` (from PDF files, after
  `add-rag`). `--save-as` keeps the answer. With an LLM the agent recognizes
  intents with it; without one it needs PyTorch.
- A reasoning state plans and calls functions, or an API. Its transition to itself lets it answer more than one message.
  The docstring of a tool, or `--description`, says when to call it.
- `rename` and `remove` take the agent itself (`rename` only), a state or an intent, which goes with its transitions.
- Without an LLM the intents are matched by similarity: with `besser run {dir} --check --say "..."`, say also what no
  intent covers, and give such sentences an intent of their own when one answers them wrongly. Each `--say` is the next
  message of one conversation. `besser run` starts agent and chat page.
- `db1` in `{dir}/config.yaml` is the database that `db` asks (a backend's SQLite file: `dialect: sqlite`, `file:
  ../backend/data/NAME.db`).
"""
