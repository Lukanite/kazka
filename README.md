# Kazka - A Naturally Learning Voice Assistant with Personality

<img width="960" height="640" alt="image" src="https://github.com/user-attachments/assets/c18e20cd-1628-46be-b5b4-b3aa952567de" />

## Kazka who?

Originally a project to make the [Google AIY Voice Kit](https://aiyprojects.withgoogle.com/voice/) what it had always longed to be - "Artificial Intelligence Yourself."

That meant decoupling it from any kind of cloud integration, and using its Linux-friendly hardware to create a completely local, extensible, free-form personal assistant, while retaining the audio, intent-driven functionalities that were previously solely the domain of the cloud into the home itself.

The goal was not just to replace a cloud voice assistant like Google, Alexa, or Siri, but to make one that could actually *afford* to be truly personal - one that would remember how you spoke to it last week, treated it, and what you asked of it, using natural learning and retention mechanisms without any preset "rules" on what it can and will remember... and when going that far, why not have some fun with the personality, too? 

What ended up coming out of it was a modular, naturally learning virtual assistant with easily customizeable and modular:
 - Brains (LLM Inference provider) - Anthropic or OpenAI API for easy [llama.cpp](https://github.com/ggml-org/llama.cpp) integration, LM Studio, or Cloud API integration
 - Ears (Speech to Text) - OpenAI API, or local Whisper
 - Mouth (Text to Speech) - OpenAI API, or local Piper
 - Personality, and memory forming - Prompt .txt files

## Features

1. A truly **Personalized** assistant: Bored of compliant assistants that do anything you ask? Swap out a single prompt file to add sass or any other personality you can think!
2. A **Learning** assistant that doesn't get overwhelmed: Uses your assistant's personality and LLM itself to remember facts and details across conversations, without going insane from context! Automatically creates memories, corrects or retires ones that go out of date, and sets aside the least important ones so the assistant can learn about you and stay up to date with what's happening. Nothing is thrown away: replaced and set-aside memories are kept in an archive in the memory file, each linked to what replaced it.
2. **Local Data**: You're fully in control of the data that your assistant remembers about you! Look into its internal memorization processes, current memory, and conversation logs (and even tweak them, if you wish).
3. Can run **fully locally**: Running on a decently powerful machine? Do everything on-device (STT, LLM Inference, TTS) for complete privacy or delegate portions of it to other servers (Anthropic and OpenAI API compatible)
4. **Modular Plugins & Tools**: A manifest-driven plugin system. Add a class, register one line in `kazka_plugins.py` or `kazka_tools.py`, and you're done — no edits to the engine or entry point. Plugins can publish typed resources for other plugins or LLM tools to consume.
5. **Modular I/O**: Got some LEDs, buttons, or anything else you want to trigger or respond to your assistant? This project uses a flexible IO engine so you can register to be called on events, or call into the engine to create new inference requests.

## Quick Start

```bash
# 1. Run once — Kazka will create assistant_settings.toml for you and exit
pip3 install -r requirements.txt
python main.py

# 2. Add your OpenAI key to assistant_settings.toml
#    (used for LLM, transcription, and TTS out of the box)
#    Or export environment variables instead:
#      export LLM_API_KEY=sk-...
#      export REMOTE_API_KEY=sk-...
#      export REMOTE_TTS_KEY=sk-...

# 3. Run!
python main.py --text-only   # No mic/speaker needed — great first test
python main.py               # Full voice assistant
python main.py --no-voice    # Text + button input, with TTS output
python main.py --no-tts      # Voice input, console output only
python main.py --disable led # Disable any plugin by name (repeatable)
```

> **Prefer local?** `assistant_settings.toml` has ready-to-uncomment blocks for
> llama.cpp/Ollama (LLM), faster-whisper-server (STT), and Kokoro (TTS).

## Configuration

Edit `assistant_settings.toml`. The configuration is split into logical sections:

### Assistant Identity

The `assistant` section controls who your assistant is:

```toml
[assistant]
name = "Assistant"
system_prompt_file = "prompts/system_prompt.txt"
character_prompt_file = "prompts/character_prompt.txt"
enable_thinking_mode = false
max_chat_tokens = 1024
thinking_budget = 4096
```

- **`name`**: Your assistant's name — used in console output, memory display, and conversation logs
- **`system_prompt_file`**: Path to a text file defining your assistant's personality and behavior
- **`enable_thinking_mode`**: Enable LLM chain-of-thought reasoning in conversation (slower but more capable)
- **`max_chat_tokens`**: Token limit for a reply's answer
- **`thinking_budget`**: Tokens of thinking allowed on top of the answer when thinking is on. Requests then ask for `max_chat_tokens + thinking_budget` in total (5120 above). Anthropic's API enforces the budget (minimum 1024); OpenAI-compatible servers just get the extra room and decide how long to think themselves

### Memory Tasks

Forming memories during sleep runs as separate background LLM tasks, with their own settings in the `memory` section:

```toml
[memory]
enable_thinking_mode = false
max_task_tokens = 2048
thinking_budget = 8192
```

- **`enable_thinking_mode`**: Let the LLM think before answering memory tasks. Off by default, and it is switched off explicitly, since some providers think unless told not to
- **`max_task_tokens`**: Token limit for each memory task's answer
- **`thinking_budget`**: Tokens of thinking allowed on top of the answer when thinking is on, as in `[assistant]` (10240 in total above)

Background tasks always stream, so `[network] read_timeout_seconds` only fails a task when the server goes silent for that long, not when a long answer is still arriving.

### Memory Recall

With recall on, Kazka gets a short `[RECALL]` note on each user turn: the few stored memories that best match what was just said, from active memories and from those archived only for being over a category limit. The note rides on the user message, so the cached system prompt never changes. Memories already in the system prompt are left out. Recall uses the same local embedding model as conversation search, so it makes no extra LLM call.

```toml
[recall]
enabled = false
max_items = 5
max_tokens = 250
min_score = 0.40
recency_weight = 0.15
```

- **`enabled`**: Off by default until it has been measured on your own memories
- **`max_items`** and **`max_tokens`**: The most memories, and roughly the most tokens, one note may hold
- **`min_score`**: How close a memory must be to the user's words to be recalled. Higher means fewer, surer recalls
- **`recency_weight`**: How much a recent memory is favoured over an older one that matches as well

During sleep, the memory update also marks each recalled memory as used, ignored or contradicted. Used ones count toward `access_count`; a recalled memory the conversation shows is wrong is corrected or retired, so it stops coming back.

To check recall on a made-up memory bank with known answers, without an LLM:

```bash
python -m utils.recall_eval --sweep
```

It reports how often the answer is in front of Kazka with today's memory bank alone and with recall added, how many recalled items were relevant, how often turns that need nothing stay silent, and the embedding time per turn.

### Memory Store (SQLite)

Kazka can keep its memories in a SQLite database instead of the JSON file. It's off by default:

```toml
[memory]
backend = "sqlite"
db_path = "kazka_memory.db"
```

With the store on:

- **Episodes instead of summaries**: each sleep splits the session into scenes, each with a title, a short summary, how it felt, how important it was, and the log file and exchanges it covers
- **People, places and things**: each episode names who and what it's about. They become entities with their other names ("Marta", "my sister"), so recall can tell that "my sister" means Marta
- **Facts know where they came from**: each new fact records the episode and exchange it came from, and when it became true; an updated fact records when it stopped being true
- **Fading instead of limits**: nothing is archived for being over a category limit. Every fact and episode has a strength that fades with time and is restored each time a recalled memory is used. A faded memory drops out of per-turn recall but stays in the store. The memory bank in the system prompt keeps its per-category sizes, filled by strength
- **The sleep update scales**: it's shown the facts related to the session (at most `reconcile_max_facts`), not every fact
- **Recall uses more than words**: a memory about someone the user just named, from the time they mentioned ("last week", "in March"), or about someone from the turn before scores higher
- **The `recall_memories` tool**: Kazka can search facts and episodes itself, faded ones included, narrowed to who or what they're about and when. With conversation search on, it also returns the best matching exchanges from the logs

The first start with an empty database imports `assistant_memories.json`. Active memories become facts, memories set aside only for being over a limit come back as facts, replaced and retired ones stay archived, and conversation summaries become episodes. The JSON file is left as it was. To see what an import would bring in before switching, and to read the store as JSON:

```bash
python -m utils.import_memory --dry-run      # Report only; changes nothing
python -m utils.export_memory                # Writes kazka_memory_export.json
python -m utils.export_memory --stats        # Counts only
```

Each sleep also writes this export to `memory_backup_dir` before it changes anything, and a sleep's changes are saved together, so a failure leaves the store as it was.

Fading settings in `[memory]`:

- **`stability_days`** and **`important_stability_days`**: Roughly how many days a new memory, or one rated 4 or 5 of 5 for importance, takes to lose two-thirds of its strength
- **`stability_growth`**: Multiplies a memory's stability each time a recalled memory is used
- **`fade_threshold`**: Below this strength a memory fades. Pinned facts never fade

The `[recall]` weights `entity_weight`, `time_weight`, `activation_weight` and `salience_weight` set how much each of those adds to a memory's score; they only apply with the store.

### Self-Model

With the SQLite store on, Kazka can also keep her own sense of who she's become. It's off by default:

```toml
[self_model]
enabled = true
```

Each sleep rebuilds it from the memories that shaped her most and writes the live version to `self_model.md`: who she is, how she feels right now, her traits and opinions, the two of you, and things she meant to follow up. It goes into the system prompt right after the character prompt, which stays the fixed anchor and is never edited.

What keeps it from drifting:

- **Evidence or nothing**: every line has to name the memories behind it. A line that names none is dropped
- **Two clocks**: moods come from recent memories and fade in days (`mood_half_life_days`). A trait counts as stable only with evidence from at least `trait_min_days` different days; until then it's provisional, kept in the file but left out of the prompt
- **What she did counts more than what she's told**: when the user says what she's like, that memory counts at `asserted_weight` of what she actually did
- **A judge**: a second check turns down new lines that go against the character prompt or a pinned line. If the check gives no usable answer, the new version waits
- **A drift alarm**: a version that is less than `drift_threshold` similar to last week's waits for your yes instead of going live. This needs the embedding model from `[conversation_search]`
- **Pins and history**: mark a line `[pinned]` in `self_model.md`, or pin it from the command line, and every rebuild keeps it exactly. Other hand edits become a new version and last until the next sleep. Every version is kept, with what changed and why

```bash
python -m utils.self_model show              # The live version (or: show 4)
python -m utils.self_model history           # Every version, with what changed
python -m utils.self_model diff 3 4          # Compare two versions
python -m utils.self_model pin "folklore"    # Pin the line that contains these words
python -m utils.self_model accept 5          # Make a version that's waiting live
python -m utils.self_model reject 5
python -m utils.self_model rollback 3        # Go back to version 3, as a new version
```

Existing memories Kazka has about herself seed the first version. With the self-model on, each session also starts with a standing context instead of the memory bank's category lists: pinned facts and the strongest facts about the user (`facts_tokens`), open threads that are due soon (`threads_tokens`, `thread_days`), and the last session's scenes (`gist_tokens`).

**Sleep catches up**: with the store on, a session whose sleep fails (the LLM is down, or gives no answer) stays queued. The next sleep consolidates it from its conversation log first, up to five at a time, and gives up on a session after three failed tries. While sessions are waiting, the sleep watchdog doesn't wait for `min_exchanges`.

### Self-wake Timers

Timers Kazka schedules for herself are saved to `scheduled_wakes.json` (`[scheduler] timers_file`) with their reasons, so they survive a restart. A timer that came due while Kazka was off fires shortly after startup, and Kazka is told when it was due.

### Network / API

The `network` section handles LLM API connectivity:

```toml
[network]
api_url = "https://api.openai.com/v1/chat/completions"
model = "gpt-4o-mini"
api_key = ""            # or set LLM_API_KEY env var
api_type = "openai"     # "openai" or "anthropic"
enable_cache_warming = false
enable_streaming = true
```

Supports both OpenAI-compatible APIs (OpenAI, Ollama, vLLM, OpenRouter, etc.) and Anthropic's native Messages API via `api_type`.

To switch providers, comment/uncomment the relevant block in `assistant_settings.toml` — pre-written blocks for local Ollama, vLLM/LM Studio, Anthropic, and OpenRouter are included.

> **Thinking blocks via OpenRouter:** OpenRouter only returns reasoning tokens when the request explicitly asks for them. To surface thinking blocks when using OpenRouter with a reasoning-capable model, add the following to your `assistant_settings.toml`:
> ```toml
> [network.extra_body]
> reasoning = { effort = "high" }
> ```
> For Anthropic-style models routed through OpenRouter (e.g. Claude), use a token budget instead:
> ```toml
> [network.extra_body]
> reasoning = { max_tokens = 2000 }
> ```

### Wake Word

```toml
[wake_word]
target = "kazka"
model_file = "models/Kazka.onnx"
confidence_threshold = 0.5
vocab_prompt = "Kitsune,Kazka"  # Words that might be spoken in this context but are unusual, like names to recognize
phonetic_aliases = ["kamiska"]        # Known misheard variants of the wake word
max_levenshtein_distance = 1
```

A custom `Kazka.onnx` wake word model is included. You can train your own using [openWakeWord](https://github.com/dscripka/openWakeWord).

## Project Structure

```
├── core/
│   ├── engine.py            # Core engine with request queue
│   ├── requests.py          # Request/response objects
│   ├── plugin_base.py       # InputPlugin / OutputPlugin / ServicePlugin
│   ├── plugin_registry.py   # PluginSpec, PluginBuild, register_plugin
│   ├── plugin_loader.py     # Discover + topo-sort + build plugins
│   ├── tool_registry.py     # ToolSpec, ToolBuild, register_tool
│   ├── tool_loader.py       # Discover + build LLM tools
│   ├── config.py            # Configuration system
│   ├── llm_interface.py     # LLM communication (OpenAI-compatible)
│   ├── anthropic_llm_interface.py  # LLM communication (Anthropic)
│   ├── memory_manager.py    # Persistent memory system
│   ├── memory_store.py      # SQLite memory store
│   ├── sqlite_memory.py     # Memory manager on the store: episodes, entities, fading
│   ├── self_model.py        # Kazka's self-model: rebuild, guards, versions
│   ├── time_cues.py         # "last week", "in March" as time windows
│   ├── recall.py            # Per-turn memory recall
│   ├── embedder.py          # Shared sentence embedder
│   └── tool_manager.py      # Tool registry + execution
├── plugins/
│   ├── kazka_plugins.py     # Plugin manifest (where new plugins are registered)
│   ├── inputs/
│   │   ├── voice/           # Wake word + VAD + STT
│   │   ├── button/          # Hardware button
│   │   ├── text/            # Keyboard input
│   │   └── web/             # Browser/WebSocket input
│   ├── outputs/
│   │   ├── console.py       # Stdout streaming
│   │   ├── tts_plugin.py    # Text-to-speech
│   │   ├── led_plugin.py    # LED visual feedback
│   │   └── web_output_plugin.py  # WebSocket streaming to browsers
│   └── services/
│       ├── scheduler.py             # Self-wake timers
│       ├── sleep_watchdog.py        # Inactivity-driven memory flush
│       ├── conversation_index.py    # Semantic search index
│       └── web_service_plugin.py    # Web UI lifecycle bridge
├── tools/
│   ├── kazka_tools.py       # Tool manifest (where new tools are registered)
│   ├── time_awareness.py    # get_datetime
│   ├── self_wake.py         # Schedule/cancel/list self-wakes
│   ├── matter.py            # Matter light control
│   └── conversation_search.py  # Semantic search over past conversations
├── prompts/                 # System prompts (customize these!)
├── tests/
│   ├── integration/         # End-to-end tests
│   └── test_*.py            # Unit tests
├── main.py                  # Entry point
├── assistant_settings.toml            # Your configuration (gitignored)
└── assistant_settings.example.toml    # Example configuration (commit this)
```

## Plugin & Tool Development

Kazka uses a manifest-driven plugin system. Every plugin and every LLM tool is
registered in one of two manifest files:

- **`plugins/kazka_plugins.py`** — the plugin manifest
- **`tools/kazka_tools.py`** — the LLM tool manifest

Adding a new plugin or tool is a two-step process: write the implementation,
then add a `register_*` entry pointing to it. The engine never imports plugin
or tool classes directly, so you never have to touch `engine.py` or `main.py`
to add a capability.

### Adding a Plugin

There are three plugin kinds:

| Kind | Base class | Purpose |
|------|-----------|---------|
| `input` | `InputPlugin` | Produces user input (voice, text, button, web) |
| `output` | `OutputPlugin` / `QueuedOutputPlugin` | Consumes assistant output (TTS, console, LED) |
| `service` | `ServicePlugin` | Observes engine state (scheduler, memory flush) |

**1.** Write the class. Same pattern as before — extend the appropriate base,
implement `start()` and `stop()`:

```python
# plugins/inputs/my_input/my_input_plugin.py
from core.plugin_base import InputPlugin

class MyInputPlugin(InputPlugin):
    def __init__(self, engine):
        super().__init__(engine, "my_input")

    def start(self):
        self.engine.register_endpoint("my_input", "trigger", self._on_trigger)

    def stop(self):
        pass

    def _on_trigger(self, data):
        self.emit_input(data.get("text", ""), {"source": "MY_INPUT"})
```

**2.** Register it in `plugins/kazka_plugins.py`. Factories MUST defer
heavy imports so the manifest stays cheap to read:

```python
def _make_my_input(engine, cfg, resources):
    from plugins.inputs.my_input.my_input_plugin import MyInputPlugin
    return PluginBuild(MyInputPlugin(engine))

register_plugin(name="my_input", kind="input", factory=_make_my_input,
                description="My new input source")
```

That's it. The loader picks it up on next startup. To disable it temporarily,
use `--disable my_input` on the command line — no per-plugin CLI flag needed.

### Adding a Tool

Tools work the same way:

**1.** Write the tool. Extend `core.tool_manager.Tool`:

```python
# tools/my_tool.py
from core.tool_manager import Tool

class MyTool(Tool):
    @property
    def name(self): return "my_tool"

    @property
    def description(self):
        return "What the tool does and when the LLM should call it."

    def execute(self, **kwargs):
        return {"result": "hello"}
```

**2.** Register it in `tools/kazka_tools.py`:

```python
def _make_my_tool(engine, cfg, resources):
    from tools.my_tool import MyTool
    return ToolBuild(MyTool())

register_tool("my_tool", _make_my_tool,
              description="What the tool does")
```

`execute()` runs on the turn's worker thread, not the engine thread (see
[Turns and Cancellation](#turns-and-cancellation)), so anything it shares
with plugins must be thread-safe. Once a tool starts it always runs to
completion, even if the user cancels the turn meanwhile.

### Resources: Sharing Between Plugins and Tools

When two plugins need to share an object (e.g. the web server is used by
web_input, web_output, and web_service), or when a tool needs to talk to a
plugin (e.g. self-wake tools call into the scheduler plugin), the plugin
publishes a **resource** that other plugins or tools can request by name.

**Publishing a resource** — return it from your factory and declare it on the
spec:

```python
def _make_scheduler(engine, cfg, resources):
    from plugins.services.scheduler import SchedulerPlugin
    plugin = SchedulerPlugin(engine)
    # Expose a narrow facade, NOT the plugin itself.
    return PluginBuild(plugin, resources={"scheduler": plugin.api()})

register_plugin(name="scheduler", kind="service", factory=_make_scheduler,
                always_on=True,
                provides_resource=["scheduler"])
```

> **Tip:** Don't expose the raw plugin instance as a resource. Add a small
> facade class in the same file (e.g. `SchedulerPluginApi`) that exposes only
> what consumers should call. This keeps lifecycle methods (`start`/`stop`)
> and engine references out of the consumer's reach.

**Consuming a resource** — declare it on the spec and read it from the factory's
`resources` arg:

```python
def _make_schedule_self_wake(engine, cfg, resources):
    from tools.self_wake import ScheduleSelfWakeTool
    return ToolBuild(ScheduleSelfWakeTool(resources["scheduler"]))

register_tool("schedule_self_wake", _make_schedule_self_wake,
              requires_resource=["scheduler"])
```

If a required resource isn't available (e.g. the providing plugin was disabled),
the plugin loader fails fast (since the user explicitly opted into the plugin)
and the tool loader skips the dependent tool with a warning (since tools are
auto-bundled with their plugin dependency).

### Spec Reference

`register_plugin()` accepts:

| Field | Description |
|-------|-------------|
| `name` | Unique plugin name (used for `--disable`, endpoint targets, etc.) |
| `kind` | `"input"`, `"output"`, or `"service"` |
| `factory` | `factory(engine, cfg, resources) -> PluginBuild` |
| `always_on` | If True, can't be disabled via CLI or config |
| `enabled_default` | If False, only loads when explicitly enabled |
| `requires_resource` | List of resource names this plugin needs |
| `provides_resource` | List of resource names this plugin's factory will return |
| `description` | Free-form description for introspection |

`register_tool()` accepts a subset: `name`, `factory`, `requires_resource`,
`description`. Tools don't provide resources or have a `kind`.

### Third-Party Plugins & Tools

External packages can contribute plugins and tools without forking Kazka. In
their `pyproject.toml`:

```toml
[project.entry-points."kazka.plugins"]
my_pkg = "my_pkg.kazka_plugins"

[project.entry-points."kazka.tools"]
my_pkg = "my_pkg.kazka_tools"
```

The loader discovers these alongside the internal manifests during startup.

## Communication Between Plugins

Kazka has four communication mechanisms, each suited to a different problem.
When you're writing a plugin and need to interact with the rest of the system,
pick from this table first:

| If you want to… | Use | Direction | Timing |
|-----------------|-----|-----------|--------|
| Feed user input into the LLM pipeline | `emit_input()` (InputPlugin) | input → engine | async |
| Receive assistant output (text, tool calls) | `output()` / `output_chunk()` (OutputPlugin) | engine → outputs (broadcast) | async, engine thread |
| Stop the reply in progress (barge-in, stop key) | `engine.cancel_turn(reason)` | any thread → engine | async |
| Call one specific peer plugin at runtime | **Endpoints** | plugin ↔ plugin (1-1) | async or sync |
| Hold a reference to a peer plugin's API | **Resources** | wired once at build time | n/a (DI) |
| React to engine lifecycle (interaction/sleep/undo) | **Service hooks** | engine → service plugin | sync, engine thread |

Rules of thumb:

- **Endpoints vs. resources is the most common point of confusion.** Use a
  resource when plugin B's API is part of plugin A's *construction* — A needs
  to hold a reference to talk to B repeatedly. Use an endpoint when the
  interaction is occasional and discovered at runtime ("the button was just
  pressed; tell voice to start listening").
- **`endpoint_call` blocks until the engine thread services it.** Cheap from
  background threads; safe from the engine thread too (it short-circuits to
  a direct dispatch — see `core/engine.py`).
- **Service hooks run inline on the engine thread.** Keep them
  near-instantaneous. If a hook needs to do real work, spawn a timer or
  thread from inside it (see `plugins/services/sleep_watchdog.py`).

### Endpoints

1-1 messaging between plugins. A plugin registers a named endpoint during
`start()`; any other plugin (or input thread) can call into it.

```python
# In a plugin's start()
engine.register_endpoint("voice", "wake_requested", self._on_wake_requested)

# From anywhere
engine.endpoint_send("voice", "wake_requested", {'source': 'button'})  # fire-and-forget
response = engine.endpoint_call("voice", "get_state", {})              # waits for response
```

Common built-in endpoints:

| Component | Endpoint | Description |
|-----------|----------|-------------|
| voice | wake_requested | Skip wake word, start listening |
| voice | ptt_started | Start push-to-talk recording |
| voice | ptt_stopped | Stop PTT, process audio |
| voice | get_state | Get current voice state |
| led | set_state | Update LED pattern |
| text | submit | Submit text input |

### Resources

Build-time dependency injection. A plugin's factory returns a narrow facade in
`PluginBuild(plugin, resources={"name": facade})`; consumers declare
`requires_resource=["name"]` and read it from the factory's `resources` arg.
See "Resources: Sharing Between Plugins and Tools" above for the full pattern.

Prefer resources over endpoints when:
- The consumer needs the API at construction time (it stores the reference).
- The contract is stable enough to express as method calls (`scheduler.schedule(...)`)
  rather than message names.
- The same handle is used many times — endpoint dispatch overhead and
  stringly-typed names get tedious.

### Service Hooks

`ServicePlugin` subclasses can override these methods to observe the engine:

| Hook | When |
|------|------|
| `on_interaction_start(text, metadata, images)` | Interaction starting (user input or wake), before LLM dispatch |
| `on_interaction_end()` | Turn ended (finished, failed or cancelled) and its history is committed |
| `on_sleep_start()` | Start of a sleep cycle, before memory formation (sleep only, not reset) |
| `on_session_ready()` | A fresh conversation context is live: at startup, and after every sleep or reset |
| `on_undo()` | After a turn was successfully undone |
| `on_conversation_log_saved(log_path)` | A `.jsonl` conversation log was written |

All hooks run *inline on the engine thread*. That means:

- You can safely read engine state (conversation history, plugin registries)
  without locks.
- You must not block. If you need to do real work, do what `sleep_watchdog`
  does: set a `threading.Timer` from inside the hook and let it fire on its
  own thread.
- `endpoint_call` from a hook is safe — it short-circuits to a direct dispatch
  when invoked on the engine thread.

### Turns and Cancellation

A *turn* is one input plus everything the LLM does in reply: streamed text,
tool calls, continuations. Each turn runs on its own worker thread
(`core/turn.py`), so the engine thread keeps servicing endpoints and
broadcasts while the model is generating.

- **History is committed once, at the end of the turn.** The worker stages
  its messages and the engine appends them when the turn ends, so history is
  still only changed on the engine thread.
- **Requests that touch the conversation wait for the active turn.** A new
  input or wake is queued until the turn ends. Shutdown, sleep, reset and undo
  cancel the turn first, then run before any queued inputs.
- **`engine.cancel_turn(reason)` stops a turn.** It stops forwarding LLM events immediately,
  lets a running tool finish (for up to 10 s), and keeps what was generated:
  partial text is stored as an assistant message with `interrupted=True`. If
  nothing is generating, outputs are still told to stop presenting the last
  turn, so TTS that's still speaking goes quiet. Once LLM response headers arrive,
  Stop interrupts a blocked body read on Linux (including the Pi, with any
  urllib3 from 1.26). On Windows, an abandoned request lingers in the
  background until the read timeout. Before headers arrive, the connection
  timeout is 10 seconds and the read inactivity timeout is
  `network.read_timeout_seconds` (default 120). These trigger it:
  - **Voice barge-in:** saying the wake word (once verified), a button press,
    or starting push-to-talk while Kazka is talking. Turn this off with
    `[wake_word] barge_in = false`. Ordinary speech without the wake word
    doesn't interrupt, because without echo cancellation Kazka's own voice
    would set it off.
  - **The web UI's ■ Stop button.**
  - **The `c` key** in the text plugin.
- **Output plugins get `on_cancel(turn_id, metadata)`** for turns they
  handled. Close anything left open, because no `is_final` chunk will
  follow. `QueuedOutputPlugin` already drops the turn's queued items; override
  `interrupt_current()` to cut off the item being processed (TTS stops
  mid-sentence this way).
- Output metadata carries `turn_id`, and content chunks also carry
  `message_id`, which matches the `HistoryMessage.message_id` that the text
  ends up in.

#### Edits: remembering what the user actually got

A reply can be generated far faster than it's spoken, so a cancelled turn is
rewritten to end where the user stopped perceiving it:

- `on_cancel()` returns where the user got to through that output:
  - `None`: they got everything this output was given;
  - `TurnEdit(message_id, heard_text)`: they got as far as `heard_text`, which
    is a prefix of that message;
  - `EDIT_DEFERRED`: not known yet. Call `engine.report_turn_edit()` once it
    is. TTS does this when playback stops.
- The engine applies one cut before the next request that reads or changes
  history (usually the next input, which waits up to 2 s for deferred
  reports):
  - a cut the user marked in the web UI wins;
  - otherwise the earliest cut wins. What was broadcast always counts as a
    candidate.
- The cut message keeps only `heard_text` and is marked `interrupted`. Later
  assistant text in the turn is dropped, but tool calls and results stay,
  because the tools really ran. The model sees interrupted messages ending in
  `[interrupted by the user]`, which the system prompt explains.
- TTS reports the raw text through the last sentence it fully spoke. It works
  this out from the fraction of audio played (remote TTS) or from a typical
  speaking rate (Piper).
- Outputs get `on_turn_edited(turn_id, message_id, heard_text)` once a cut is
  applied. The web UI uses it to dim what Kazka believes you didn't hear or
  read, including cuts reported by TTS.
- In the web UI, click a word in the latest reply to mark where you stopped
  reading. The mark is sent with your next message, and Kazka remembers the
  reply as ending there.

## Voice Plugin States

```
WAITING → VERIFYING → LISTENING → PROCESSING_VAD → WAITING
   │                      ↑
   └── PTT ──────────────→ PROCESSING_PTT ──→ WAITING
```

- **WAITING**: Listening for wake word
- **VERIFYING**: Phonetic verification of detected wake word
- **LISTENING**: Recording command with VAD
- **PTT**: Push-to-talk recording (no VAD end detection)
- **PROCESSING_***: Transcribing and querying LLM

## Running Tests

```bash
# Run all tests
python -m unittest discover tests

# Run specific test file
python -m unittest tests.test_engine

# Run integration tests
python -m unittest tests.integration.test_full_system

# Verbose output
python -m unittest discover tests -v

# Also run the live smoke test against the LLM in your assistant_settings.toml
KAZKA_LIVE_TESTS=1 python -m unittest tests.integration.test_live_llm
```

The suite needs no LLM server, microphone or speakers, and gives the same results on every machine:

- **Fixed settings.** Tests load [tests/test_settings.toml](tests/test_settings.toml) instead of your `assistant_settings.toml`, and ignore Kazka's environment-variable overrides. Your memory file and logs are never touched: tests use a temporary directory.
- **Scripted LLM.** Tests that need replies use `FakeLLM` from [tests/support.py](tests/support.py), so they don't depend on server speed. Only the opt-in live test talks to a real LLM.
- **No fixed sleeps.** Use `wait_until(condition)` to wait for something to happen, and `settle(engine)` before asserting that something *didn't* happen (it waits until the engine has handled everything queued so far).
- **Engines always stop.** Subclass `EngineTestCase` and call `self.start_engine()`, which shuts the engine down after the test even if `setUp` fails.

New test modules must import `tests.support` before anything from `core/`; the tests package raises an error if they don't.

To run Kazka itself with a different settings file, set `KAZKA_CONFIG` to its path.

## Hardware Requirements

For full voice assistant functionality (on any Windows/Linux platform, not just Raspberry Pi!):
- Microphone (USB or I2S)
- Speaker (USB, I2S, or 3.5mm)
- Optional: GPIO button + LED (This one *is* for Raspberry Pi, but for other platforms just swap out the GPIO/LED plugins!)

For text-only mode:
- Just a terminal!

## License

Apache 2.0 Licence - see LICENSE file for details.
