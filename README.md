# graph-chat-rs

An **offline-first, pure Rust (`std` only) text-based roleplay simulator** powered by a **local pretrained world-lore & n-gram model** and a **persistent spreading-activation graph memory** (`KnowledgeGraph`) using a **Hybrid Graph-RAG** narrator/GM engine.

> **Zero External APIs • Zero External Crates:** `graph-chat-rs` makes no network calls, requires no API keys, and has an empty `[dependencies]` section in `Cargo.toml`. All world lore, character/inventory/location tracking, story continuity, text continuation, and save persistence run locally on your machine.

---

## Architecture

```mermaid
flowchart LR
    P["Player Input / Action (CLI / REPL)"] --> GM["Hybrid Graph-RAG Narrator / GM (src/chat.rs)"]
    GM -->|"1. Record Turn & Auto-extract RP Facts"| G["World & Story Graph Memory (src/memory.rs)"]
    GM -->|"2. Spreading Activation (multi-hop BFS)"| G
    GM -->|"3. BM25-style TF-IDF & N-gram Flavor"| M["Local Pretrained Lore Model (src/model.rs)"]
    B["Built-in Offline Lore & RP Mechanics (src/corpus.rs)"] -->|"Initial Pretraining"| M
    L["Custom Lore Packs (--train / /train)"] -->|"Incremental Ingest"| M
    L -->|"World Facts & Entity Links"| G
    G <-->|"Escaped TSV"| GDB[("data/graph.db")]
    M <-->|"Escaped Checkpoint"| MCKPT[("data/model.ckpt")]
    GM --> R["Grounded GM Narration + Provenance"]
```

### Module Layout

| File | Responsibility |
| --- | --- |
| `src/tokenizer.rs` | Lowercase tokenization, sentence splitting, stopword filtering, bigrams, Jaccard & cosine TF similarity |
| `src/memory.rs` | `KnowledgeGraph` (`Node`, `Edge`, `NodeKind`, `EdgeKind`), deduplication, edge reinforcement, auto-extracted RP facts (name, class/role, carried items, visited places, met NPCs), spreading activation, decay, TSV persistence |
| `src/corpus.rs` | Built-in offline world lore & RP mechanics corpus (settings, NPCs, factions, items, quests, exploration/stealth/combat cues) + custom lore file loader (`topic\|text` or paragraph-separated) |
| `src/model.rs` | `LocalModel` with BM25-inspired TF-IDF lore scoring, bigram/trigram language model, seeded continuation generator, checkpoint persistence |
| `src/chat.rs` | `ChatbotEngine` acting as an offline GM/narrator combining RP actions (`look`, `go`/`enter`, `take`, `inventory`, `talk`, `*emotes*`), story memory recall, hybrid Graph-RAG retrieval, turn provenance (`DerivedFrom` edges), `/teach`, and `/train` |
| `src/main.rs` | Zero-dependency CLI flags and interactive roleplay REPL |

---

## Build & Run

Requires Rust 1.65+ (edition 2021).

```bash
# Build
cargo build --release

# Run unit tests
cargo test

# Start interactive roleplay session (saves state in ./data)
cargo run
```

---

## CLI Flags

| Flag | Description |
| --- | --- |
| `--data-dir <dir>` | Campaign save directory holding `model.ckpt` and `graph.db` (default: `./data`) |
| `--train <file>` | Ingest a custom local lore file (`topic\|text` lines or blank-line paragraphs) and save |
| `--ask "<prompt>"` | Send a single RP action or question, print GM reply + metadata, and save turn memory |
| `--stats` | Display local lore model and world graph memory statistics |
| `--reset` | Delete saved campaign state and re-initialize from the built-in lore corpus |
| `-h`, `--help` | Show CLI usage information |

When no one-shot flag (`--reset`, `--train`, `--ask`, `--stats`) is supplied, `graph-chat-rs` launches the interactive roleplay REPL.

### One-Shot Examples

```bash
cargo run -- --ask "I am Lyra, a wandering ranger"
cargo run -- --ask "I enter the tavern and look around"
cargo run -- --ask "What is my name?"
cargo run -- --train ./my_world_lore.txt --stats
cargo run -- --data-dir ./campaign-2 --reset
```

---

## REPL Commands

| Command | Description |
| --- | --- |
| `/help` | List interactive roleplay and memory commands |
| `/stats` | Show local lore model and world graph memory counts |
| `/graph [n]` | Summarize up to `n` nodes in the world/story graph (default: `12`) |
| `/search <query>` | Run multi-hop spreading-activation recall over lore and story memory |
| `/teach <fact>` | Add a canon world fact or campaign note to graph memory and the local model |
| `/train <path>` | Ingest a local lore pack (`topic\|text` or blank-line paragraphs) |
| `/continue <seed>` | Generate lore/story continuation text from the local trigram/bigram model |
| `/decay` | Apply gentle memory weight decay (`factor=0.95`, `min_weight=0.10`) |
| `/save` | Persist `model.ckpt` and `graph.db` to the save directory |
| `/reset` | Reset campaign state to the built-in pretrained lore corpus |
| `/quit`, `/exit` | Save campaign state and exit (also saves automatically on EOF) |

Normal RP inputs print the GM narration followed by a compact provenance line:

```text
[mode: graph-rag | graph_hits: 3 | conf: 0.78 | sources: tavern, ranger]
```

---

## Example Roleplay Session

```text
player> My name is Lyra and I am a ranger
gm> Noted in the chronicle — Lyra, a ranger.
  [mode: intent | graph_hits: 1 | conf: 0.90 | sources: user-memory]

player> I enter the lantern-lit tavern and look around
gm> ...
  [mode: graph-rag | graph_hits: 3 | conf: 0.76 | sources: tavern, market]

player> /teach The innkeeper hides a brass key behind the hearthstone.
Learned fact as graph node #58 and updated local model.

player> What do you remember about the innkeeper?
gm> The innkeeper hides a brass key behind the hearthstone.
  [mode: memory-recall | graph_hits: 2 | conf: 0.88 | sources: user-taught]

player> /quit
State saved. Goodbye.
```

---

## Incremental Roadmap

See [ROADMAP.md](./ROADMAP.md) for the multi-day plan to expand lore packs, embeddings, character sheets, typed world/NPC graph edges, scene state machines, dice/skill checks, save slots, evaluation benchmarks, and a live localhost graph viewer.
