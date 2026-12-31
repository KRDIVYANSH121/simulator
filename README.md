# graph-chat-rs

An **offline-first, pure Rust (`std` only) text-based roleplay simulator** powered by a **local pretrained world-lore & n-gram model**, **deterministic BPE subword tokenization & dense embeddings**, a **persistent spreading-activation world graph memory** (`KnowledgeGraph`), a **local dice/scene rules engine**, an **online-trained MLP reranker**, **named campaign save slots**, an **offline RP evaluation suite**, and an optional **localhost-only interactive world-graph visualizer**.

> **Zero External APIs • Zero External Crates • Zero External CDN Assets:** `graph-chat-rs` makes no outbound network calls, requires no API keys, has an empty `[dependencies]` section in `Cargo.toml`, and serves its embedded HTML/Canvas graph viewer with zero external scripts or stylesheets.

---

## Architecture

```mermaid
flowchart LR
    P["Player Input / Action (CLI / REPL)"] --> GM["Hybrid Graph-RAG GM (src/chat.rs)"]
    GM -->|"Coref & Rolling Context"| R["Rules & Scene Engine (src/rules.rs)"]
    GM -->|"Record Turn & Extract Typed Edges"| G["World Graph Memory (src/memory.rs)"]
    GM -->|"Spreading Activation + Multi-Hop Paths"| G
    GM -->|"BM25 + BPE + Embeddings + N-grams"| M["Local Lore Model (src/model.rs)"]
    GM -->|"Rerank Hits (/good, /bad)"| MLP["MLP Reranker (src/ranker.rs)"]
    GM <-->|"Sheet & Inventory"| C["Character Sheet (src/character.rs)"]
    L["Built-in Lore & .md/.txt Packs (src/corpus.rs)"] -->|"Train & Rebuild"| M
    L -->|"World Facts & Hubs"| G
    G <-->|"Compact v2 + FNV-1a Checksum"| GDB[("graph.db")]
    M <-->|"Compact v3 + FNV-1a Checksum"| MCKPT[("model.ckpt")]
    C <-->|"Sheet File"| CS[("character.sheet")]
    MLP <-->|"Weights File"| RM[("ranker.model")]
    G -.->|"JSON Snapshot (127.0.0.1 only)"| W["Web Viewer (src/web.rs)"]
```

### Module Layout

| File | Stage | Responsibility |
| --- | --- | --- |
| `src/tokenizer.rs` | 1–2 | Tokenization, sentence splitting, stopwords, bigrams, Jaccard/cosine similarity, deterministic BPE subword trainer/encoder/decoder |
| `src/embeddings.rs` | 2 | Pure-Rust local dense word embeddings trained from the lore corpus with cosine similarity |
| `src/corpus.rs` | 1–2 | Built-in offline RP world lore & mechanics corpus + recursive `.md`/`.txt` lore pack loader mapping headings to topics |
| `src/character.rs` | 2 | Persistent player character sheet (name, role/class, stats, traits, inventory, location, HP/stamina) |
| `src/memory.rs` | 1–5 | `KnowledgeGraph` with typed RP edges (`LocatedIn`, `Carries`, `AlliedWith`, `HostileTo`, `QuestFor`, `Knows`, `IsA`, `Prefers`, `Contradicts`), contradiction resolution by recency, duplicate consolidation, stale-node pruning (preserving pinned/active quests), community summaries, Graphviz DOT export, spreading activation with multi-hop path tracking, compact checksummed v2 persistence (v1 fallback) |
| `src/model.rs` | 1–5 | `LocalModel` with hybrid BM25 + BPE + embedding lore scoring, bigram/trigram continuation generator, compact checksummed v3 checkpoints (backward-compatible v1/v2 loading) |
| `src/rules.rs` | 4 | Deterministic `xorshift64` dice roller (`d20`, `NdM+K`), skill checks, and scene state machine (`exploration`, `social`, `stealth`, `combat`, `rest`) |
| `src/ranker.rs` | 4 | Pure-Rust `6 -> 8 ReLU -> 1 Sigmoid` MLP reranker trained locally via SGD + BCE from `/good` and `/bad` feedback |
| `src/chat.rs` | 1–4 | `ChatbotEngine` GM/narrator with coreference resolution (`it`/`they`/`him`/`her`/`that`), rolling context fusion, risky-action skill checks, ambiguity prompts, NPC/quest/conflict narration, and `/explain` provenance |
| `src/slots.rs` | 5 | Named campaign save slots stored under `<data-dir>/saves/<slot>/` with strict path-traversal validation, listing, and snapshot copying |
| `src/eval.rs` | 5 | Offline deterministic RP & graph-recall benchmark suite (`--eval`) measuring Recall@1/3/5, MRR, memory, contradictions, coreference, and honest OOV abstention |
| `src/web.rs` | 5 | Localhost-only `std::net::TcpListener` server (`127.0.0.1`) powering the interactive **Gemini-inspired Roleplay Studio UI** (live Story Chat, auto-growing composer, feedback thumbs, multi-hop `Why?` traces, scene selector, dice roller, Character Sheet, Quests/NPCs/Contradictions, Save Slots, light/dark theme, and live World Graph Canvas explorer) with zero external assets |
| `src/novel.rs` | 6 | Any-novel ingestion (`.txt`/`.md`), chapter/character/dialogue-quote/location/mood extraction, `novel.meta` persistence, and pure-Rust situation-aware generative narrator |
| `src/webfetch.rs` | 6 | Optional zero-dependency web grounding via system `curl` (Wikipedia search & direct public URL fetch) with SSRF guards, timeouts, HTML/JSON extraction, and offline graph caching |
| `src/transformer.rs` | 7 | Pure-Rust from-scratch causal Transformer LM (`MiniGpt`, 3L/4H/`d_model=64`/`d_ff=128`/`ctx_len=64`, ~109K params) with pre-norm `RMSNorm`, `SiLU` FFN, weight-tied embeddings/LM head, analytical backprop, AdamW + cosine LR decay, top-k/temperature sampling, and FNV-1a checksummed binary checkpoints (`models/gm_mini_gpt.bin`) |
| `src/distill.rs` | 7 | Optional Sarvam AI v2 teacher-to-student distillation (`sarvam-105b-conversations` via system `curl`, `Authorization: Bearer` over stdin `-K -`) appending exchanges to `training/sarvam_distill.jsonl` + `training/sarvam_distill.txt` and teaching `KnowledgeGraph`, `LocalModel`, and `MiniGpt` for offline independence |
| `src/main.rs` | 1–7 | Zero-dependency CLI argument parser and interactive roleplay REPL |

---

## Build & Verify

Requires Rust 1.65+ (edition 2021). Zero external crates.

```bash
# Run unit tests (73 tests across all modules)
cargo test

# Build optimized release binary
cargo build --release

# Run the offline RP & graph-recall benchmark
./target/release/graph-chat-rs --eval

# Train or query the from-scratch pure-Rust MiniGpt Transformer
./target/release/graph-chat-rs --train-lm --lm-steps 3000
./target/release/graph-chat-rs --lm-gen "I step inside the tavern and look around."

# Optional: distill live Sarvam teacher responses into local offline memory & MiniGpt
./target/release/graph-chat-rs --slot my-world --teacher auto --auto-train 10
```

---

## CLI Flags

| Flag | Description |
| --- | --- |
| `--data-dir <dir>` | Base save directory (default: `./data`) |
| `--slot <name>` | Use an isolated campaign save slot under `<data-dir>/saves/<name>` (`[a-zA-Z0-9_-]`, 1–48 chars) |
| `--novel <file>` | Import any `.txt`/`.md` novel as a playable roleplay world (auto-creates a save slot) |
| `--web` | Enable automatic web lookup (Wikipedia / public URLs) when local graph confidence is low |
| `--teacher <mode>` | Sarvam teacher mode: `off \| on-demand \| fallback \| auto` (default: `on-demand`) |
| `--sarvam-model <id>` | Sarvam v2 model ID (default: `sarvam-105b-conversations`) |
| `--sarvam "<prompt>"` | Send one prompt to Sarvam AI, save to distill dataset + graph + local model |
| `--auto-train <n>` | Auto fine-tune `MiniGpt` every `n` new Sarvam exchanges (`0` = manual) |
| `--distill-stats` | Show accumulated Sarvam distillation dataset stats and exit |
| `--train <file>` | Ingest a local lore file (`topic\|text` or blank-line paragraphs) and save |
| `--train-dir <dir>` | Recursively ingest a `.md`/`.txt` lore pack directory (rebuilds BPE & embeddings) and save |
| `--train-lm [file]` | Train a fresh pure-Rust `MiniGpt` causal Transformer (default: built-in lore + `training/rp_corpus.txt` + `training/sarvam_distill.txt`) |
| `--lm-steps <n>` | Number of AdamW training steps for `--train-lm` (default: `3000`) |
| `--lm-path <file>` | Path to save/load the `MiniGpt` checkpoint (default: `models/gm_mini_gpt.bin`) |
| `--lm-gen "<prompt>"` | Generate a GM reply from the trained `MiniGpt` Transformer checkpoint |
| `--lm-temp <f>` | Sampling temperature for `--lm-gen` (`0.05..=2.5`, default: `0.55`) |
| `--lm-chars <n>` | Max characters to generate for `--lm-gen` (default: `260`) |
| `--ask "<prompt>"` | Send a single RP action/question, print GM reply + provenance, and save turn memory |
| `--eval` | Run the offline roleplay & graph-recall benchmark suite and exit |
| `--serve [port]` | Serve the localhost-only Gemini-inspired Roleplay Studio UI & world-graph viewer on `127.0.0.1:<port>` (default: `7878`) |
| `--compact` | Re-save `model.ckpt` (v3 compact) and `graph.db` (v2 compact) with FNV-1a checksums and print byte delta |
| `--stats` | Display active target, model, `MiniGpt` LM, distill, world graph, character, scene, reranker, and file byte counts |
| `--reset` | Delete active target's saved state and re-initialize from the built-in lore corpus |
| `-h`, `--help` | Show CLI usage information |

When no one-shot flag is supplied, `graph-chat-rs` launches the interactive roleplay REPL.

### Examples

```bash
# Start a named campaign slot and play interactively
./target/release/graph-chat-rs --slot northern-watch

# One-shot actions in an isolated slot
./target/release/graph-chat-rs --slot demo --ask "My name is Lira and I am a ranger"
./target/release/graph-chat-rs --slot demo --ask "I enter the Lantern and Anchor Tavern"

# Ingest a Markdown lore pack directory
./target/release/graph-chat-rs --slot demo --train-dir ./lore_pack --stats

# Compact and verify checksums on saved campaign files
./target/release/graph-chat-rs --slot demo --compact

# Open the localhost-only interactive world-graph explorer
./target/release/graph-chat-rs --slot demo --serve 7878
# Then visit http://127.0.0.1:7878/ in your browser
```

---

## Interactive REPL Commands

| Command | Description |
| --- | --- |
| `/help` | List all interactive commands |
| `/stats` | Show target, model, `MiniGpt` LM, distill, graph, character, scene, reranker, and file sizes |
| `/teacher <prompt>` | Query Sarvam AI teacher (requires `SARVAM_API_KEY`) and distill reply into dataset, graph, and local model |
| `/teacher-mode [m]` | Show or set teacher mode (`off \| on-demand \| fallback \| auto`) |
| `/distill-stats` | Show collected Sarvam teacher examples, bytes, models, and auto-train status |
| `/auto-train <n>` | Auto fine-tune `MiniGpt` every `n` new Sarvam exchanges (`0` = manual) |
| `/sheet` | Show persistent character sheet (name, role, stats, traits, gear, location) |
| `/inventory`, `/inv` | Show items carried in your pack |
| `/quests` | List active quests and rumors from the world graph |
| `/npcs` | List tracked NPCs and dispositions (`allied`, `hostile`, `known`) |
| `/conflicts` | Show detected canon contradictions resolved by recency |
| `/communities` | Summarize clustered regions and lore themes |
| `/slots` | List saved campaign slots under `<data-dir>/saves/` |
| `/save-as <slot>` | Save a snapshot of the current in-memory campaign to a named slot |
| `/load <slot>` | Switch to and load an existing named campaign save slot |
| `/roll [expr]` | Roll deterministic local dice (default: `d20`; e.g. `2d6+3`) |
| `/scene [state]` | Show or switch scene state (`exploration\|social\|stealth\|combat\|rest`) |
| `/explain` | Show multi-hop graph paths (`A -> B -> C`) and coreference resolutions behind the last reply |
| `/good`, `/bad` | Train the local MLP reranker on the last response's retrieval features |
| `/ranker-stats` | Show MLP reranker architecture, feedback counts, and last BCE loss |
| `/export-dot <file>` | Export the world graph as a Graphviz DOT map |
| `/prune [w]` | Prune stale nodes below weight `w` (default: `0.50`; preserves pinned canon & active quests) |
| `/consolidate [t]` | Merge duplicate facts above Jaccard threshold `t` (default: `0.80`) |
| `/graph [n]` | Summarize up to `n` world graph nodes (default: `12`) |
| `/search <query>` | Run multi-hop spreading-activation recall over lore and story memory |
| `/teach <fact>` | Store canon world lore or a note in graph memory + local model |
| `/train <path>` | Ingest a local lore file |
| `/train-dir <dir>` | Recursively ingest a `.md`/`.txt` lore pack directory |
| `/continue <seed>` | Generate lore/story continuation from the local n-gram model |
| `/lm <prompt>` | Generate a GM reply from the trained `MiniGpt` causal Transformer |
| `/lm-stats` | Show `MiniGpt` architecture, loss, perplexity, and checkpoint path |
| `/train-lm [steps]` | Fine-tune `MiniGpt` locally on `training/rp_corpus.txt` + `training/sarvam_distill.txt` + lore (+ active novel chapters, default: `400` steps) |
| `/decay` | Apply gentle memory weight decay (`factor=0.95`, `min_weight=0.10`) |
| `/save` | Persist model, graph, character sheet, and ranker to the active target |
| `/reset` | Reset active campaign state to the built-in lore corpus |
| `/quit`, `/exit` | Save active campaign state and exit (also saves on EOF) |

---

## Checkpoints & Integrity

Each campaign target (default `./data` or `./data/saves/<slot>/`) stores plain-text, human-inspectable files, plus the optional neural Transformer checkpoint in `models/` and teacher distillation corpora in `training/`:

| File | Format | Notes |
| --- | --- | --- |
| `model.ckpt` | `GRAPH_CHAT_MODEL\t3\tCOMPACT` | Grouped vocab/BPE, compact 3-decimal embeddings, trailing 64-bit FNV-1a `CHECKSUM` (backward-compatible loader for v1 and v2) |
| `graph.db` | `GRAPH_CHAT_MEMORY\t2\tCOMPACT` | Compact node/edge codes, `=` content dedup when matching label, omitted default `reinf=1`, trailing 64-bit FNV-1a `CHECKSUM` (backward-compatible loader for v1) |
| `character.sheet` | Key-value text | Player name, role, location, stats, traits, inventory, HP/stamina |
| `ranker.model` | `GRAPH_CHAT_RANKER\t1` | Serialized `6 -> 8 -> 1` MLP weights, feedback counts, and last BCE loss |
| `models/gm_mini_gpt.bin` | `GCHATLM1` binary | Pre-trained 3L/4H/`d_model=64`/`d_ff=128`/`ctx_len=64` `MiniGpt` Transformer (`108,992` params, `436,120 B`) with trailing 64-bit FNV-1a checksum |
| `training/sarvam_distill.jsonl` | JSONL | Deduplicated Sarvam teacher exchanges with timestamp, scene, model, and context |
| `training/sarvam_distill.txt` | `Player: / GM:` text | Automatically appended to `MiniGpt` training corpora for offline independence |

Any byte modification inside a checksummed `model.ckpt` (v3), `graph.db` (v2), or `models/gm_mini_gpt.bin` (`GCHATLM1`) is rejected at load time with a checksum mismatch error.

### Pre-trained `MiniGpt` Training Summary

Trained from scratch in pure Rust (`--release`, zero external crates) on built-in world lore + `training/rp_corpus.txt` + live distilled `training/sarvam_distill.txt` (`28,435 B`):

- **Architecture:** 3 Transformer blocks, 4 attention heads, `d_model=64`, `d_ff=128`, `ctx_len=64`, pre-norm `RMSNorm`, `SiLU` FFN, weight-tied token embeddings & LM head (`108,992` parameters)
- **Optimizer:** AdamW (`lr=4.5e-3 → 4e-4` cosine decay, warmup, `weight_decay=0.01`, grad clip `1.0`), `3,000` base steps (`79.24s`) + `400` distilled fine-tune steps (`11.44s`, `3,400` total)
- **Metrics:** Base train EMA `4.9373 → 1.3479`, val `1.9632` (`ppl 7.1`); after Sarvam distillation fine-tune: train EMA `1.3646`, val **`1.8187` (`ppl 6.2`)**
- **Artifact:** `models/gm_mini_gpt.bin` (`436,120 B`, FNV-1a checksummed)

---

## Offline Benchmark Results (`--eval`)

```text
=== graph-chat-rs Offline RP Benchmark ===
Lore Retrieval (12 queries):
  Recall@1: 100.0%
  Recall@3: 100.0%
  Recall@5: 100.0%
  MRR:      1.000
RP Continuity & Safety Checks:
  Character / Inventory Memory: 4/4 (100.0%)
  NPC Disposition & Conflicts:  3/3 (100.0%)
  Coreference Resolution:       2/2 (100.0%)
  Honest Abstention (OOV):      2/2 (100.0%)
Elapsed: 596.9 ms
```

---

## Roadmap Status

All 5 daily stages are complete — see [ROADMAP.md](./ROADMAP.md) for stage-by-stage history and acceptance criteria.

---

## License

This project is released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`) — see [LICENSE](./LICENSE).

It grants MIT-style permissions to everyone **except** Anthropic, PBC, its affiliates, and systems operating on its behalf (a source-available license derived from MIT, not an OSI-approved open-source license).
