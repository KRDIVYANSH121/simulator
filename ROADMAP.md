# graph-chat-rs Multi-Day Roadmap (Roleplay Simulator)

This roadmap breaks **`graph-chat-rs`** — an offline, pure-Rust **text-based roleplay simulator with graph memory** — into **credit-friendly, self-contained daily stages**. Build one stage per session based on your available credits while keeping the core invariant: **pure Rust `std` only (zero external crates, zero external AI APIs)**.

---

## Stage 1 — Core RP MVP *(Completed Today)*

- **Goal:** Ship a playable, offline-first Rust text-based roleplay simulator with a local pretrained lore/mechanics model, persistent spreading-activation world graph memory, hybrid Graph-RAG GM narrator, CLI flags, and interactive REPL.
- **Credit/Effort Tier:** Medium (Done)
- **Files Touched:**
  - `Cargo.toml`
  - `src/lib.rs`, `src/main.rs`
  - `src/tokenizer.rs`, `src/memory.rs`
  - `src/corpus.rs`, `src/model.rs`, `src/chat.rs`
  - `README.md`, `ROADMAP.md`
- **Acceptance Criteria:**
  - `cargo build` and `cargo test` pass with zero external crates and zero warnings.
  - Built-in offline corpus pretrains `LocalModel` with starter RP world lore and mechanics and seeds `KnowledgeGraph`.
  - Auto-extracted RP facts (player name, role/class, carried items, visited locations, met NPCs) and `/teach` canon lore persist across restarts in `data/model.ckpt` and `data/graph.db`.
  - Multi-hop spreading activation drives `/search` and hybrid Graph-RAG GM responses with provenance metadata.
  - `--data-dir`, `--train`, `--ask`, `--stats`, `--reset`, `--help`, and all REPL commands work cleanly.
- **Status:** Complete.

---

## Stage 2 — Lore Packs, Subword Embeddings & Character Sheets *(Completed)*

- **Goal:** Replace purely lexical matching with subword tokenization and dense local word embeddings, support multi-file Markdown lore packs, add structured player character sheets, and version checkpoints.
- **Credit/Effort Tier:** Medium (Done)
- **Files to Touch:**
  - `src/tokenizer.rs` (deterministic BPE merge table trainer/encoder/decoder)
  - `src/embeddings.rs` *(new)* (pure-Rust Skip-gram / Word2Vec or co-occurrence dense vectors with cosine similarity)
  - `src/corpus.rs` (recursive directory loader for `.md`/`.txt` lore packs using headings as topics/locations/factions)
  - `src/character.rs` *(new)* (persistent player character sheet: name, class/archetype, traits, stats, inventory, current location, HP/stamina/status)
  - `src/model.rs` (hybrid BM25 + embedding lore scoring, v2 checkpoint header with backward-compatible v1 reader)
  - `src/lib.rs` (export `embeddings` and `character`)
  - `src/main.rs` (add `--train-dir <dir>` and REPL commands `/train-dir <path>`, `/sheet`, `/inventory`)
- **Acceptance Criteria:**
  - BPE trainer learns merges deterministically from local lore and round-trips cleanly.
  - Dense embeddings place semantically related lore terms closer together (e.g., `tavern` closer to `innkeeper` than `starship`).
  - Markdown lore packs load recursively with section headings mapped to topics.
  - Player `/sheet` and `/inventory` persist across restarts and reflect auto-extracted RP actions (`i pick up X`, `i am a X`).
  - Checkpoint loader reads both v1 (Stage 1) and v2 files without losing state; unit tests pass.
- **Status:** Complete (41/41 unit tests passing, pure Rust `std`, v2 checkpoints with v1 fallback, release build clean).
- **Copy-Paste Prompt for Day 2:**
  > We are starting **Stage 2** of `/home/antigravity/KRDIVYANSH121/simulator` (see `ROADMAP.md`). Keep pure Rust `std` only with zero external crates and zero external APIs. This is a text-based roleplay simulator powered by graph memory. Implement: (1) a deterministic BPE subword tokenizer in `src/tokenizer.rs`, (2) pure-Rust dense embeddings in `src/embeddings.rs` trained on the local lore corpus, (3) recursive Markdown/text lore pack loading in `src/corpus.rs` using headings as topics, (4) a persistent player character sheet (`src/character.rs`) tracking name, role, stats, traits, inventory, and current location, (5) v2 checkpoint versioning (with v1 fallback) and hybrid BM25 + embedding scoring in `src/model.rs`, and (6) `--train-dir`, `/train-dir`, `/sheet`, and `/inventory` in `src/main.rs`. Add unit tests and verify with `cargo test`.

---

## Stage 3 — Rich World Graph: NPCs, Quests, Contradictions & Map Export *(Completed)*

- **Goal:** Upgrade `KnowledgeGraph` into a structured campaign world graph with typed RP relations, NPC affinity/disposition, quest state tracking, canon contradiction detection, memory consolidation/pruning, and Graphviz map export.
- **Credit/Effort Tier:** Medium (Done)
- **Files to Touch:**
  - `src/memory.rs` (typed `EdgeKind` variants such as `LocatedIn`, `Carries`, `AlliedWith`, `HostileTo`, `QuestFor`, `Knows`, `Prefers`, `IsA`, `Contradicts`; relation extraction for RP sentences; contradiction detection on conflicting lore/location/inventory facts; duplicate consolidation & low-weight pruning while pinning canon/active quests; simple community summaries; Graphviz DOT export)
  - `src/chat.rs` (update NPC trust/hostility on dialogue/actions, surface canon contradictions politely in GM narration, summarize active quests and nearby exits)
  - `src/main.rs` (add `/quests`, `/npcs`, `/export-dot <file>`, `/prune [min_weight]`, `/consolidate`, `/communities`)
- **Acceptance Criteria:**
  - Actions like `"I meet Mira at the market"`, `"I drop the torch"`, or `"Mira trusts me"` create/update typed RP edges.
  - Conflicting canon facts (e.g., changing a character's allegiance or moving an item) produce `Contradicts` edges and favor the newest state rather than contradicting blindly.
  - `/quests` and `/npcs` summarize active quests and NPC dispositions from graph state.
  - `/export-dot world.dot` produces valid Graphviz DOT markup representing locations, NPCs, items, and factions.
  - Persistence round-trips all new edge types cleanly; unit tests cover every new capability.
- **Status:** Complete (46/46 unit tests passing, zero external crates, release build clean).
- **Copy-Paste Prompt for Day 3:**
  > We are starting **Stage 3** of `/home/antigravity/KRDIVYANSH121/simulator` (see `ROADMAP.md`). Keep pure Rust `std` only with zero external crates. Enhance `src/memory.rs` for our text-based roleplay simulator with: (1) typed RP relation extraction (`LocatedIn`, `Carries`, `AlliedWith`, `HostileTo`, `QuestFor`, `Knows`, `IsA`, `Prefers`), (2) canon contradiction detection (`Contradicts` edge + recency resolution), (3) duplicate fact consolidation and stale-node pruning (preserving pinned canon/active quests), (4) lightweight community/region summaries, and (5) Graphviz DOT world-map export. Wire `/quests`, `/npcs`, `/export-dot`, `/prune`, `/consolidate`, and `/communities` into `src/main.rs` and update `src/chat.rs` to reflect NPC disposition and quest/conflict tracking. Add unit tests and run `cargo test`.

---

## Stage 4 — Scene State Machine, Dice/Skill Checks, Coreference & Story Recall *(Completed)*

- **Goal:** Make roleplay sessions dynamic and cohesive with a structured scene loop, deterministic local dice/skill checks, pronoun/coreference resolution, explicit multi-hop story recall (`"A -> B -> C"`), and a tiny pure-Rust MLP reranker trained on player feedback.
- **Credit/Effort Tier:** Large (Done)
- **Files to Touch:**
  - `src/rules.rs` *(new)* (local seeded PRNG dice roller `d20`/`2d6+mod`, difficulty class / skill checks, simple combat/stealth/persuasion resolution, scene state machine: exploration, social, stealth, combat, rest)
  - `src/ranker.rs` *(new)* (tiny pure-Rust 2-layer MLP with ReLU/sigmoid trained via SGD on retrieval features: BM25, embedding cosine, graph activation, hops, recency, reinforcement)
  - `src/memory.rs` (return predecessor paths from `spreading_activation` for explainable story recall)
  - `src/chat.rs` (resolve `"it"`/`"they"`/`"him"`/`"her"`/`"that"` against recent entity/topic stack; blend rolling turn context into retrieval; trigger skill checks on risky actions; ask clarifying prompts when ambiguity is high; accept `/good`/`/bad` feedback)
  - `src/lib.rs` (export `rules` and `ranker`)
  - `src/main.rs` (add `/roll <expr>`, `/scene`, `/explain`, `/good`, `/bad`, `/ranker-stats`)
- **Acceptance Criteria:**
  - Follow-ups like `"I talk to Mira"` → `"I ask her about the gate"` resolve `"her"` to `Mira` before graph retrieval.
  - Risky actions (e.g., `"I sneak past the guard"`) run a visible deterministic skill check driven by character stats and scene state.
  - `/explain` prints concrete multi-hop graph paths (`player -> met -> Mira -> guards -> citadel`) behind the last narration.
  - `/good` and `/bad` update and persist the local MLP reranker weights and improve ranking on unit tests.
  - All tests pass cleanly under `cargo test`.
- **Status:** Complete (55/55 unit tests passing, zero external crates, release build clean).
- **Copy-Paste Prompt for Day 4:**
  > We are starting **Stage 4** of `/home/antigravity/KRDIVYANSH121/simulator` (see `ROADMAP.md`). Keep pure Rust `std` only with zero external crates. Build: (1) a deterministic dice & scene state machine in `src/rules.rs` (`d20`/`NdM+K`, skill checks, exploration/social/stealth/combat/rest states), (2) path-tracking in `src/memory.rs` spreading activation for `"A -> B -> C"` story explanations, (3) lightweight coreference resolution (`it`/`they`/`him`/`her`/`that`) + rolling context fusion + calibrated ambiguity prompts in `src/chat.rs`, and (4) a small pure-Rust MLP reranker in `src/ranker.rs` trained locally via `/good` and `/bad` feedback. Add `/roll`, `/scene`, `/explain`, `/good`, `/bad`, and `/ranker-stats` to `src/main.rs`. Add thorough unit tests and verify with `cargo test`.

---

## Stage 5 — Save Slots, Local Web Graph Viewer & RP Eval Suite *(Completed)*

- **Goal:** Add campaign save slots, verify story continuity and retrieval quality with a repeatable offline RP benchmark suite, ship an optional zero-dependency localhost web viewer for exploring the world graph live, compress checkpoints, and polish release packaging.
- **Credit/Effort Tier:** Small–Medium (Done)
- **Files to Touch:**
  - `src/slots.rs` *(new)* or helper in `src/main.rs` (named campaign save slots under `data/saves/<slot>/` with save/load/list/copy)
  - `src/eval.rs` *(new)* or `tests/rp_eval.rs` (offline RP benchmark testing lore Recall@K, MRR, NPC/item/location memory recall, contradiction handling, and coreference accuracy)
  - `src/web.rs` *(new)* (minimal `std::net::TcpListener` localhost-only server serving JSON graph snapshots + self-contained HTML/Canvas/SVG interactive world-graph visualizer with zero external JS/CDN)
  - `src/model.rs` & `src/memory.rs` (compact checkpoint encoding with integrity checksum and backward-compatible text loading)
  - `src/main.rs` (add `--slot <name>`, `--eval`, `--serve [port]`, `--compact`, and REPL `/slots`, `/save-as <slot>`, `/load <slot>`)
  - `README.md` (document save slots, benchmark scores, visualizer usage, and release packaging)
- **Acceptance Criteria:**
  - `--slot <name>` and `/save-as`/`/load` isolate multiple campaigns cleanly without overwriting each other.
  - `cargo run -- --eval` runs offline in under 2 seconds and reports repeatable Recall@K, MRR, and RP memory accuracy.
  - `cargo run -- --serve 7878` opens a clean localhost-only interactive world-graph explorer with zero external assets.
  - Compact checkpoint format shrinks disk usage with lossless round-trip and checksum validation.
  - `cargo build --release` and `cargo test` succeed with zero warnings.
- **Status:** Complete (61/61 unit tests passing, release build clean with 0 warnings, zero external crates/CDN assets, `--eval` 100% Recall@1/MRR 1.000 in 596.9 ms, compact v3/v2 FNV-1a checksummed checkpoints with v1/v2 fallback).
- **Copy-Paste Prompt for Day 5:**
  > We are starting **Stage 5** of `/home/antigravity/KRDIVYANSH121/simulator` (see `ROADMAP.md`). Keep pure Rust `std` only with zero external crates and zero external CDN assets. Implement: (1) campaign save slots (`--slot`, `/slots`, `/save-as`, `/load`), (2) an offline roleplay & graph-recall benchmark suite (`--eval`) reporting Recall@K, MRR, and memory/contradiction accuracy, (3) a minimal localhost-only `std::net::TcpListener` world-graph visualizer (`--serve [port]`) serving an embedded HTML/Canvas/SVG UI, (4) compact checksummed checkpoint encoding in `model.rs`/`memory.rs` with backward-compatible loading, and (5) updated release docs in `README.md`. Verify with `cargo build --release` and `cargo test`.
