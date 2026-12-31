use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};

use crate::character::CharacterSheet;
use crate::corpus::{default_corpus, load_custom_corpus, load_lore_dir};
use crate::distill::{self, DistillExample, TeacherMode};
use crate::memory::{EdgeKind, KnowledgeGraph, NodeKind};
use crate::model::LocalModel;
use crate::novel::NovelIndex;
use crate::ranker::{MlpReranker, FEATURE_COUNT};
use crate::rules::SceneEngine;
use crate::tokenizer::{content_tokens, cosine_tf_similarity, jaccard_similarity, tokenize};
use crate::transformer::{MiniGpt, TrainConfig, TrainReport, TransformerConfig};
use crate::webfetch::{self, WebMode, WebSnippet};

const FALLBACK_MARKER: &str = "strong match in my offline";

/// Structured output returned by [`ChatbotEngine::respond`].
#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub reply: String,
    pub sources: Vec<String>,
    pub graph_hits: usize,
    pub confidence: f64,
    pub mode: &'static str,
}

/// Hybrid offline roleplay simulator and narrator combining a local BM25/TF-IDF +
/// dense embedding + n-gram model, a persistent spreading-activation knowledge
/// graph, player character sheet, scene/dice rules engine, local MLP reranker,
/// optional any-novel index, and optional web grounding.
pub struct ChatbotEngine {
    pub model: LocalModel,
    pub graph: KnowledgeGraph,
    pub character: CharacterSheet,
    pub rules: SceneEngine,
    pub ranker: MlpReranker,
    pub novel: Option<NovelIndex>,
    pub lm: Option<MiniGpt>,
    pub teacher_mode: TeacherMode,
    pub sarvam_model: String,
    pub distill_jsonl_path: PathBuf,
    pub distill_txt_path: PathBuf,
    pub lm_path: PathBuf,
    pub auto_distill_every: usize,
    pub pending_distill_turns: usize,
    pub web_mode: WebMode,
    pub last_explanation: Vec<String>,
    pub last_candidate_features: Option<[f64; FEATURE_COUNT]>,
    recent_entities: Vec<(String, &'static str)>,
    recent_context_tokens: Vec<String>,
    pub last_turn_id: Option<u64>,
    pub turn_counter: u64,
}

struct RankedCandidate {
    score: f64,
    coverage: f64,
    text: String,
    tokens: Vec<String>,
    source: String,
    from_graph: bool,
    from_model: bool,
    user_memory: bool,
    node_id: Option<u64>,
    features: [f64; FEATURE_COUNT],
    path: Vec<u64>,
}

impl ChatbotEngine {
    pub fn new(model: LocalModel, graph: KnowledgeGraph) -> Self {
        Self {
            model,
            graph,
            character: CharacterSheet::new(),
            rules: SceneEngine::default(),
            ranker: MlpReranker::new(),
            novel: None,
            lm: None,
            teacher_mode: TeacherMode::OnDemand,
            sarvam_model: distill::default_sarvam_model(),
            distill_jsonl_path: PathBuf::from(distill::DEFAULT_DISTILL_JSONL_PATH),
            distill_txt_path: PathBuf::from(distill::DEFAULT_DISTILL_TXT_PATH),
            lm_path: PathBuf::from("models/gm_mini_gpt.bin"),
            auto_distill_every: 0,
            pending_distill_turns: 0,
            web_mode: WebMode::OnDemand,
            last_explanation: Vec::new(),
            last_candidate_features: None,
            recent_entities: Vec::new(),
            recent_context_tokens: Vec::new(),
            last_turn_id: None,
            turn_counter: 0,
        }
    }

    /// Initializes an engine trained on the built-in offline RP world lore corpus
    /// and seeded into the graph.
    pub fn from_builtin() -> Self {
        let mut model = LocalModel::new();
        model.train_from_entries(&default_corpus());
        let graph = KnowledgeGraph::new();
        let mut engine = Self::new(model, graph);
        engine.seed_graph_from_model();
        engine
    }

    /// Idempotently populates Topic nodes, Fact nodes, and `PartOf`/`Mentions` edges
    /// from the documents stored in `self.model`.
    pub fn seed_graph_from_model(&mut self) {
        let docs: Vec<(String, Vec<String>, String)> = self
            .model
            .docs()
            .iter()
            .map(|d| (d.topic.clone(), d.tags.clone(), d.text.clone()))
            .collect();

        for (topic, tags, text) in docs {
            let topic_id = self.graph.add_node(
                NodeKind::Topic,
                &topic,
                &format!("Topic: {}", topic),
                1.5,
                vec![topic.clone()],
            );
            let mut fact_tags = tags;
            if !fact_tags.iter().any(|t| t.eq_ignore_ascii_case(&topic)) {
                fact_tags.push(topic.clone());
            }
            let fact_id = self.graph.record_fact(&text, fact_tags);
            self.graph.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.0);
        }
    }

    /// Loads persisted Stage 4 MLP reranker weights if present.
    pub fn load_stage4(&mut self, ranker_path: &Path) {
        if ranker_path.exists() {
            if let Ok(ranker) = MlpReranker::load_from_file(ranker_path) {
                self.ranker = ranker;
            }
        }
    }

    /// Saves persisted Stage 4 MLP reranker weights.
    pub fn save_stage4(&self, ranker_path: &Path) -> io::Result<()> {
        self.ranker.save_to_file(ranker_path)
    }

    /// Applies player `/good` (`positive = true`) or `/bad` (`positive = false`) feedback
    /// to the local MLP reranker using the most recent turn's retrieval features.
    pub fn submit_feedback(&mut self, positive: bool) -> Result<String, &'static str> {
        let Some(features) = self.last_candidate_features else {
            return Err("No recent Graph-RAG/retrieval response to rate yet. Chat first, then use /good or /bad.");
        };
        let loss = self.ranker.record_feedback(&features, positive);
        let label = if positive { "positive (/good)" } else { "negative (/bad)" };
        Ok(format!(
            "Recorded {label} feedback (loss={loss:.4}). {}",
            self.ranker.stats_summary()
        ))
    }

    /// Formats the multi-hop graph paths and reasoning notes behind the last GM response.
    pub fn format_last_explanation(&self) -> String {
        if self.last_explanation.is_empty() {
            return "No multi-hop graph explanation recorded for the last turn yet. Ask a lore or RP question first.".to_string();
        }
        let mut out = String::from("Last narration trace:\n");
        for (i, line) in self.last_explanation.iter().enumerate() {
            out.push_str(&format!("  {}. {line}\n", i + 1));
        }
        out.trim_end().to_string()
    }

    /// Resolves pronouns (`it`, `that`, `him`, `her`, `them`, `they`) against recently
    /// mentioned entities so follow-up RP lines stay grounded.
    pub fn resolve_coreferences(&self, input: &str) -> (String, Vec<(String, String)>) {
        if self.recent_entities.is_empty() {
            return (input.to_string(), Vec::new());
        }

        let pick = |wanted: &[&str]| -> Option<&str> {
            self.recent_entities
                .iter()
                .rev()
                .find(|(_, kind)| wanted.contains(kind))
                .map(|(name, _)| name.as_str())
        };

        let mut replacements = Vec::new();
        let mut out_words = Vec::new();

        for raw_word in input.split_whitespace() {
            let leading: String = raw_word
                .chars()
                .take_while(|c| !c.is_alphanumeric() && *c != '\'')
                .collect();
            let trailing: String = raw_word
                .chars()
                .rev()
                .take_while(|c| !c.is_alphanumeric() && *c != '\'')
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            let start = leading.len();
            let end = raw_word.len().saturating_sub(trailing.len());
            if start >= end {
                out_words.push(raw_word.to_string());
                continue;
            }
            let core = &raw_word[start..end];
            let low = core.to_ascii_lowercase();

            let target_opt = match low.as_str() {
                "her" | "she" => pick(&["person_f", "person"]),
                "him" | "he" => pick(&["person_m", "person"]),
                "them" | "they" => pick(&["person", "person_f", "person_m", "thing"]),
                "it" | "that" => pick(&["thing", "place"]),
                _ => None,
            };

            if let Some(target) = target_opt {
                replacements.push((core.to_string(), target.to_string()));
                out_words.push(format!("{leading}{target}{trailing}"));
            } else {
                out_words.push(raw_word.to_string());
            }
        }

        (out_words.join(" "), replacements)
    }

    fn track_recent_entities(&mut self, text: &str) {
        let lower = text.to_lowercase();
        let mut record = |raw_name: &str, hint: &'static str| {
            let clean = strip_leading_article(&trim_rp_value(raw_name)).to_string();
            if clean.is_empty() || clean.split_whitespace().count() > 5 {
                return;
            }
            let final_hint = if hint == "person" {
                infer_person_hint(&clean)
            } else {
                hint
            };
            self.recent_entities
                .retain(|(n, _)| !n.eq_ignore_ascii_case(&clean));
            self.recent_entities.push((clean, final_hint));
            if self.recent_entities.len() > 8 {
                self.recent_entities.remove(0);
            }
        };

        for prefix in [
            "i meet ",
            "i met ",
            "i talk to ",
            "i speak with ",
            "i speak to ",
            "i greet ",
            "i approach ",
            "i trust ",
            "i ally with ",
            "i attack ",
        ] {
            if let Some(rest) = extract_after_prefix(text, &lower, &[prefix]) {
                let name = rest
                    .split(&['.', '!', ',', ';'][..])
                    .next()
                    .unwrap_or(rest)
                    .split(" at ")
                    .next()
                    .unwrap_or(rest);
                record(name, "person");
            }
        }
        for prefix in ["i pick up ", "i take ", "i grab ", "i carry ", "i examine "] {
            if let Some(rest) = extract_after_prefix(text, &lower, &[prefix]) {
                let name = rest
                    .split(&['.', '!', ',', ';'][..])
                    .next()
                    .unwrap_or(rest);
                record(name, "thing");
            }
        }
        for prefix in ["i enter ", "i go to ", "i travel to ", "i walk into "] {
            if let Some(rest) = extract_after_prefix(text, &lower, &[prefix]) {
                let name = rest
                    .split(&['.', '!', ',', ';'][..])
                    .next()
                    .unwrap_or(rest);
                record(name, "place");
            }
        }
        // Also remember known NPC names mentioned directly.
        for (name, hint) in [
            ("Mara Voss", "person_f"),
            ("Scholar Lyra", "person_f"),
            ("Lyra", "person_f"),
            ("Torin Ironhand", "person_m"),
            ("Torin", "person_m"),
            ("Captain Kaelen", "person_m"),
            ("Kaelen", "person_m"),
            ("Zev", "person_m"),
            ("Bram", "person_m"),
        ] {
            if lower.contains(&name.to_lowercase()) {
                record(name, hint);
            }
        }
    }

    /// Processes a player turn (dialogue, RP action, `*emote*`, or lore query),
    /// resolves coreferences, runs skill checks for risky actions, updates graph
    /// memory, and returns a grounded offline GM response.
    pub fn respond(&mut self, user_input: &str) -> ChatResponse {
        let trimmed = user_input.trim();
        if trimmed.is_empty() {
            return ChatResponse {
                reply: "The fire crackles softly. Speak, declare an action (*looks around*), or type /help for commands.".to_string(),
                sources: Vec::new(),
                graph_hits: 0,
                confidence: 1.0,
                mode: "intent",
            };
        }

        self.last_explanation.clear();
        self.last_candidate_features = None;

        if self.teacher_mode == TeacherMode::Auto && distill::has_sarvam_key() {
            match self.ask_sarvam_and_distill(trimmed) {
                Ok(resp) => return resp,
                Err(err) => {
                    self.last_explanation
                        .push(format!("sarvam-teacher unavailable (offline fallback): {err}"));
                }
            }
        }

        let is_emote = trimmed.starts_with('*') && trimmed.ends_with('*') && trimmed.len() > 2;
        let raw_effective = if is_emote {
            trimmed[1..trimmed.len() - 1].trim()
        } else {
            trimmed
        };

        // Resolve pronouns against recent entities BEFORE graph memory recording & retrieval.
        let (resolved_effective, coref_notes) = self.resolve_coreferences(raw_effective);
        for (pronoun, target) in &coref_notes {
            self.last_explanation
                .push(format!("coref: \"{pronoun}\" -> \"{target}\""));
        }

        let conflicts_before = self.graph.contradictions().len();
        let user_turn_id = self
            .graph
            .record_turn("user", &resolved_effective, self.last_turn_id);
        self.last_turn_id = Some(user_turn_id);
        self.turn_counter += 1;

        // Track entities and check for risky actions / scene shifts.
        self.track_recent_entities(&resolved_effective);
        let check_badge = if let Some(risky) = SceneEngine::detect_risky_action(&resolved_effective) {
            let stat_val = match risky.stat {
                "STR" => self.character.stats.strength,
                "AGI" => self.character.stats.agility,
                "INT" => self.character.stats.intellect,
                "CHA" => self.character.stats.charisma,
                _ => 10,
            };
            self.rules.set_scene(risky.next_scene);
            let check = self
                .rules
                .skill_check(risky.label, risky.stat, stat_val, risky.dc);
            self.last_explanation.push(format!(
                "scene -> {} | {}",
                risky.next_scene,
                check.format_badge()
            ));
            Some(check)
        } else {
            if let Some(next_scene) = SceneEngine::detect_scene_shift(&resolved_effective) {
                self.rules.set_scene(next_scene);
            }
            None
        };

        let lower = resolved_effective.to_lowercase();
        let cleaned = lower
            .trim_matches(|c: char| !c.is_alphanumeric() && c != ' ' && c != '\'')
            .trim();

        let mut derived_ids: Vec<u64> = Vec::new();
        let mut response = if let Some(resp) = self.handle_direct_intent(
            &resolved_effective,
            cleaned,
            is_emote,
            user_turn_id,
            &mut derived_ids,
        ) {
            resp
        } else if let Some(topic) = extract_memory_recall_topic(&lower) {
            self.handle_memory_recall(&topic, user_turn_id, &mut derived_ids)
        } else if let Some(target) = extract_look_target(&lower) {
            self.handle_look_action(&target, user_turn_id, is_emote, &mut derived_ids)
        } else {
            self.handle_graph_rag(&resolved_effective, user_turn_id, is_emote, &mut derived_ids)
        };

        if let Some(check) = check_badge {
            let outcome_line = if check.success {
                "Your attempt succeeds cleanly."
            } else {
                "Your attempt falters, raising tension in the scene."
            };
            response.reply = format!("{}\n{} {}", check.format_badge(), outcome_line, response.reply);
        }

        let all_conflicts = self.graph.contradictions();
        if all_conflicts.len() > conflicts_before {
            let latest = &all_conflicts[all_conflicts.len() - 1];
            if !response.reply.contains("Canon update:") {
                response.reply.push_str(&format!(
                    "\n[Canon update: {} — honoring the newest entry.]",
                    latest.reason
                ));
            }
        }

        // Update rolling context window (latest 10 content tokens).
        for tok in content_tokens(&resolved_effective) {
            if self.recent_context_tokens.last().map(String::as_str) != Some(tok.as_str()) {
                self.recent_context_tokens.push(tok);
            }
        }
        if self.recent_context_tokens.len() > 10 {
            let drop_n = self.recent_context_tokens.len() - 10;
            self.recent_context_tokens.drain(0..drop_n);
        }

        let assistant_turn_id = self
            .graph
            .record_turn("assistant", &response.reply, self.last_turn_id);
        self.last_turn_id = Some(assistant_turn_id);
        self.turn_counter += 1;

        let mut seen = HashSet::new();
        for node_id in derived_ids.into_iter().take(4) {
            if node_id != user_turn_id && node_id != assistant_turn_id && seen.insert(node_id) {
                self.graph
                    .add_edge(assistant_turn_id, node_id, EdgeKind::DerivedFrom, 1.0);
            }
        }

        if self.teacher_mode == TeacherMode::Fallback
            && distill::has_sarvam_key()
            && (response.confidence < 0.35 || response.reply.contains(FALLBACK_MARKER))
        {
            if let Ok(teacher_resp) = self.ask_sarvam_and_distill(trimmed) {
                return teacher_resp;
            }
        }

        response
    }

    /// Teaches a single world lore fact interactively, storing it in both the knowledge graph
    /// and the local retrieval/generation model.
    pub fn teach_fact(&mut self, fact: &str) -> u64 {
        let clean = fact.trim();
        let topic_id = self.graph.add_node(
            NodeKind::Topic,
            "user-taught",
            "World lore and facts taught by the player",
            1.6,
            vec!["user-taught".to_string()],
        );
        let fact_id = self
            .graph
            .record_fact(clean, vec!["user-taught".to_string()]);
        self.graph.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.2);
        self.model.train_from_text("user-taught", clean);
        fact_id
    }

    /// Loads a custom lore pack file, trains the local model, and indexes all entries in the graph.
    pub fn ingest_file(&mut self, path: &Path) -> io::Result<usize> {
        let entries = load_custom_corpus(path)?;
        for (topic, text) in &entries {
            self.model.train_from_text(topic, text);
            let topic_id = self.graph.add_node(
                NodeKind::Topic,
                topic,
                &format!("Topic: {}", topic),
                1.5,
                vec![topic.clone()],
            );
            let fact_id = self.graph.record_fact(text, vec![topic.clone()]);
            self.graph.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.0);
        }
        Ok(entries.len())
    }

    /// Recursively loads Markdown and text lore packs from `dir`, batch-trains the local
    /// model (rebuilding IDF, BPE merges, and dense embeddings), and indexes all facts into
    /// the world graph.
    pub fn ingest_dir(&mut self, dir: &Path) -> io::Result<usize> {
        let entries = load_lore_dir(dir)?;
        if !entries.is_empty() {
            self.model.train_from_lore_entries(&entries);
            for entry in &entries {
                let topic_id = self.graph.add_node(
                    NodeKind::Topic,
                    &entry.topic,
                    &format!("Topic: {}", entry.topic),
                    1.5,
                    entry.tags.clone(),
                );
                let mut fact_tags = entry.tags.clone();
                if !fact_tags.iter().any(|t| t.eq_ignore_ascii_case(&entry.topic)) {
                    fact_tags.push(entry.topic.clone());
                }
                let fact_id = self.graph.record_fact(&entry.text, fact_tags);
                self.graph.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.0);
            }
        }
        Ok(entries.len())
    }

    /// Indexes a shared novel (replacing the active world graph & model with the novel's
    /// chapters, characters, dialogue quotes, locations, and plot chunks) so any novel can
    /// be roleplayed offline immediately.
    pub fn import_novel_text(
        &mut self,
        title_hint: &str,
        raw_text: &str,
        starting_chapter: Option<usize>,
        active_character: Option<&str>,
    ) -> NovelIndex {
        let mut index = NovelIndex::from_text(title_hint, raw_text);
        if let Some(ch) = starting_chapter {
            index.set_starting_chapter(ch);
        }
        if let Some(pov) = active_character {
            if !pov.trim().is_empty() {
                index.set_active_character(pov);
            }
        }

        // Build a dedicated local model & world graph from the novel prose.
        let mut model = LocalModel::new();
        for (topic, chunk) in &index.lore_chunks {
            model.train_from_text(topic, chunk);
        }
        let mut graph = KnowledgeGraph::new();
        let novel_topic = graph.add_node(
            NodeKind::Topic,
            &index.title,
            &format!("Novel: {}", index.title),
            2.0,
            vec!["novel".to_string(), "pinned".to_string()],
        );

        let mut char_ids: Vec<(String, u64)> = Vec::new();
        for ch in &index.characters {
            let desc = if let Some(q) = ch.quotes.first() {
                format!("{} (character in {}; sample line: \"{}\")", ch.name, index.title, q)
            } else {
                format!("{} (character in {})", ch.name, index.title)
            };
            let cid = graph.add_node(
                NodeKind::Entity,
                &ch.name,
                &desc,
                (1.2 + (ch.mentions as f64).min(20.0) * 0.05).min(2.2),
                vec!["npc".to_string(), "novel".to_string(), "pinned".to_string()],
            );
            graph.add_edge(cid, novel_topic, EdgeKind::PartOf, 1.2);
            char_ids.push((ch.name.clone(), cid));
        }

        let mut loc_ids: Vec<(String, u64)> = Vec::new();
        for loc in &index.locations {
            let lid = graph.add_node(
                NodeKind::Entity,
                loc,
                &format!("Location in {}: {}", index.title, loc),
                1.4,
                vec!["location".to_string(), "novel".to_string(), "pinned".to_string()],
            );
            graph.add_edge(lid, novel_topic, EdgeKind::PartOf, 1.1);
            loc_ids.push((loc.clone(), lid));
        }

        for (topic, chunk) in &index.lore_chunks {
            let fid = graph.record_fact(
                chunk,
                vec![topic.clone(), "novel".to_string(), "canon".to_string()],
            );
            graph.add_edge(fid, novel_topic, EdgeKind::PartOf, 1.0);
            let low = chunk.to_lowercase();
            for (cname, cid) in &char_ids {
                if low.contains(&cname.to_lowercase()) {
                    graph.add_edge(fid, *cid, EdgeKind::Mentions, 1.1);
                }
            }
            for (lname, lid) in &loc_ids {
                if low.contains(&lname.to_lowercase()) {
                    graph.add_edge(fid, *lid, EdgeKind::Mentions, 1.0);
                }
            }
        }

        self.model = model;
        self.graph = graph;
        self.character = CharacterSheet::new();
        if let Some(pov) = index.active_character.clone() {
            self.character.set_name(&pov);
            self.character.set_role("protagonist");
        }
        if let Some(loc) = index.locations.first() {
            self.character.set_location(loc);
        }
        self.recent_entities.clear();
        self.recent_context_tokens.clear();
        self.last_explanation.clear();
        self.last_candidate_features = None;
        self.last_turn_id = None;
        self.novel = Some(index.clone());
        index
    }

    /// Loads a novel file (`.txt`/`.md`) and indexes it as the active roleplay world.
    pub fn import_novel_file(
        &mut self,
        path: &Path,
        starting_chapter: Option<usize>,
        active_character: Option<&str>,
    ) -> io::Result<NovelIndex> {
        let text = std::fs::read_to_string(path)?;
        let hint = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Shared Novel");
        Ok(self.import_novel_text(hint, &text, starting_chapter, active_character))
    }

    /// Fetches canon info from the public web (Wikipedia search or direct URL) and caches
    /// it into both `self.graph` and `self.model` so future turns remain offline.
    pub fn web_lookup_and_cache(&mut self, query_or_url: &str) -> Result<WebSnippet, String> {
        if self.web_mode == WebMode::Off {
            return Err("web access is disabled (enable with --web or /web-mode on-demand)".to_string());
        }
        let snippet = webfetch::lookup(query_or_url)?;
        let topic_id = self.graph.add_node(
            NodeKind::Topic,
            &snippet.title,
            &format!("Web source ({}): {}", snippet.source_kind, snippet.url),
            1.6,
            vec!["web-cached".to_string(), snippet.source_kind.to_string()],
        );
        let fact_id = self.graph.record_fact(
            &snippet.text,
            vec![
                "web-cached".to_string(),
                snippet.source_kind.to_string(),
                snippet.title.clone(),
            ],
        );
        self.graph.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.3);
        self.model.train_from_text(&snippet.title, &snippet.text);
        Ok(snippet)
    }

    /// Persists `novel.meta` if a novel is currently loaded.
    pub fn save_novel(&self, path: &Path) -> io::Result<()> {
        if let Some(ref novel) = self.novel {
            novel.save_to_file(path)?;
        }
        Ok(())
    }

    /// Loads `novel.meta` into `self.novel` if present and valid.
    pub fn load_novel(&mut self, path: &Path) {
        if path.is_file() {
            if let Ok(index) = NovelIndex::load_from_file(path) {
                self.novel = Some(index);
            }
        }
    }

    /// Loads a checksummed `MiniGpt` causal Transformer checkpoint if present and valid.
    pub fn load_lm(&mut self, path: &Path) -> bool {
        if path.is_file() {
            if let Ok(lm) = MiniGpt::load_from_file(path) {
                self.lm = Some(lm);
                return true;
            }
        }
        false
    }

    /// Saves the active `MiniGpt` checkpoint if loaded.
    pub fn save_lm(&self, path: &Path) -> io::Result<()> {
        if let Some(ref lm) = self.lm {
            lm.save_to_file(path)?;
        }
        Ok(())
    }

    /// Combines built-in world lore formatted as `Player: ... / GM: ...` exchanges,
    /// the extra RP corpus, and any accumulated Sarvam teacher distillation exchanges
    /// so validation and fine-tuning absorb live responses for offline independence.
    pub fn build_lm_corpus(&self, extra_corpus: &str) -> String {
        let mut out = String::new();
        for entry in default_corpus() {
            let topic = entry.topic.replace('_', " ");
            out.push_str(&format!(
                "Player: Tell me about {topic}.\nGM: {}\n\n",
                entry.text.trim()
            ));
        }
        let extra = extra_corpus.trim();
        if !extra.is_empty() {
            out.push_str(extra);
            out.push_str("\n\n");
        }
        let distilled = distill::load_distill_corpus(&self.distill_txt_path);
        let dtrim = distilled.trim();
        if !dtrim.is_empty() {
            out.push_str(dtrim);
            out.push_str("\n\n");
        }
        out
    }

    /// Builds a compact system prompt grounding the Sarvam teacher model in the
    /// active scene, character sheet, novel (if any), and top graph-memory facts.
    pub fn build_teacher_system_prompt(&self, user_input: &str) -> String {
        let mut sys = format!(
            "You are the atmospheric Game Master for a text-based roleplay simulator. \
Current scene: {}. Reply in 2 to 4 vivid, grounded sentences without meta-commentary, \
bullet lists, or speaker prefixes. Stay consistent with the lore and player state below.\n",
            self.rules.scene
        );
        if let Some(name) = self.character.name.as_deref() {
            let role = self.character.role.as_deref().unwrap_or("traveler");
            let loc = self.character.location.as_deref().unwrap_or("unknown");
            sys.push_str(&format!("Player: {name} ({role}), location: {loc}.\n"));
        }
        if !self.character.inventory.is_empty() {
            sys.push_str(&format!(
                "Inventory: {}.\n",
                self.character.inventory.join(", ")
            ));
        }
        if let Some(ref novel) = self.novel {
            sys.push_str(&format!(
                "Active novel: \"{}\" (starting chapter {}).",
                novel.title, novel.starting_chapter
            ));
            if let Some(ref pov) = novel.active_character {
                sys.push_str(&format!(" POV character: {pov}."));
            }
            sys.push('\n');
        }
        let hits = self.graph.retrieve_relevant(user_input, 2, 4);
        if !hits.is_empty() {
            sys.push_str("Relevant world memory:\n");
            for (_, node, _) in hits {
                let preview: String = node.content.chars().take(180).collect();
                sys.push_str(&format!("- {preview}\n"));
            }
        }
        sys
    }

    /// Queries Sarvam AI as the teacher GM, records the exchange into the local
    /// distillation dataset (`sarvam_distill.jsonl` + `sarvam_distill.txt`), teaches
    /// the reply into graph memory + `LocalModel`, and optionally triggers automatic
    /// `MiniGpt` fine-tuning every `auto_distill_every` turns.
    pub fn ask_sarvam_and_distill(&mut self, user_input: &str) -> Result<ChatResponse, String> {
        let prompt = user_input.trim();
        if prompt.is_empty() {
            return Err("prompt cannot be empty".to_string());
        }
        let system_prompt = self.build_teacher_system_prompt(prompt);
        let reply = distill::call_sarvam(prompt, &system_prompt, &self.sarvam_model, 320, 0.72)?;

        let context_summary = format!(
            "scene={}; char={}; novel={}",
            self.rules.scene,
            self.character.name.as_deref().unwrap_or("unnamed"),
            self.novel.as_ref().map(|n| n.title.as_str()).unwrap_or("builtin")
        );
        let ex = DistillExample {
            timestamp_unix: distill::unix_timestamp_now(),
            scene: self.rules.scene.to_string(),
            model: self.sarvam_model.clone(),
            prompt: prompt.to_string(),
            reply: reply.clone(),
            context_summary,
        };
        let recorded = distill::record_distill_example(
            &self.distill_jsonl_path,
            &self.distill_txt_path,
            &ex,
        )
        .unwrap_or(false);

        // Immediately teach the local offline Graph-RAG + LocalModel so future recall
        // works even without an API key or internet access.
        let user_turn_id = self.graph.record_turn("user", prompt, self.last_turn_id);
        let assistant_turn_id = self
            .graph
            .record_turn("assistant", &reply, Some(user_turn_id));
        self.last_turn_id = Some(assistant_turn_id);
        self.turn_counter += 2;

        let topic_id = self.graph.add_node(
            NodeKind::Topic,
            "sarvam-distilled",
            "Roleplay lore and dialogue distilled from Sarvam AI teacher",
            1.5,
            vec!["distilled".to_string(), "sarvam".to_string()],
        );
        let fact_id = self.graph.record_fact(
            &reply,
            vec!["distilled".to_string(), self.rules.scene.to_string()],
        );
        self.graph.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.1);
        self.graph
            .add_edge(assistant_turn_id, fact_id, EdgeKind::DerivedFrom, 1.1);
        self.model.train_from_text("sarvam-distilled", &reply);

        let mut auto_note = String::new();
        if recorded {
            self.pending_distill_turns += 1;
            self.last_explanation.push(format!(
                "distilled -> {} & {} (+graph/model)",
                self.distill_jsonl_path.display(),
                self.distill_txt_path.display()
            ));
            if self.auto_distill_every > 0 && self.pending_distill_turns >= self.auto_distill_every
            {
                let extra = std::fs::read_to_string("training/rp_corpus.txt").unwrap_or_default();
                let tcfg = TrainConfig {
                    steps: 150,
                    warmup_steps: 15,
                    learning_rate: 1.5e-3,
                    min_lr: 3e-4,
                    log_every: 0,
                    ..TrainConfig::default()
                };
                let (report, _) = self.finetune_lm(&extra, &tcfg);
                let _ = self.save_lm(&self.lm_path);
                self.pending_distill_turns = 0;
                auto_note = format!(
                    "auto-trained MiniGpt (150 steps, loss={:.3}, val={:.3})",
                    report.final_loss, report.val_loss
                );
                self.last_explanation.push(auto_note.clone());
            }
        }

        let mut sources = vec![format!("sarvam:{}", self.sarvam_model)];
        if recorded {
            sources.push("distill:saved".to_string());
        }
        if !auto_note.is_empty() {
            sources.push("lm:auto-trained".to_string());
        }

        Ok(ChatResponse {
            reply,
            sources,
            graph_hits: 1,
            confidence: 0.92,
            mode: "sarvam-distill",
        })
    }

    /// Initializes a fresh `MiniGpt` Transformer from the combined RP corpus and trains it.
    pub fn train_lm(
        &mut self,
        extra_corpus: &str,
        cfg: TransformerConfig,
        tcfg: &TrainConfig,
        seed: u64,
    ) -> (TrainReport, usize) {
        let corpus = self.build_lm_corpus(extra_corpus);
        let corpus_bytes = corpus.len();
        let mut model = MiniGpt::from_corpus(&corpus, cfg, seed);
        let report = model.train(&corpus, tcfg);
        self.lm = Some(model);
        (report, corpus_bytes)
    }

    /// Fine-tunes the loaded `MiniGpt` Transformer on additional RP/novel text (or initializes
    /// a fresh default-config model if none is loaded yet).
    pub fn finetune_lm(&mut self, extra_corpus: &str, tcfg: &TrainConfig) -> (TrainReport, usize) {
        let corpus = if let Some(ref novel) = self.novel {
            let mut buf = self.build_lm_corpus(extra_corpus);
            for ch in &novel.chapters {
                if !ch.summary.trim().is_empty() {
                    buf.push_str(&format!(
                        "Player: What happens in {}?\nGM: {}\n\n",
                        ch.title.trim(),
                        ch.summary.trim()
                    ));
                }
            }
            buf
        } else {
            self.build_lm_corpus(extra_corpus)
        };
        let corpus_bytes = corpus.len();
        if let Some(ref mut lm) = self.lm {
            let report = lm.train(&corpus, tcfg);
            (report, corpus_bytes)
        } else {
            let cfg = TransformerConfig::default_rp(0);
            let mut model = MiniGpt::from_corpus(&corpus, cfg, tcfg.seed ^ 0xa5a5);
            let report = model.train(&corpus, tcfg);
            self.lm = Some(model);
            (report, corpus_bytes)
        }
    }

    /// Generates an autoregressively sampled GM reply from the loaded `MiniGpt` Transformer.
    pub fn generate_lm_reply(&self, prompt: &str, max_chars: usize, seed: u64) -> Option<String> {
        let lm = self.lm.as_ref()?;
        let trimmed = prompt.trim();
        let formatted = if trimmed.contains("GM:") {
            trimmed.to_string()
        } else if trimmed.starts_with("Player:") {
            format!("{trimmed}\nGM:")
        } else {
            format!("Player: {trimmed}\nGM:")
        };
        let mut raw = lm.generate(&formatted, max_chars, 0.55, 8, seed);
        if let Some(idx) = raw.find("\nPlayer:") {
            raw.truncate(idx);
        } else if let Some(idx) = raw.find("Player:") {
            raw.truncate(idx);
        }
        Some(raw.trim().to_string())
    }

    pub fn save_state(&self, model_path: &Path, graph_path: &Path) -> io::Result<()> {
        self.model.save_to_file(model_path)?;
        self.graph.save_to_file(graph_path)?;
        Ok(())
    }

    /// Saves the local model (v2 checkpoint), world graph, and character sheet.
    pub fn save_all(
        &self,
        model_path: &Path,
        graph_path: &Path,
        character_path: &Path,
    ) -> io::Result<()> {
        self.save_state(model_path, graph_path)?;
        self.character.save_to_file(character_path)?;
        Ok(())
    }

    /// Loads saved model and graph files if both exist and parse cleanly;
    /// otherwise initializes a fresh engine from the built-in lore corpus.
    pub fn load_or_init(model_path: &Path, graph_path: &Path) -> Self {
        if model_path.exists() && graph_path.exists() {
            if let (Ok(model), Ok(graph)) = (
                LocalModel::load_from_file(model_path),
                KnowledgeGraph::load_from_file(graph_path),
            ) {
                let mut engine = Self::new(model, graph);
                engine.hydrate_character_from_graph();
                return engine;
            }
        }
        Self::from_builtin()
    }

    /// Loads model (v2 or legacy v1), world graph, and character sheet (hydrating
    /// character state from graph memory when upgrading from a Stage 1 save directory).
    pub fn load_or_init_all(
        model_path: &Path,
        graph_path: &Path,
        character_path: &Path,
    ) -> Self {
        let mut engine = Self::load_or_init(model_path, graph_path);
        if character_path.exists() {
            if let Ok(sheet) = CharacterSheet::load_from_file(character_path) {
                engine.character = sheet;
                return engine;
            }
        }
        engine.hydrate_character_from_graph();
        engine
    }

    fn hydrate_character_from_graph(&mut self) {
        if !self.character.is_empty() {
            return;
        }
        if let Some((name, _)) = self.find_user_name(u64::MAX) {
            self.character.set_name(&name);
        }
        if let Some((role, _)) = self.find_user_class(u64::MAX) {
            self.character.set_role(&role);
        }
        if let Some((loc, _)) = self.find_last_location(u64::MAX) {
            self.character.set_location(&loc);
        }
        for (item, _) in self.find_inventory_items(u64::MAX) {
            self.character.add_item(&item);
        }
    }

    fn handle_direct_intent(
        &mut self,
        raw: &str,
        cleaned: &str,
        is_emote: bool,
        user_turn_id: u64,
        derived_ids: &mut Vec<u64>,
    ) -> Option<ChatResponse> {
        let words: Vec<&str> = cleaned.split_whitespace().collect();

        // Greetings
        let is_greeting = !is_emote
            && !words.is_empty()
            && words.len() <= 4
            && matches!(
                cleaned,
                "hi" | "hello"
                    | "hey"
                    | "greetings"
                    | "hail"
                    | "good morning"
                    | "good afternoon"
                    | "good evening"
                    | "yo"
                    | "sup"
            );
        if is_greeting {
            let mut intro = if let Some((name, nid)) = self.find_user_name(user_turn_id) {
                derived_ids.push(nid);
                format!("Well met again, {}", name)
            } else {
                "Well met, traveler".to_string()
            };
            if let Some((class, cid)) = self.find_user_class(user_turn_id) {
                derived_ids.push(cid);
                intro.push_str(&format!(" ({})", class));
            }
            let location_note = if let Some((loc, lid)) = self.find_last_location(user_turn_id) {
                derived_ids.push(lid);
                format!(" You are still near {}.", loc)
            } else {
                " The hearth at the Lantern and Anchor Tavern burns warm tonight. Try \"look around\", introduce yourself, or ask about local rumors.".to_string()
            };
            return Some(ChatResponse {
                reply: format!("{}!{}", intro, location_note),
                sources: vec!["intent:greeting".to_string()],
                graph_hits: derived_ids.len(),
                confidence: 0.95,
                mode: "intent",
            });
        }

        // Farewell
        if matches!(
            cleaned,
            "bye" | "goodbye" | "farewell" | "see you" | "cya" | "good night"
        ) {
            return Some(ChatResponse {
                reply: "Safe travels. The chronicle rests until you return — use /quit to save and exit.".to_string(),
                sources: vec!["intent:farewell".to_string()],
                graph_hits: 0,
                confidence: 0.95,
                mode: "intent",
            });
        }

        // Thanks
        if matches!(
            cleaned,
            "thanks" | "thank you" | "thx" | "ty" | "appreciate it" | "thanks a lot"
        ) {
            return Some(ChatResponse {
                reply: "Anytime, adventurer. What do you do next?".to_string(),
                sources: vec!["intent:thanks".to_string()],
                graph_hits: 0,
                confidence: 0.95,
                mode: "intent",
            });
        }

        // Identity / engine self-description
        if cleaned.contains("who are you")
            || cleaned.contains("what are you")
            || cleaned.contains("what is your name")
            || cleaned.contains("whats your name")
            || cleaned.contains("about yourself")
            || cleaned.contains("how do you work")
        {
            return Some(ChatResponse {
                reply: "I am graph-chat-rs, a local offline text-based roleplay simulator and narrator written in pure Rust with zero external APIs. I combine a pretrained BM25/TF-IDF lore model and n-gram flavor generator with a persistent KnowledgeGraph that tracks your character, items, locations, NPCs, and turns.".to_string(),
                sources: vec!["intent:identity".to_string()],
                graph_hits: 0,
                confidence: 0.96,
                mode: "intent",
            });
        }

        // Player name recall
        if cleaned.contains("what is my name")
            || cleaned.contains("whats my name")
            || cleaned.contains("what's my name")
            || cleaned.contains("do you know my name")
            || cleaned == "remember my name"
        {
            if let Some((name, nid)) = self.find_user_name(user_turn_id) {
                derived_ids.push(nid);
                return Some(ChatResponse {
                    reply: format!("Your name is {}.", name),
                    sources: vec![format!("graph:fact#{}", nid)],
                    graph_hits: 1,
                    confidence: 0.95,
                    mode: "memory-recall",
                });
            }
            return Some(ChatResponse {
                reply: "Your name has not been written into the chronicle yet. Introduce yourself by saying \"my name is <Name>\".".to_string(),
                sources: Vec::new(),
                graph_hits: 0,
                confidence: 0.35,
                mode: "memory-recall",
            });
        }

        // Character sheet / class / identity recall
        if matches!(
            cleaned,
            "who am i"
                | "what is my class"
                | "whats my class"
                | "what's my class"
                | "what is my role"
                | "my character"
                | "character sheet"
                | "who am i playing"
        ) {
            if cleaned == "character sheet" && !self.character.is_empty() {
                return Some(ChatResponse {
                    reply: self.character.format_sheet(),
                    sources: vec!["character:sheet".to_string()],
                    graph_hits: 0,
                    confidence: 0.96,
                    mode: "memory-recall",
                });
            }
            let name_opt = self
                .find_user_name(user_turn_id)
                .map(|(n, id)| (n, Some(id)))
                .or_else(|| self.character.name.clone().map(|n| (n, None)));
            let class_opt = self
                .find_user_class(user_turn_id)
                .map(|(c, id)| (c, Some(id)))
                .or_else(|| self.character.role.clone().map(|c| (c, None)));
            let loc_opt = self
                .find_last_location(user_turn_id)
                .map(|(l, id)| (l, Some(id)))
                .or_else(|| self.character.location.clone().map(|l| (l, None)));
            let mut bits = Vec::new();
            let mut sources = Vec::new();
            if let Some((n, id_opt)) = name_opt {
                bits.push(format!("Name: {}", n));
                if let Some(id) = id_opt {
                    sources.push(format!("graph:fact#{}", id));
                    derived_ids.push(id);
                } else {
                    sources.push("character:sheet".to_string());
                }
            }
            if let Some((c, id_opt)) = class_opt {
                bits.push(format!("Role/Class: {}", c));
                if let Some(id) = id_opt {
                    sources.push(format!("graph:fact#{}", id));
                    derived_ids.push(id);
                } else if !sources.iter().any(|s| s == "character:sheet") {
                    sources.push("character:sheet".to_string());
                }
            }
            if let Some((l, id_opt)) = loc_opt {
                bits.push(format!("Last location: {}", l));
                if let Some(id) = id_opt {
                    sources.push(format!("graph:fact#{}", id));
                    derived_ids.push(id);
                } else if !sources.iter().any(|s| s == "character:sheet") {
                    sources.push("character:sheet".to_string());
                }
            }
            if !bits.is_empty() {
                return Some(ChatResponse {
                    reply: format!("From the chronicle — {}.", bits.join(" | ")),
                    sources,
                    graph_hits: derived_ids.len(),
                    confidence: 0.93,
                    mode: "memory-recall",
                });
            }
            return Some(ChatResponse {
                reply: "No character sheet is recorded yet. Try \"my name is Aria\" and \"I am a ranger\".".to_string(),
                sources: Vec::new(),
                graph_hits: 0,
                confidence: 0.30,
                mode: "memory-recall",
            });
        }

        // Inventory recall
        let is_inventory_query = matches!(
            cleaned,
            "inventory"
                | "inv"
                | "check inventory"
                | "my inventory"
                | "show inventory"
                | "show my inventory"
                | "my items"
                | "my gear"
                | "list my items"
                | "what am i carrying"
                | "what do i carry"
                | "what do i have"
                | "what items do i have"
                | "what is in my inventory"
                | "what's in my inventory"
                | "whats in my inventory"
                | "what is in my pack"
                | "what's in my pack"
                | "whats in my pack"
                | "what is in my bag"
                | "what's in my bag"
                | "whats in my bag"
                | "in my pack"
                | "in my bag"
        ) || ((cleaned.contains("my inventory")
            || cleaned.contains("my pack")
            || cleaned.contains("my bag"))
            && (cleaned.starts_with("what")
                || cleaned.starts_with("show")
                || cleaned.starts_with("check")
                || cleaned.starts_with("list")));
        if is_inventory_query {
            if !self.character.inventory.is_empty() {
                let names: Vec<String> = self
                    .character
                    .inventory
                    .iter()
                    .map(|item| format!("- {}", item))
                    .collect();
                let mut sources = vec!["character:sheet".to_string()];
                for (_, id) in self.find_inventory_items(user_turn_id) {
                    sources.push(format!("graph:fact#{}", id));
                    derived_ids.push(id);
                }
                return Some(ChatResponse {
                    reply: format!("You check your pack and find:\n{}", names.join("\n")),
                    sources,
                    graph_hits: derived_ids.len(),
                    confidence: 0.94,
                    mode: "memory-recall",
                });
            }
            let items = self.find_inventory_items(user_turn_id);
            if !items.is_empty() {
                let mut names = Vec::new();
                let mut sources = Vec::new();
                for (item, id) in items {
                    names.push(format!("- {}", item));
                    sources.push(format!("graph:fact#{}", id));
                    derived_ids.push(id);
                }
                return Some(ChatResponse {
                    reply: format!("You check your pack and find:\n{}", names.join("\n")),
                    sources,
                    graph_hits: derived_ids.len(),
                    confidence: 0.92,
                    mode: "memory-recall",
                });
            }
            return Some(ChatResponse {
                reply: "Your pack is empty so far. Try \"I pick up the brass compass\" to record gear in graph memory.".to_string(),
                sources: Vec::new(),
                graph_hits: 0,
                confidence: 0.35,
                mode: "memory-recall",
            });
        }

        // Current location recall
        if matches!(
            cleaned,
            "where am i"
                | "current location"
                | "where did i go"
                | "my location"
                | "where are we"
        ) {
            if let Some((loc, lid)) = self.find_last_location(user_turn_id) {
                derived_ids.push(lid);
                let mut sources = vec![format!("graph:fact#{}", lid)];
                let scene = self.best_lore_snippet(&loc, user_turn_id);
                let reply = if let Some((snippet, src, sid)) = scene {
                    sources.push(src);
                    if let Some(id) = sid {
                        derived_ids.push(id);
                    }
                    format!("You are at {}. {}", loc, snippet)
                } else {
                    format!("You last arrived at {}.", loc)
                };
                return Some(ChatResponse {
                    reply,
                    sources,
                    graph_hits: derived_ids.len(),
                    confidence: 0.90,
                    mode: "memory-recall",
                });
            }
            return Some(ChatResponse {
                reply: "No travel has been logged yet. Say \"I enter the tavern\" or \"I go to the Briarwood Forest\" to begin.".to_string(),
                sources: Vec::new(),
                graph_hits: 0,
                confidence: 0.35,
                mode: "memory-recall",
            });
        }

        // Active quests recall
        if matches!(
            cleaned,
            "quests" | "my quests" | "active quests" | "quest log" | "show quests"
        ) {
            let count = self.graph.active_quests().len();
            return Some(ChatResponse {
                reply: self.graph.format_quests(),
                sources: vec!["graph:quests".to_string()],
                graph_hits: count,
                confidence: if count > 0 { 0.92 } else { 0.45 },
                mode: "memory-recall",
            });
        }

        // NPC dispositions recall
        if matches!(
            cleaned,
            "npcs" | "who do i know" | "npc list" | "my allies" | "dispositions" | "show npcs"
        ) {
            let count = self.graph.active_npc_dispositions().len();
            return Some(ChatResponse {
                reply: self.graph.format_npcs(),
                sources: vec!["graph:npcs".to_string()],
                graph_hits: count,
                confidence: if count > 0 { 0.92 } else { 0.45 },
                mode: "memory-recall",
            });
        }

        // Canon contradictions recall
        if matches!(
            cleaned,
            "contradictions" | "conflicts" | "canon conflicts" | "show contradictions"
        ) {
            let count = self.graph.contradictions().len();
            return Some(ChatResponse {
                reply: self.graph.format_contradictions(),
                sources: vec!["graph:contradictions".to_string()],
                graph_hits: count,
                confidence: 0.90,
                mode: "memory-recall",
            });
        }

        // Declarative character, memory, inventory, movement, and NPC actions
        if !raw.ends_with('?') {
            let lower = raw.to_lowercase();

            // Compound player name + role/class capture (e.g. "My name is Lira and I am a ranger")
            if let Some(rest) =
                extract_after_prefix(raw, &lower, &["my name is ", "call me ", "i am called "])
            {
                let rest_lower = rest.to_lowercase();
                if let Some((raw_name, raw_role)) = split_compound_name_role(rest, &rest_lower) {
                    let clean_name = trim_rp_value(raw_name);
                    let clean_role = trim_rp_value(raw_role);
                    if !clean_name.is_empty()
                        && clean_name.split_whitespace().count() <= 4
                        && !clean_role.is_empty()
                        && clean_role.split_whitespace().count() <= 5
                    {
                        let name_fact = format!("The player's name is {}.", clean_name);
                        let name_id = self.record_memory_fact(
                            &name_fact,
                            vec![
                                "user-memory".to_string(),
                                "name".to_string(),
                                "character".to_string(),
                            ],
                            user_turn_id,
                        );
                        let role_fact = format!("The player is a {}.", clean_role);
                        let role_id = self.record_memory_fact(
                            &role_fact,
                            vec![
                                "user-memory".to_string(),
                                "character".to_string(),
                                "class".to_string(),
                            ],
                            user_turn_id,
                        );
                        self.character.set_name(&clean_name);
                        self.character.set_role(&clean_role);
                        derived_ids.push(name_id);
                        derived_ids.push(role_id);
                        return Some(ChatResponse {
                            reply: format!(
                                "Noted in the chronicle — {}, a {}. May fortune favor your step.",
                                clean_name, clean_role
                            ),
                            sources: vec![
                                format!("graph:fact#{}", name_id),
                                format!("graph:fact#{}", role_id),
                            ],
                            graph_hits: 2,
                            confidence: 0.96,
                            mode: "intent",
                        });
                    }
                }

                // Single-clause player name capture
                let clean_name = trim_rp_value(rest);
                if !clean_name.is_empty() && clean_name.split_whitespace().count() <= 4 {
                    let fact_text = format!("The player's name is {}.", clean_name);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string(), "name".to_string(), "character".to_string()],
                        user_turn_id,
                    );
                    self.character.set_name(&clean_name);
                    derived_ids.push(fid);
                    return Some(ChatResponse {
                        reply: format!(
                            "Your name, {}, is etched into the chronicle. Tell me your role or declare your first move.",
                            clean_name
                        ),
                        sources: vec![format!("graph:fact#{}", fid)],
                        graph_hits: 1,
                        confidence: 0.95,
                        mode: "intent",
                    });
                }
            }

            // Player role / class capture
            if let Some(role) = extract_after_prefix(
                raw,
                &lower,
                &[
                    "my class is ",
                    "my role is ",
                    "i am a ",
                    "i am an ",
                    "i'm a ",
                    "i'm an ",
                ],
            ) {
                let clean_role = trim_rp_value(role);
                if !clean_role.is_empty()
                    && clean_role.split_whitespace().count() <= 5
                    && !lower.contains(" bit ")
                {
                    let fact_text = format!("The player is a {}.", clean_role);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string(), "character".to_string(), "class".to_string()],
                        user_turn_id,
                    );
                    self.character.set_role(&clean_role);
                    derived_ids.push(fid);
                    return Some(ChatResponse {
                        reply: format!(
                            "Noted — the tale records you as a {}. May fortune favor your step.",
                            clean_role
                        ),
                        sources: vec![format!("graph:fact#{}", fid)],
                        graph_hits: 1,
                        confidence: 0.92,
                        mode: "intent",
                    });
                }
            }

            // Explicit lore/memory note
            if let Some(rem) = extract_after_prefix(raw, &lower, &["remember that ", "remember: "]) {
                let clean_rem = rem.trim().trim_end_matches('.').trim();
                if !clean_rem.is_empty() {
                    let fact_text = format!("{}.", clean_rem);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string(), "user-taught".to_string()],
                        user_turn_id,
                    );
                    self.model.train_from_text("user-taught", &fact_text);
                    derived_ids.push(fid);
                    return Some(ChatResponse {
                        reply: format!(
                            "The chronicler records this lore in graph memory: {}",
                            fact_text
                        ),
                        sources: vec![format!("graph:fact#{}", fid)],
                        graph_hits: 1,
                        confidence: 0.92,
                        mode: "intent",
                    });
                }
            }

            // Inventory pickup
            if let Some(item) = extract_after_prefix(
                raw,
                &lower,
                &[
                    "i pick up ",
                    "pick up ",
                    "i take ",
                    "take ",
                    "i grab ",
                    "grab ",
                    "i loot ",
                    "i carry ",
                    "i equip ",
                ],
            ) {
                let clean_item = trim_rp_value(item);
                if !clean_item.is_empty() && clean_item.split_whitespace().count() <= 8 {
                    let fact_text = format!("The player carries {}.", clean_item);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec![
                            "user-memory".to_string(),
                            "inventory".to_string(),
                            "item".to_string(),
                        ],
                        user_turn_id,
                    );
                    let entity_label = strip_leading_article(&clean_item);
                    let eid = self.graph.add_node(
                        NodeKind::Entity,
                        entity_label,
                        &format!("Item carried by player: {}", entity_label),
                        1.3,
                        vec!["item".to_string(), "inventory".to_string()],
                    );
                    self.graph.add_edge(fid, eid, EdgeKind::Mentions, 1.3);
                    self.character.add_item(&clean_item);
                    derived_ids.push(fid);
                    derived_ids.push(eid);

                    let mut sources = vec![format!("graph:fact#{}", fid)];
                    let lore = self.best_lore_snippet(&clean_item, user_turn_id);
                    let reply = if let Some((snippet, src, sid)) = lore {
                        sources.push(src);
                        if let Some(id) = sid {
                            derived_ids.push(id);
                        }
                        format!("You stow {} in your pack. {}", clean_item, snippet)
                    } else {
                        format!("You stow {} in your pack and keep moving.", clean_item)
                    };
                    return Some(ChatResponse {
                        reply,
                        sources,
                        graph_hits: derived_ids.len(),
                        confidence: 0.90,
                        mode: "intent",
                    });
                }
            }

            // Inventory drop
            if let Some(item) = extract_after_prefix(raw, &lower, &["i drop ", "drop ", "i leave "]) {
                let clean_item = trim_rp_value(item);
                if !clean_item.is_empty() && clean_item.split_whitespace().count() <= 8 {
                    let fact_text = format!("The player dropped {}.", clean_item);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string(), "inventory".to_string()],
                        user_turn_id,
                    );
                    self.character.remove_item(&clean_item);
                    derived_ids.push(fid);
                    return Some(ChatResponse {
                        reply: format!(
                            "You set down {}. The chronicle notes it is no longer in your pack.",
                            clean_item
                        ),
                        sources: vec![format!("graph:fact#{}", fid)],
                        graph_hits: 1,
                        confidence: 0.88,
                        mode: "intent",
                    });
                }
            }

            // Movement / entering a location
            if let Some(place) = extract_after_prefix(
                raw,
                &lower,
                &[
                    "i go to ",
                    "go to ",
                    "i enter ",
                    "enter ",
                    "i walk to ",
                    "i travel to ",
                    "i head to ",
                    "i visit ",
                    "i step into ",
                ],
            ) {
                let clean_place = trim_rp_value(place);
                if !clean_place.is_empty() && clean_place.split_whitespace().count() <= 8 {
                    let fact_text = format!("The player visited {}.", clean_place);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string(), "location".to_string()],
                        user_turn_id,
                    );
                    let entity_label = strip_leading_article(&clean_place);
                    let eid = self.graph.add_node(
                        NodeKind::Entity,
                        entity_label,
                        &format!("Location visited: {}", entity_label),
                        1.4,
                        vec!["location".to_string()],
                    );
                    self.graph.add_edge(fid, eid, EdgeKind::Mentions, 1.3);
                    self.character.set_location(&clean_place);
                    derived_ids.push(fid);
                    derived_ids.push(eid);

                    let mut sources = vec![format!("graph:fact#{}", fid)];
                    let lore = self.best_lore_snippet(&clean_place, user_turn_id);
                    let reply = if let Some((snippet, src, sid)) = lore {
                        sources.push(src);
                        if let Some(id) = sid {
                            derived_ids.push(id);
                        }
                        format!("You arrive at {}. {}", clean_place, snippet)
                    } else {
                        format!(
                            "You step into {}. The surroundings wait for you to explore or speak.",
                            clean_place
                        )
                    };
                    return Some(ChatResponse {
                        reply,
                        sources,
                        graph_hits: derived_ids.len(),
                        confidence: 0.88,
                        mode: "graph-rag",
                    });
                }
            }

            // NPC meeting / speaking
            if let Some(npc) = extract_after_prefix(
                raw,
                &lower,
                &[
                    "i talk to ",
                    "talk to ",
                    "i speak to ",
                    "speak to ",
                    "i speak with ",
                    "i meet ",
                    "i greet ",
                    "i approach ",
                ],
            ) {
                let clean_npc = trim_rp_value(npc);
                if !clean_npc.is_empty() && clean_npc.split_whitespace().count() <= 6 {
                    let fact_text = format!("The player met {}.", clean_npc);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string(), "npc".to_string()],
                        user_turn_id,
                    );
                    let entity_label = strip_leading_article(&clean_npc);
                    let eid = self.graph.add_node(
                        NodeKind::Entity,
                        entity_label,
                        &format!("NPC encountered: {}", entity_label),
                        1.4,
                        vec!["npc".to_string()],
                    );
                    self.graph.add_edge(fid, eid, EdgeKind::Mentions, 1.3);
                    derived_ids.push(fid);
                    derived_ids.push(eid);

                    let mut sources = vec![format!("graph:fact#{}", fid)];
                    let disp_tag = match self.graph.npc_disposition(entity_label) {
                        Some(("allied", _)) => " (allied)",
                        Some(("hostile", _)) => " (hostile)",
                        Some(("known", _)) => " (familiar)",
                        _ => "",
                    };
                    let lore = self.best_lore_snippet(&clean_npc, user_turn_id);
                    let reply = if let Some((snippet, src, sid)) = lore {
                        sources.push(src);
                        if let Some(id) = sid {
                            derived_ids.push(id);
                        }
                        format!(
                            "You turn to {}{}. {} They watch quietly, waiting to hear what you ask.",
                            clean_npc, disp_tag, snippet
                        )
                    } else {
                        let attitude = match self.graph.npc_disposition(entity_label) {
                            Some(("allied", _)) => "They greet you warmly as an ally and listen closely.",
                            Some(("hostile", _)) => "They narrow their eyes warily, hand drifting near their weapon.",
                            _ => "They incline their head and listen.",
                        };
                        format!(
                            "You approach {}{}. {} What do you say?",
                            clean_npc, disp_tag, attitude
                        )
                    };
                    return Some(ChatResponse {
                        reply,
                        sources,
                        graph_hits: derived_ids.len(),
                        confidence: 0.86,
                        mode: "graph-rag",
                    });
                }
            }

            // Explicit quest tracking intents
            if let Some(quest_text) = extract_after_prefix(
                raw,
                &lower,
                &["i accept the quest to ", "i accept quest ", "quest: "],
            ) {
                let clean_q = quest_text.trim().trim_end_matches('.').trim();
                if !clean_q.is_empty() {
                    return Some(ChatResponse {
                        reply: format!(
                            "Quest logged in the world graph: \"{}\". Use /quests anytime to review active threads.",
                            clean_q
                        ),
                        sources: vec!["graph:quest".to_string()],
                        graph_hits: 1,
                        confidence: 0.90,
                        mode: "intent",
                    });
                }
            }

            // Explicit NPC disposition / trust / hostility intents
            if let Some(target) =
                extract_after_prefix(raw, &lower, &["i trust ", "i ally with ", "i befriend "])
            {
                let trimmed_target = trim_rp_value(target);
                let clean_target = strip_leading_article(&trimmed_target);
                if !clean_target.is_empty() {
                    return Some(ChatResponse {
                        reply: format!(
                            "The chronicle notes your growing trust — {} is now marked allied in the world graph.",
                            clean_target
                        ),
                        sources: vec!["graph:allied_with".to_string()],
                        graph_hits: 1,
                        confidence: 0.89,
                        mode: "intent",
                    });
                }
            }
            if let Some(target) =
                extract_after_prefix(raw, &lower, &["i attack ", "i fight ", "i distrust ", "i betray "])
            {
                let trimmed_target = trim_rp_value(target);
                let clean_target = strip_leading_article(&trimmed_target);
                if !clean_target.is_empty() {
                    return Some(ChatResponse {
                        reply: format!(
                            "Tension flares — {} is now marked hostile in the world graph.",
                            clean_target
                        ),
                        sources: vec!["graph:hostile_to".to_string()],
                        graph_hits: 1,
                        confidence: 0.89,
                        mode: "intent",
                    });
                }
            }
            for (suffix, status_word) in [
                (" trusts me", "allied"),
                (" is loyal to me", "allied"),
                (" is my ally", "allied"),
                (" hates me", "hostile"),
                (" distrusts me", "hostile"),
                (" attacks me", "hostile"),
                (" is hostile to me", "hostile"),
            ] {
                if let Some(pos) = lower.find(suffix) {
                    let npc = raw[..pos].trim();
                    if !npc.is_empty() && npc.split_whitespace().count() <= 4 {
                        return Some(ChatResponse {
                            reply: format!(
                                "Noted in the chronicle — {}'s disposition toward you is now {}.",
                                npc, status_word
                            ),
                            sources: vec![format!("graph:disposition:{status_word}")],
                            graph_hits: 1,
                            confidence: 0.89,
                            mode: "intent",
                        });
                    }
                }
            }

            // Preferences capture
            if let Some(pref) = extract_after_prefix(raw, &lower, &["i prefer ", "i like ", "i love "]) {
                let clean_pref = trim_rp_value(pref);
                if !clean_pref.is_empty() && clean_pref.split_whitespace().count() <= 10 {
                    let verb = if lower.starts_with("i prefer ") {
                        "prefers"
                    } else if lower.starts_with("i love ") {
                        "loves"
                    } else {
                        "likes"
                    };
                    let fact_text = format!("The player {} {}.", verb, clean_pref);
                    let fid = self.record_memory_fact(
                        &fact_text,
                        vec!["user-memory".to_string()],
                        user_turn_id,
                    );
                    derived_ids.push(fid);
                    return Some(ChatResponse {
                        reply: format!(
                            "Noted in the chronicle — you {} {}.",
                            verb.trim_end_matches('s'),
                            clean_pref
                        ),
                        sources: vec![format!("graph:fact#{}", fid)],
                        graph_hits: 1,
                        confidence: 0.90,
                        mode: "intent",
                    });
                }
            }
        }

        None
    }

    fn handle_look_action(
        &mut self,
        target: &str,
        current_turn_id: u64,
        is_emote: bool,
        derived_ids: &mut Vec<u64>,
    ) -> ChatResponse {
        let query = if target.is_empty() || target == "around" {
            self.find_last_location(current_turn_id)
                .map(|(loc, _)| loc)
                .unwrap_or_else(|| "lantern and anchor tavern".to_string())
        } else {
            target.to_string()
        };
        let mut resp = self.handle_graph_rag(&query, current_turn_id, true, derived_ids);
        if is_emote && resp.mode == "fallback" {
            resp.reply = format!(
                "You pause to take in {}. No specific lore is recorded yet — add details with /teach <fact> or /train <lore-file>.",
                query
            );
        }
        resp
    }

    fn handle_memory_recall(
        &self,
        topic: &str,
        current_turn_id: u64,
        derived_ids: &mut Vec<u64>,
    ) -> ChatResponse {
        let query = topic.trim();
        let hits = self.graph.retrieve_relevant(query, 2, 14);

        let mut facts: Vec<(f64, u64, String)> = Vec::new();
        let mut seen_texts: Vec<Vec<String>> = Vec::new();
        let mut graph_hits = 0usize;

        let q_tokens = content_tokens(query);

        for (score, node, _hops) in hits {
            if node.id == current_turn_id {
                continue;
            }
            if node.kind == NodeKind::Turn && is_question_or_fallback(&node.content) {
                continue;
            }
            if score >= 0.08 {
                graph_hits += 1;
            }
            if node.kind == NodeKind::Fact {
                let n_toks = content_tokens(&node.content);
                if seen_texts
                    .iter()
                    .any(|prev| jaccard_similarity(prev, &n_toks) >= 0.8)
                {
                    continue;
                }
                let is_user_mem = node
                    .tags
                    .iter()
                    .any(|t| t == "user-memory" || t == "user-taught");
                let cov = token_coverage(&q_tokens, &n_toks);
                if cov > 0.0 || (is_user_mem && score >= 0.12) {
                    let boost = if is_user_mem { 0.45 } else { 0.0 };
                    facts.push((score + boost, node.id, node.content.clone()));
                    seen_texts.push(n_toks);
                }
            }
        }

        facts.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

        if !facts.is_empty() {
            let mut lines = Vec::new();
            let mut sources = Vec::new();
            for (_, id, content) in facts.iter().take(4) {
                lines.push(format!("- {}", content));
                sources.push(format!("graph:fact#{}", id));
                derived_ids.push(*id);
            }
            let conf = (0.55 + (facts[0].0 / 3.0).min(0.4)).clamp(0.55, 0.95);
            return ChatResponse {
                reply: format!(
                    "From the story chronicle regarding \"{}\":\n{}",
                    query,
                    lines.join("\n")
                ),
                sources,
                graph_hits: graph_hits.max(facts.len()),
                confidence: conf,
                mode: "memory-recall",
            };
        }

        ChatResponse {
            reply: format!(
                "The chronicle holds nothing about \"{}\" yet. Record it with /teach <fact> or import a lore pack with /train <file>.",
                query
            ),
            sources: Vec::new(),
            graph_hits,
            confidence: 0.12,
            mode: "memory-recall",
        }
    }

    fn handle_graph_rag(
        &mut self,
        query: &str,
        current_turn_id: u64,
        allow_flavor: bool,
        derived_ids: &mut Vec<u64>,
    ) -> ChatResponse {
        let mut q_tokens = content_tokens(query);
        if q_tokens.is_empty() {
            q_tokens = tokenize(query);
        }

        // Rolling context fusion for short follow-up queries.
        let fused_query = if q_tokens.len() <= 3 && !self.recent_context_tokens.is_empty() {
            let tail: Vec<&str> = self
                .recent_context_tokens
                .iter()
                .rev()
                .filter(|t| !q_tokens.contains(*t))
                .take(3)
                .map(String::as_str)
                .collect();
            if tail.is_empty() {
                query.to_string()
            } else {
                format!("{query} {}", tail.join(" "))
            }
        } else {
            query.to_string()
        };

        // 1. Graph memory retrieval via spreading activation WITH multi-hop path tracking.
        let raw_graph_hits = self.graph.retrieve_relevant_with_paths(&fused_query, 2, 12);
        let mut graph_hits = 0usize;
        let mut candidates: Vec<RankedCandidate> = Vec::new();
        let mut related_concepts: Vec<String> = Vec::new();
        let mut best_graph_score = 0.0_f64;

        for (score, node, hops, path) in raw_graph_hits {
            if node.id == current_turn_id {
                continue;
            }
            if node.kind == NodeKind::Turn && is_question_or_fallback(&node.content) {
                continue;
            }
            if score >= 0.08 {
                graph_hits += 1;
            }
            match node.kind {
                NodeKind::Fact => {
                    let n_tokens = content_tokens(&node.content);
                    let cov = token_coverage(&q_tokens, &n_tokens);
                    let cos = cosine_tf_similarity(&q_tokens, &n_tokens);
                    let emb_cos = self
                        .model
                        .embeddings()
                        .cosine_text(query, &node.content)
                        .max(0.0);
                    let user_mem = node
                        .tags
                        .iter()
                        .any(|t| t == "user-memory" || t == "user-taught");
                    let user_boost = if user_mem { 0.45 } else { 0.0 };
                    let unified = score * 0.8 + cov * 1.4 + cos * 0.9 + user_boost;
                    best_graph_score = best_graph_score.max(score);
                    let hop_close = 1.0 / (1.0 + hops as f64);
                    let reinf_norm = (node.access_count as f64 / 5.0).clamp(0.0, 1.0);
                    let features = [
                        0.0,
                        emb_cos.clamp(0.0, 1.0),
                        (score / 2.5).clamp(0.0, 1.0),
                        hop_close,
                        if user_mem { 1.0 } else { 0.2 },
                        reinf_norm,
                    ];
                    candidates.push(RankedCandidate {
                        score: unified,
                        coverage: cov,
                        text: node.content.clone(),
                        tokens: n_tokens,
                        source: if user_mem {
                            format!("graph:user-fact#{}", node.id)
                        } else {
                            format!("graph:fact#{}", node.id)
                        },
                        from_graph: true,
                        from_model: false,
                        user_memory: user_mem,
                        node_id: Some(node.id),
                        features,
                        path,
                    });
                }
                NodeKind::Concept | NodeKind::Topic | NodeKind::Entity => {
                    if hops >= 1
                        && score >= 0.1
                        && related_concepts.len() < 3
                        && !is_noisy_thread_label(&node.label)
                        && !related_concepts
                            .iter()
                            .any(|c| c.eq_ignore_ascii_case(&node.label))
                    {
                        related_concepts.push(node.label.clone());
                    }
                }
                NodeKind::Turn => {}
            }
        }

        // 2. Local pretrained lore model retrieval (BM25 + embeddings + BPE).
        let model_hits = self.model.score_query(&fused_query, 4);
        let mut best_model_score = 0.0_f64;

        for (m_score, doc) in model_hits {
            best_model_score = best_model_score.max(m_score);
            let cov = token_coverage(&q_tokens, &doc.tokens);
            let cos = cosine_tf_similarity(&q_tokens, &doc.tokens);
            let emb_cos = self
                .model
                .embeddings()
                .cosine_text(query, &doc.text)
                .max(0.0);
            let bm25_norm = (m_score / 8.0).clamp(0.0, 1.0);
            let user_mem = doc.topic == "user-taught";
            let unified =
                (m_score / 4.0) + cov * 1.3 + cos * 0.8 + if user_mem { 0.4 } else { 0.0 };

            let lower_text = doc.text.to_lowercase();
            if let Some(existing) = candidates.iter_mut().find(|c| {
                c.text.to_lowercase() == lower_text
                    || jaccard_similarity(&c.tokens, &doc.tokens) >= 0.85
            }) {
                existing.from_model = true;
                existing.score = existing.score.max(unified) + 0.35;
                existing.coverage = existing.coverage.max(cov);
                existing.features[0] = existing.features[0].max(bm25_norm);
                existing.features[1] = existing.features[1].max(emb_cos);
                existing.features[5] = 1.0; // dual-source graph+model agreement
                let model_src = format!("model:{}", doc.topic);
                if !existing.source.contains(&model_src) {
                    existing.source = format!("{}+{}", existing.source, model_src);
                }
            } else {
                candidates.push(RankedCandidate {
                    score: unified,
                    coverage: cov,
                    text: doc.text.clone(),
                    tokens: doc.tokens.clone(),
                    source: format!("model:{}", doc.topic),
                    from_graph: false,
                    from_model: true,
                    user_memory: user_mem,
                    node_id: None,
                    features: [
                        bm25_norm,
                        emb_cos.clamp(0.0, 1.0),
                        0.0,
                        0.0,
                        if user_mem { 1.0 } else { 0.2 },
                        0.2,
                    ],
                    path: Vec::new(),
                });
            }
        }

        // Apply tiny local MLP reranker adjustment (blends gently, growing with feedback samples).
        let ranker_weight = if self.ranker.examples_seen == 0 {
            0.15
        } else {
            (0.20 + (self.ranker.examples_seen as f64 * 0.02)).min(0.65)
        };
        for cand in &mut candidates {
            let mlp_score = self.ranker.predict(&cand.features);
            cand.score += (mlp_score - 0.5) * ranker_weight;
        }

        candidates.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.user_memory.cmp(&a.user_memory))
        });

        let mut selected: Vec<RankedCandidate> = Vec::new();
        for cand in candidates {
            let duplicate = selected.iter().any(|s| {
                s.text.eq_ignore_ascii_case(&cand.text)
                    || jaccard_similarity(&s.tokens, &cand.tokens) >= 0.72
                    || cosine_tf_similarity(&s.tokens, &cand.tokens) >= 0.85
            });
            if !duplicate {
                selected.push(cand);
            }
            if selected.len() >= 3 {
                break;
            }
        }

        let best_cov = selected.first().map(|c| c.coverage).unwrap_or(0.0);
        let has_strong_evidence = !selected.is_empty()
            && (best_cov >= 0.25 || best_model_score >= 2.2 || best_graph_score >= 0.35);

        if !has_strong_evidence {
            // Optional automatic web grounding when explicitly enabled (WebMode::Auto).
            if self.web_mode == WebMode::Auto && !q_tokens.is_empty() {
                if let Ok(snip) = self.web_lookup_and_cache(query) {
                    let reply = if let Some(ref novel) = self.novel {
                        novel.compose_reply(
                            query,
                            Some(&snip.text),
                            self.rules.scene,
                            &self.model,
                            self.turn_counter.wrapping_mul(0x9e37).wrapping_add(7),
                        )
                    } else {
                        format!("[Web: {}] {}\nSource: {}", snip.title, snip.text, snip.url)
                    };
                    self.last_explanation
                        .push(format!("web-lookup -> cached \"{}\" ({})", snip.title, snip.source_kind));
                    return ChatResponse {
                        reply,
                        sources: vec![format!("web:{}", snip.source_kind)],
                        graph_hits: graph_hits + 1,
                        confidence: 0.72,
                        mode: "web-rag",
                    };
                }
            }

            // When a novel is loaded, creatively roleplay any situation locally without stalling.
            if let Some(ref novel) = self.novel {
                let reply = novel.compose_reply(
                    query,
                    None,
                    self.rules.scene,
                    &self.model,
                    self.turn_counter.wrapping_mul(0xbf58_476d).wrapping_add(13),
                );
                self.last_explanation.push(format!(
                    "novel-gen: \"{}\" ch.{} (mood: {}) + local n-gram continuation",
                    novel.title,
                    novel.starting_chapter,
                    novel.current_chapter().map(|c| c.mood.as_str()).unwrap_or("atmospheric")
                ));
                return ChatResponse {
                    reply,
                    sources: vec![format!("novel:ch{}", novel.starting_chapter)],
                    graph_hits,
                    confidence: 0.62,
                    mode: "novel-gen",
                };
            }

            let conf = if selected.is_empty() {
                0.05
            } else {
                (best_cov * 0.3 + (best_model_score / 15.0)).clamp(0.05, 0.19)
            };
            return ChatResponse {
                reply: "I don't have a strong match in my offline world lore or graph memory for that. Expand this world with /teach <fact>, share a novel with /novel <file>, or look up canon info with /web <query>.".to_string(),
                sources: Vec::new(),
                graph_hits,
                confidence: conf,
                mode: "fallback",
            };
        }

        let top = &selected[0];
        self.last_candidate_features = Some(top.features);
        for cand in selected.iter().take(3) {
            if !cand.path.is_empty() {
                let explained = self.graph.explain_path(&cand.path);
                if !explained.is_empty() {
                    self.last_explanation.push(format!(
                        "{explained} [{}]",
                        cand.source
                    ));
                }
            } else {
                self.last_explanation
                    .push(format!("local-model [{}]: {}", cand.source, truncate_snippet(&cand.text, 56)));
            }
        }

        let mut sources = vec![top.source.clone()];
        if let Some(nid) = top.node_id {
            derived_ids.push(nid);
        }

        let mut reply = if let Some(ref novel) = self.novel {
            novel.compose_reply(
                query,
                Some(&top.text),
                self.rules.scene,
                &self.model,
                self.turn_counter.wrapping_mul(0x94d0_49bb).wrapping_add(3),
            )
        } else {
            top.text.clone()
        };

        if let Some(second) = selected.get(1) {
            let relevant_enough = if second.user_memory {
                second.coverage >= 0.45
            } else {
                second.coverage >= 0.25
            };
            if self.novel.is_none() && second.score >= top.score * 0.55 && relevant_enough {
                reply.push_str(&format!(" Nearby detail: {}", second.text));
                sources.push(second.source.clone());
                if let Some(nid) = second.node_id {
                    derived_ids.push(nid);
                }
            }

            // Calibrated ambiguity prompt when two distinct top candidates tie closely on a short query.
            if self.novel.is_none()
                && q_tokens.len() <= 3
                && top.coverage < 0.6
                && second.score >= top.score * 0.90
            {
                let a_snip = truncate_snippet(&top.text, 44);
                let b_snip = truncate_snippet(&second.text, 44);
                reply.push_str(&format!(
                    "\nClarify? Both threads match closely: (1) \"{a_snip}\" or (2) \"{b_snip}\"."
                ));
            }
        }

        // Optional local n-gram flavor echo on open RP emotes/scenes.
        if self.novel.is_none() && allow_flavor {
            if let Some(seed_word) = q_tokens.first() {
                let raw_echo = self
                    .model
                    .generate_continuation(seed_word, 6, self.turn_counter.wrapping_add(17));
                let echo = trim_echo_dangling_words(&raw_echo);
                if echo.split_whitespace().count() >= 4 {
                    reply.push_str(&format!("\nEchoes: \"{}...\"", echo));
                }
            }
        }

        if !related_concepts.is_empty() {
            reply.push_str(&format!(
                "\nConnected threads: {}",
                related_concepts.join(", ")
            ));
        }

        let used_graph = selected.iter().take(2).any(|c| c.from_graph);
        let used_model = selected.iter().take(2).any(|c| c.from_model);

        let mode = if self.novel.is_some() {
            "novel-rp"
        } else if used_graph && used_model {
            "graph-rag"
        } else if used_graph {
            if top.user_memory {
                "memory-recall"
            } else {
                "graph-rag"
            }
        } else {
            "model-retrieval"
        };

        let model_norm = (best_model_score / 6.0).min(1.0);
        let graph_norm = (best_graph_score / 2.0).min(1.0);
        let agreement_bonus = if used_graph && used_model { 0.08 } else { 0.0 };
        let confidence =
            (0.20 + 0.35 * best_cov + 0.25 * model_norm + 0.20 * graph_norm + agreement_bonus)
                .clamp(0.20, 0.98);

        ChatResponse {
            reply,
            sources,
            graph_hits,
            confidence,
            mode,
        }
    }

    fn record_memory_fact(&mut self, text: &str, tags: Vec<String>, turn_id: u64) -> u64 {
        let fid = self.graph.record_fact(text, tags);
        self.graph.add_edge(turn_id, fid, EdgeKind::Supports, 1.4);
        fid
    }

    fn best_lore_snippet(
        &self,
        subject: &str,
        current_turn_id: u64,
    ) -> Option<(String, String, Option<u64>)> {
        let q_toks = content_tokens(subject);
        if q_toks.is_empty() {
            return None;
        }
        let min_cov = if q_toks.len() >= 2 { 0.75 } else { 1.0 };
        for (score, node, _hops) in self.graph.retrieve_relevant(subject, 1, 8) {
            if node.id == current_turn_id || node.kind != NodeKind::Fact {
                continue;
            }
            if node
                .tags
                .iter()
                .any(|t| t == "user-memory" || t == "mechanics")
            {
                continue;
            }
            let n_toks = content_tokens(&node.content);
            if score >= 0.25 && token_coverage(&q_toks, &n_toks) >= min_cov {
                return Some((
                    node.content.clone(),
                    format!("graph:fact#{}", node.id),
                    Some(node.id),
                ));
            }
        }
        let hits = self.model.score_query(subject, 1);
        if let Some((m_score, doc)) = hits.first() {
            if doc.topic != "mechanics"
                && *m_score >= 2.2
                && token_coverage(&q_toks, &doc.tokens) >= min_cov
            {
                return Some((doc.text.clone(), format!("model:{}", doc.topic), None));
            }
        }
        None
    }

    fn find_user_name(&self, current_turn_id: u64) -> Option<(String, u64)> {
        let mut matches: Vec<(u64, String, u64)> = Vec::new();
        for query in ["the player's name is", "the user's name is", "my name is"] {
            for (_score, node, _hops) in self.graph.retrieve_relevant(query, 2, 20) {
                if node.id == current_turn_id {
                    continue;
                }
                if node.kind == NodeKind::Turn && node.content.contains('?') {
                    continue;
                }
                if let Some(name) = extract_name_from_text(&node.content) {
                    let priority_ts = if node.kind == NodeKind::Fact {
                        node.timestamp.saturating_add(1_000_000)
                    } else {
                        node.timestamp
                    };
                    matches.push((priority_ts, name, node.id));
                }
            }
        }
        matches.sort_by(|a, b| b.0.cmp(&a.0));
        matches.into_iter().next().map(|(_, name, id)| (name, id))
    }

    fn find_user_class(&self, current_turn_id: u64) -> Option<(String, u64)> {
        let mut matches: Vec<(u64, String, u64)> = Vec::new();
        for query in ["the player is a", "player class role"] {
            for (_score, node, _hops) in self.graph.retrieve_relevant(query, 2, 16) {
                if node.id == current_turn_id || node.kind != NodeKind::Fact {
                    continue;
                }
                if let Some(role) = extract_after_marker(&node.content, &["the player is a "]) {
                    matches.push((node.timestamp, role, node.id));
                }
            }
        }
        matches.sort_by(|a, b| b.0.cmp(&a.0));
        matches.into_iter().next().map(|(_, role, id)| (role, id))
    }

    fn find_last_location(&self, current_turn_id: u64) -> Option<(String, u64)> {
        let mut matches: Vec<(u64, String, u64)> = Vec::new();
        for (_score, node, _hops) in self
            .graph
            .retrieve_relevant("the player visited location", 2, 16)
        {
            if node.id == current_turn_id || node.kind != NodeKind::Fact {
                continue;
            }
            if let Some(loc) = extract_after_marker(&node.content, &["the player visited "]) {
                matches.push((node.timestamp, loc, node.id));
            }
        }
        matches.sort_by(|a, b| b.0.cmp(&a.0));
        matches.into_iter().next().map(|(_, loc, id)| (loc, id))
    }

    fn find_inventory_items(&self, current_turn_id: u64) -> Vec<(String, u64)> {
        let mut carried: Vec<(u64, String, u64)> = Vec::new();
        let mut dropped: HashSet<String> = HashSet::new();

        for query in ["the player carries item inventory", "the player dropped"] {
            for (_score, node, _hops) in self.graph.retrieve_relevant(query, 2, 24) {
                if node.id == current_turn_id || node.kind != NodeKind::Fact {
                    continue;
                }
                if let Some(item) = extract_after_marker(&node.content, &["the player dropped "]) {
                    dropped.insert(item.to_lowercase());
                } else if let Some(item) =
                    extract_after_marker(&node.content, &["the player carries "])
                {
                    carried.push((node.timestamp, item, node.id));
                }
            }
        }

        carried.sort_by(|a, b| a.0.cmp(&b.0));
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for (_, item, id) in carried {
            let key = item.to_lowercase();
            if !dropped.contains(&key) && seen.insert(key) {
                out.push((item, id));
            }
        }
        out
    }
}

fn token_coverage(query_tokens: &[String], doc_tokens: &[String]) -> f64 {
    if query_tokens.is_empty() || doc_tokens.is_empty() {
        return 0.0;
    }
    let doc_set: HashSet<&str> = doc_tokens.iter().map(|s| s.as_str()).collect();
    let mut unique_q: HashSet<&str> = HashSet::new();
    let mut matched = 0usize;
    for q in query_tokens {
        if unique_q.insert(q.as_str()) && doc_set.contains(q.as_str()) {
            matched += 1;
        }
    }
    if unique_q.is_empty() {
        0.0
    } else {
        matched as f64 / unique_q.len() as f64
    }
}

fn extract_after_prefix<'a>(raw: &'a str, lower: &str, prefixes: &[&str]) -> Option<&'a str> {
    for p in prefixes {
        if lower.starts_with(p) {
            return raw.get(p.len()..);
        }
    }
    None
}

fn extract_after_marker(text: &str, markers: &[&str]) -> Option<String> {
    let lower = text.to_lowercase();
    for marker in markers {
        if let Some(idx) = lower.find(marker) {
            if let Some(rest) = text.get(idx + marker.len()..) {
                let cleaned = rest
                    .split(|c: char| matches!(c, '.' | '!' | '?' | ';' | '\n'))
                    .next()
                    .unwrap_or("")
                    .trim();
                if !cleaned.is_empty() {
                    return Some(cleaned.to_string());
                }
            }
        }
    }
    None
}

fn trim_rp_value(s: &str) -> String {
    s.trim()
        .trim_end_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';' | '*'))
        .trim()
        .to_string()
}

fn extract_look_target(lower: &str) -> Option<String> {
    let trimmed = lower.trim().trim_end_matches('?').trim();
    if matches!(
        trimmed,
        "look" | "look around" | "looks around" | "survey area" | "survey the room" | "observe"
    ) {
        return Some("around".to_string());
    }
    for prefix in [
        "look at ",
        "looks at ",
        "examine ",
        "examines ",
        "inspect ",
        "inspects ",
        "observe ",
        "observes ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let t = trim_rp_value(rest);
            if !t.is_empty() {
                return Some(t);
            }
        }
    }
    None
}

fn extract_memory_recall_topic(lower: &str) -> Option<String> {
    let trimmed = lower.trim().trim_end_matches('?').trim();
    for prefix in [
        "what do you remember about ",
        "what do you know about ",
        "tell me what you remember about ",
        "tell me what you know about ",
        "what did i say about ",
        "what did i tell you about ",
        "do you remember anything about ",
        "recall ",
        "lore ",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            let topic = rest.trim();
            if !topic.is_empty() {
                return Some(topic.to_string());
            }
        }
    }
    if matches!(
        trimmed,
        "recap" | "story so far" | "what happened" | "what did i do" | "who did i meet"
    ) {
        return Some(if trimmed == "who did i meet" {
            "player met npc".to_string()
        } else {
            "player visited carries met".to_string()
        });
    }
    if trimmed == "what do i like" || trimmed == "what do i prefer" {
        return Some("player likes prefers".to_string());
    }
    None
}

fn extract_name_from_text(text: &str) -> Option<String> {
    let lower = text.to_lowercase();
    for marker in [
        "player's name is ",
        "user's name is ",
        "user name is ",
        "my name is ",
        "name is ",
    ] {
        if let Some(idx) = lower.find(marker) {
            let start = idx + marker.len();
            if let Some(rest) = text.get(start..) {
                let candidate = rest
                    .split(|c: char| matches!(c, '.' | ',' | '!' | '?' | ';' | '\n'))
                    .next()
                    .unwrap_or("")
                    .trim();
                let words: Vec<&str> = candidate.split_whitespace().collect();
                if !words.is_empty() && words.len() <= 3 {
                    let first_lower = words[0].to_lowercase();
                    if !matches!(
                        first_lower.as_str(),
                        "graph" | "not" | "unknown" | "what"
                    ) {
                        return Some(candidate.to_string());
                    }
                }
            }
        }
    }
    None
}

fn is_question_or_fallback(text: &str) -> bool {
    let lower = text.to_lowercase();
    text.trim_end().ends_with('?') || lower.contains(FALLBACK_MARKER)
}

fn split_compound_name_role<'a>(raw: &'a str, lower: &str) -> Option<(&'a str, &'a str)> {
    for sep in [
        " and i am a ",
        " and i am an ",
        " and i'm a ",
        " and i'm an ",
        " and my class is ",
        " and my role is ",
        ", i am a ",
        ", i am an ",
        ", i'm a ",
        ", i'm an ",
        ", a ",
        ", an ",
    ] {
        if let Some(idx) = lower.find(sep) {
            let name_part = raw.get(..idx)?;
            let role_part = raw.get(idx + sep.len()..)?;
            return Some((name_part, role_part));
        }
    }
    None
}

fn strip_leading_article(s: &str) -> &str {
    let trimmed = s.trim();
    let lower = trimmed.to_lowercase();
    for article in ["the ", "an ", "a "] {
        if lower.starts_with(article) {
            if let Some(rest) = trimmed.get(article.len()..) {
                let r = rest.trim();
                if !r.is_empty() {
                    return r;
                }
            }
        }
    }
    trimmed
}

fn is_noisy_thread_label(label: &str) -> bool {
    let trimmed = label.trim();
    if trimmed.len() < 3 {
        return true;
    }
    let lower = trimmed.to_lowercase();
    matches!(
        lower.as_str(),
        "user"
            | "player"
            | "identity"
            | "profile"
            | "character"
            | "class"
            | "role"
            | "name"
            | "mechanics"
            | "cue"
            | "self"
            | "item"
            | "items"
            | "npc"
            | "location"
            | "inventory"
            | "fact"
            | "topic"
            | "custom"
            | "user-memory"
            | "user-taught"
            | "near"
            | "the"
            | "and"
    )
}

fn trim_echo_dangling_words(echo: &str) -> String {
    let mut words: Vec<&str> = echo.split_whitespace().collect();
    while let Some(&last) = words.last() {
        let lower = last.to_lowercase();
        let dangling = matches!(
            lower.as_str(),
            "a" | "an"
                | "the"
                | "and"
                | "or"
                | "of"
                | "to"
                | "in"
                | "on"
                | "at"
                | "by"
                | "for"
                | "with"
                | "from"
                | "near"
                | "under"
                | "over"
                | "into"
                | "through"
                | "as"
                | "is"
                | "are"
                | "where"
                | "when"
                | "who"
                | "that"
                | "which"
        );
        if dangling {
            words.pop();
        } else {
            break;
        }
    }
    words.join(" ")
}

fn infer_person_hint(name: &str) -> &'static str {
    let low = name.to_lowercase();
    for f in ["mara", "lyra", "lira", "aria", "mira", "sera", "elena", "clara", "queen", "lady"] {
        if low.contains(f) {
            return "person_f";
        }
    }
    for m in ["torin", "kaelen", "kael", "zev", "bram", "alex", "captain", "lord", "king"] {
        if low.contains(m) {
            return "person_m";
        }
    }
    "person"
}

fn truncate_snippet(text: &str, max_chars: usize) -> String {
    let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if flat.chars().count() <= max_chars {
        flat
    } else {
        let cut: String = flat.chars().take(max_chars.saturating_sub(3)).collect();
        format!("{}...", cut.trim_end())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remembers_user_name_across_turns() {
        let mut engine = ChatbotEngine::from_builtin();
        let r1 = engine.respond("my name is Alex");
        assert!(r1.reply.contains("Alex"));

        let r2 = engine.respond("what is my name?");
        assert_eq!(r2.mode, "memory-recall");
        assert!(r2.reply.contains("Alex"), "unexpected reply: {}", r2.reply);
        assert!(r2.graph_hits >= 1);
    }

    #[test]
    fn parses_compound_name_and_class_and_inventory_question() {
        let mut engine = ChatbotEngine::from_builtin();
        let intro = engine.respond("My name is Lira and I am a ranger");
        assert_eq!(intro.mode, "intent");
        assert!(intro.reply.contains("Lira"));
        assert!(intro.reply.to_lowercase().contains("ranger"));

        let who = engine.respond("Who am I?");
        assert_eq!(who.mode, "memory-recall");
        assert!(who.reply.contains("Lira"), "unexpected: {}", who.reply);
        assert!(
            who.reply.to_lowercase().contains("ranger"),
            "unexpected: {}",
            who.reply
        );

        let pickup = engine.respond("I pick up a brass lantern");
        assert!(
            !pickup.reply.to_lowercase().contains("compass"),
            "should not falsely attach Brass Compass lore: {}",
            pickup.reply
        );

        let inv = engine.respond("What is in my inventory?");
        assert_eq!(inv.mode, "memory-recall");
        assert!(
            inv.reply.to_lowercase().contains("brass lantern"),
            "unexpected: {}",
            inv.reply
        );
    }

    #[test]
    fn tracks_character_class_inventory_and_location() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("my name is Lyren");
        engine.respond("I am a ranger");
        engine.respond("I pick up the brass compass");
        engine.respond("I enter the Lantern and Anchor Tavern");

        let sheet = engine.respond("character sheet");
        assert!(sheet.reply.contains("Lyren"));
        assert!(sheet.reply.to_lowercase().contains("ranger"));

        let inv = engine.respond("inventory");
        assert_eq!(inv.mode, "memory-recall");
        assert!(inv.reply.to_lowercase().contains("brass compass"));

        let loc = engine.respond("where am i?");
        assert_eq!(loc.mode, "memory-recall");
        assert!(loc.reply.to_lowercase().contains("tavern"));
    }

    #[test]
    fn teach_fact_is_retrievable() {
        let mut engine = ChatbotEngine::from_builtin();
        let fid = engine.teach_fact("Guildmaster Orin hides a silver sigil beneath the tavern hearth.");
        assert!(fid > 0);

        let resp = engine.respond("Where does Guildmaster Orin hide the silver sigil?");
        assert!(
            resp.reply.to_lowercase().contains("hearth"),
            "unexpected reply: {}",
            resp.reply
        );
        assert!(resp.confidence >= 0.4);
        assert!(matches!(resp.mode, "graph-rag" | "memory-recall" | "model-retrieval"));
    }

    #[test]
    fn answers_pretrained_lore_and_emote() {
        let mut engine = ChatbotEngine::from_builtin();
        let resp = engine.respond("Who is Mara Voss?");
        assert!(resp.reply.to_lowercase().contains("tavern"));
        assert!(resp.confidence >= 0.4);
        assert!(!resp.sources.is_empty());

        let emote = engine.respond("*examines the sunken ruins of vael*");
        assert!(emote.reply.to_lowercase().contains("ruins") || emote.reply.to_lowercase().contains("vael"));
    }

    #[test]
    fn low_confidence_query_falls_back_honestly() {
        let mut engine = ChatbotEngine::from_builtin();
        let resp = engine.respond("xyzzy blorp quux flibbertigibbet");
        assert_eq!(resp.mode, "fallback");
        assert!(resp.confidence < 0.2);
        assert!(resp.reply.contains("/teach"));
    }

    #[test]
    fn handles_greetings_and_identity() {
        let mut engine = ChatbotEngine::from_builtin();
        let hi = engine.respond("hello");
        assert_eq!(hi.mode, "intent");
        let id = engine.respond("who are you?");
        assert_eq!(id.mode, "intent");
        assert!(id.reply.to_lowercase().contains("roleplay"));
    }

    #[test]
    fn save_and_load_preserves_taught_facts() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.teach_fact("The secret passcode for the obsidian vault is amethyst.");

        let pid = std::process::id();
        let model_path = std::env::temp_dir().join(format!("graph_chat_rs_eng_m_{}.ckpt", pid));
        let graph_path = std::env::temp_dir().join(format!("graph_chat_rs_eng_g_{}.db", pid));

        engine
            .save_state(&model_path, &graph_path)
            .expect("save_state should succeed");

        let mut loaded = ChatbotEngine::load_or_init(&model_path, &graph_path);
        let _ = std::fs::remove_file(&model_path);
        let _ = std::fs::remove_file(&graph_path);

        let resp = loaded.respond("What is the obsidian vault passcode?");
        assert!(
            resp.reply.to_lowercase().contains("amethyst"),
            "unexpected reply: {}",
            resp.reply
        );
    }

    #[test]
    fn character_sheet_syncs_and_persists_across_reload() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("My name is Lira and I am a ranger");
        engine.respond("I enter the Lantern and Anchor Tavern");
        engine.respond("I pick up a brass lantern");
        engine.respond("I pick up a silver ring");
        engine.respond("I drop the silver ring");

        assert_eq!(engine.character.name.as_deref(), Some("Lira"));
        assert_eq!(engine.character.role.as_deref(), Some("ranger"));
        assert_eq!(engine.character.location.as_deref(), Some("the Lantern and Anchor Tavern"));
        assert_eq!(engine.character.inventory.len(), 1);
        assert!(engine.character.inventory[0].to_lowercase().contains("brass lantern"));

        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("graph_chat_rs_char_eng_{}", pid));
        let model_path = dir.join("model.ckpt");
        let graph_path = dir.join("graph.db");
        let char_path = dir.join("character.sheet");

        engine
            .save_all(&model_path, &graph_path, &char_path)
            .expect("save_all should succeed");

        let mut loaded = ChatbotEngine::load_or_init_all(&model_path, &graph_path, &char_path);
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(loaded.character, engine.character);
        let sheet_resp = loaded.respond("character sheet");
        assert!(sheet_resp.reply.contains("Lira"));
        assert!(sheet_resp.reply.contains("ranger"));
        assert!(sheet_resp.reply.contains("brass lantern"));
    }

    #[test]
    fn ingest_dir_loads_markdown_lore_pack() {
        let pid = std::process::id();
        let lore_dir = std::env::temp_dir().join(format!("graph_chat_rs_lore_pack_{}", pid));
        let _ = std::fs::remove_dir_all(&lore_dir);
        std::fs::create_dir_all(lore_dir.join("kingdom")).expect("create lore dir");
        std::fs::write(
            lore_dir.join("kingdom/moonhaven.md"),
            "# Moonhaven\n## Moonhaven Gate\nThe Moonhaven Gate is forged from pale star-iron that sings in winter storms.\n",
        )
        .expect("write markdown lore");

        let mut engine = ChatbotEngine::from_builtin();
        let count = engine.ingest_dir(&lore_dir).expect("ingest_dir should succeed");
        let _ = std::fs::remove_dir_all(&lore_dir);

        assert_eq!(count, 1);
        let resp = engine.respond("Tell me about the Moonhaven Gate");
        assert!(
            resp.reply.to_lowercase().contains("star-iron"),
            "unexpected reply: {}",
            resp.reply
        );
    }

    #[test]
    fn tracks_npc_disposition_quests_and_surfaces_contradictions() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("I accept the quest to find the Cipher Key.");
        let quests = engine.respond("my quests");
        assert!(quests.reply.to_lowercase().contains("cipher key"));

        engine.respond("I meet Mara Voss at the Lantern and Anchor Tavern.");
        let ally = engine.respond("Mara Voss trusts me.");
        assert!(ally.reply.to_lowercase().contains("allied"));

        let greet_ally = engine.respond("I talk to Mara Voss");
        assert!(greet_ally.reply.to_lowercase().contains("allied"));

        let turn_hostile = engine.respond("Mara Voss hates me.");
        assert!(turn_hostile.reply.to_lowercase().contains("hostile"));
        assert!(
            turn_hostile.reply.contains("Canon update:"),
            "expected polite contradiction notice, got: {}",
            turn_hostile.reply
        );

        let npcs = engine.respond("npcs");
        assert!(npcs.reply.to_lowercase().contains("mara voss"));
        assert!(npcs.reply.to_lowercase().contains("hostile"));
    }

    #[test]
    fn coreference_resolution_and_explain_paths() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("I talk to Mara Voss");
        let (resolved, notes) = engine.resolve_coreferences("I ask her about the tavern");
        assert!(
            resolved.contains("Mara Voss"),
            "expected pronoun resolved to Mara Voss, got: {resolved}"
        );
        assert!(!notes.is_empty());

        let follow = engine.respond("I ask her about the Lantern and Anchor Tavern");
        assert!(
            follow.reply.to_lowercase().contains("mara")
                || follow.reply.to_lowercase().contains("tavern"),
            "unexpected reply: {}",
            follow.reply
        );
        let explanation = engine.format_last_explanation();
        assert!(explanation.contains("coref:"));
        assert!(explanation.contains("Mara Voss"));
    }

    #[test]
    fn risky_action_runs_skill_check_and_transitions_scene() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("My name is Lira and I am a ranger");
        let resp = engine.respond("I sneak past the guard toward the Iron Citadel");
        assert_eq!(engine.rules.scene, crate::rules::SceneState::Stealth);
        assert!(
            resp.reply.contains("[Skill Check (stealth)"),
            "expected skill check badge, got: {}",
            resp.reply
        );
    }

    #[test]
    fn feedback_trains_reranker_and_persists() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("Tell me about Briarwood Forest");
        assert!(engine.last_candidate_features.is_some());

        let msg = engine.submit_feedback(true).expect("good feedback succeeds");
        assert!(msg.contains("1 good"));
        assert_eq!(engine.ranker.examples_seen, 1);

        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_chat_ranker_{}.model",
            std::process::id()
        ));
        engine.save_stage4(&path).expect("save ranker");
        let mut other = ChatbotEngine::from_builtin();
        other.load_stage4(&path);
        let _ = std::fs::remove_file(&path);
        assert_eq!(other.ranker.examples_seen, 1);
        assert_eq!(other.ranker.positive_count, 1);
    }
}
