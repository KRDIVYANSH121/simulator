//! Persistent graph-based memory with spreading activation and lossless TSV I/O.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tokenizer;

const FILE_HEADER: &str = "GRAPH_CHAT_MEMORY\t1";
const REVERSE_EDGE_DISCOUNT: f64 = 0.55;
const MIN_PROPAGATION_ENERGY: f64 = 1e-4;
const MAX_NODE_WEIGHT: f64 = 10.0;
const MAX_EDGE_WEIGHT: f64 = 10.0;

/// Semantic type of a node in [`KnowledgeGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NodeKind {
    Concept,
    Fact,
    Turn,
    Entity,
    Topic,
}

impl NodeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            NodeKind::Concept => "concept",
            NodeKind::Fact => "fact",
            NodeKind::Turn => "turn",
            NodeKind::Entity => "entity",
            NodeKind::Topic => "topic",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "concept" => Some(NodeKind::Concept),
            "fact" => Some(NodeKind::Fact),
            "turn" => Some(NodeKind::Turn),
            "entity" => Some(NodeKind::Entity),
            "topic" => Some(NodeKind::Topic),
            _ => None,
        }
    }
}

impl fmt::Display for NodeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Relationship type for a directed edge in [`KnowledgeGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    RelatedTo,
    Mentions,
    FollowedBy,
    DerivedFrom,
    Supports,
    PartOf,
}

impl EdgeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            EdgeKind::RelatedTo => "related_to",
            EdgeKind::Mentions => "mentions",
            EdgeKind::FollowedBy => "followed_by",
            EdgeKind::DerivedFrom => "derived_from",
            EdgeKind::Supports => "supports",
            EdgeKind::PartOf => "part_of",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        let norm = s.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "related_to" | "relatedto" => Some(EdgeKind::RelatedTo),
            "mentions" => Some(EdgeKind::Mentions),
            "followed_by" | "followedby" => Some(EdgeKind::FollowedBy),
            "derived_from" | "derivedfrom" => Some(EdgeKind::DerivedFrom),
            "supports" => Some(EdgeKind::Supports),
            "part_of" | "partof" => Some(EdgeKind::PartOf),
            _ => None,
        }
    }
}

impl fmt::Display for EdgeKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A single vertex stored in [`KnowledgeGraph`].
#[derive(Debug, Clone)]
pub struct Node {
    pub id: u64,
    pub kind: NodeKind,
    pub label: String,
    pub content: String,
    pub weight: f64,
    pub access_count: u64,
    pub timestamp: u64,
    pub tags: Vec<String>,
}

/// A directed, weighted, reinforceable edge between two nodes.
#[derive(Debug, Clone)]
pub struct Edge {
    pub from: u64,
    pub to: u64,
    pub kind: EdgeKind,
    pub weight: f64,
    pub reinforcement: u64,
}

/// Summary counts of a [`KnowledgeGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GraphStats {
    pub node_count: usize,
    pub edge_count: usize,
    pub turn_count: usize,
    pub fact_count: usize,
    pub concept_count: usize,
    pub entity_count: usize,
    pub topic_count: usize,
}

/// Result entry produced by [`KnowledgeGraph::spreading_activation`].
#[derive(Debug, Clone)]
pub struct ActivatedNode {
    pub node_id: u64,
    pub score: f64,
    pub hops: usize,
    pub via_edge: Option<EdgeKind>,
}

/// Graph-based associative memory backing conversational recall and Graph-RAG.
#[derive(Debug, Clone, Default)]
pub struct KnowledgeGraph {
    nodes: HashMap<u64, Node>,
    edges: Vec<Edge>,
    outgoing: HashMap<u64, Vec<usize>>,
    incoming: HashMap<u64, Vec<usize>>,
    edge_index: HashMap<(u64, u64, EdgeKind), usize>,
    label_index: HashMap<(NodeKind, String), u64>,
    fact_index: HashMap<String, u64>,
    next_id: u64,
}

impl KnowledgeGraph {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            edges: Vec::new(),
            outgoing: HashMap::new(),
            incoming: HashMap::new(),
            edge_index: HashMap::new(),
            label_index: HashMap::new(),
            fact_index: HashMap::new(),
            next_id: 1,
        }
    }

    fn alloc_id(&mut self) -> u64 {
        let id = if self.next_id == 0 { 1 } else { self.next_id };
        self.next_id = id + 1;
        id
    }

    fn now_timestamp() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0)
    }

    fn merge_tags(existing: &mut Vec<String>, incoming: Vec<String>) {
        for tag in incoming {
            let clean = tag.trim().to_lowercase();
            if !clean.is_empty() && !existing.iter().any(|t| t.eq_ignore_ascii_case(&clean)) {
                existing.push(clean);
            }
        }
    }

    fn normalize_tags(tags: Vec<String>) -> Vec<String> {
        let mut out = Vec::new();
        Self::merge_tags(&mut out, tags);
        out
    }

    /// Inserts a node or reinforces an existing matching node.
    ///
    /// Deduplication rules:
    /// - `Concept`, `Entity`, `Topic`: deduplicated by `(kind, lowercased label)`.
    /// - `Fact`: deduplicated by exact lowercased trimmed `content`.
    /// - `Turn`: always inserted as a new node.
    pub fn add_node(
        &mut self,
        kind: NodeKind,
        label: &str,
        content: &str,
        weight: f64,
        tags: Vec<String>,
    ) -> u64 {
        let label_clean = label.trim();
        let content_clean = content.trim();
        let safe_weight = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            1.0
        };
        let now = Self::now_timestamp();

        match kind {
            NodeKind::Concept | NodeKind::Entity | NodeKind::Topic => {
                let key = (kind, canonical_label_key(kind, label_clean));
                if let Some(&existing_id) = self.label_index.get(&key) {
                    if let Some(node) = self.nodes.get_mut(&existing_id) {
                        node.weight = (node.weight + safe_weight * 0.25).min(MAX_NODE_WEIGHT);
                        node.access_count += 1;
                        node.timestamp = now;
                        if node.content.is_empty() && !content_clean.is_empty() {
                            node.content = content_clean.to_string();
                        }
                        Self::merge_tags(&mut node.tags, tags);
                    }
                    return existing_id;
                }

                let id = self.alloc_id();
                let node = Node {
                    id,
                    kind,
                    label: label_clean.to_string(),
                    content: content_clean.to_string(),
                    weight: safe_weight.min(MAX_NODE_WEIGHT),
                    access_count: 1,
                    timestamp: now,
                    tags: Self::normalize_tags(tags),
                };
                self.label_index.insert(key, id);
                self.nodes.insert(id, node);
                id
            }
            NodeKind::Fact => {
                let key = content_clean.to_lowercase();
                if let Some(&existing_id) = self.fact_index.get(&key) {
                    if let Some(node) = self.nodes.get_mut(&existing_id) {
                        node.weight = (node.weight + safe_weight * 0.25).min(MAX_NODE_WEIGHT);
                        node.access_count += 1;
                        node.timestamp = now;
                        Self::merge_tags(&mut node.tags, tags);
                    }
                    return existing_id;
                }

                let final_label = if label_clean.is_empty() {
                    truncate_chars(content_clean, 48)
                } else {
                    label_clean.to_string()
                };
                let id = self.alloc_id();
                let node = Node {
                    id,
                    kind,
                    label: final_label,
                    content: content_clean.to_string(),
                    weight: safe_weight.min(MAX_NODE_WEIGHT),
                    access_count: 1,
                    timestamp: now,
                    tags: Self::normalize_tags(tags),
                };
                self.fact_index.insert(key, id);
                self.nodes.insert(id, node);
                id
            }
            NodeKind::Turn => {
                let id = self.alloc_id();
                let node = Node {
                    id,
                    kind,
                    label: label_clean.to_string(),
                    content: content_clean.to_string(),
                    weight: safe_weight.min(MAX_NODE_WEIGHT),
                    access_count: 1,
                    timestamp: now,
                    tags: Self::normalize_tags(tags),
                };
                self.nodes.insert(id, node);
                id
            }
        }
    }

    /// Inserts a directed edge or reinforces an existing `(from, to, kind)` edge.
    ///
    /// Self-loops and edges referencing missing nodes are ignored.
    pub fn add_edge(&mut self, from: u64, to: u64, kind: EdgeKind, weight: f64) {
        if from == to || !self.nodes.contains_key(&from) || !self.nodes.contains_key(&to) {
            return;
        }
        let safe_weight = if weight.is_finite() && weight > 0.0 {
            weight
        } else {
            0.1
        };

        let key = (from, to, kind);
        if let Some(&idx) = self.edge_index.get(&key) {
            let edge = &mut self.edges[idx];
            edge.weight = (edge.weight + safe_weight * 0.35).min(MAX_EDGE_WEIGHT);
            edge.reinforcement += 1;
            return;
        }

        let idx = self.edges.len();
        self.edges.push(Edge {
            from,
            to,
            kind,
            weight: safe_weight.min(MAX_EDGE_WEIGHT),
            reinforcement: 1,
        });
        self.edge_index.insert(key, idx);
        self.outgoing.entry(from).or_default().push(idx);
        self.incoming.entry(to).or_default().push(idx);
    }

    pub fn get_node(&self, id: u64) -> Option<&Node> {
        self.nodes.get(&id)
    }

    pub fn find_by_label(&self, label: &str) -> Option<&Node> {
        let key = label.trim().to_lowercase();
        if key.is_empty() {
            return None;
        }

        for kind in [NodeKind::Entity, NodeKind::Topic, NodeKind::Concept] {
            if let Some(&id) = self.label_index.get(&(kind, canonical_label_key(kind, label))) {
                return self.nodes.get(&id);
            }
        }

        self.nodes
            .values()
            .filter(|n| n.label.eq_ignore_ascii_case(&key))
            .min_by_key(|n| n.id)
    }

    /// Returns outgoing neighbors `(edge, target_node)` for the given node id.
    pub fn neighbors(&self, id: u64) -> Vec<(&Edge, &Node)> {
        let Some(indices) = self.outgoing.get(&id) else {
            return Vec::new();
        };

        indices
            .iter()
            .filter_map(|&idx| {
                let edge = self.edges.get(idx)?;
                let node = self.nodes.get(&edge.to)?;
                Some((edge, node))
            })
            .collect()
    }

    /// Records a fact node and links Topic, Concept, and co-occurring concept edges.
    pub fn record_fact(&mut self, fact: &str, tags: Vec<String>) -> u64 {
        let clean = fact.trim();
        let label = truncate_chars(clean, 48);
        let norm_tags = Self::normalize_tags(tags);
        let fact_id = self.add_node(NodeKind::Fact, &label, clean, 1.5, norm_tags.clone());

        for tag in &norm_tags {
            let topic_id = self.add_node(
                NodeKind::Topic,
                tag,
                &format!("Topic: {tag}"),
                1.0,
                Vec::new(),
            );
            self.add_edge(fact_id, topic_id, EdgeKind::PartOf, 1.0);
        }

        let concepts = unique_terms(tokenizer::content_tokens(clean), 12);
        let mut concept_ids = Vec::with_capacity(concepts.len());
        for term in concepts {
            let cid = self.add_node(NodeKind::Concept, &term, &term, 1.0, Vec::new());
            self.add_edge(fact_id, cid, EdgeKind::Mentions, 0.9);
            concept_ids.push(cid);
        }

        let pair_limit = concept_ids.len().min(8);
        for i in 0..pair_limit {
            for j in (i + 1)..pair_limit {
                self.add_edge(concept_ids[i], concept_ids[j], EdgeKind::RelatedTo, 0.5);
                self.add_edge(concept_ids[j], concept_ids[i], EdgeKind::RelatedTo, 0.5);
            }
        }

        fact_id
    }

    /// Records a conversational turn, linking sequential flow, extracted concepts
    /// and entities, and auto-extracted personal facts from user utterances.
    pub fn record_turn(&mut self, role: &str, text: &str, prev_turn_id: Option<u64>) -> u64 {
        let clean_role = role.trim().to_lowercase();
        let clean_text = text.trim();
        let turn_id = self.add_node(
            NodeKind::Turn,
            &format!("turn:{clean_role}"),
            clean_text,
            1.0,
            vec![clean_role.clone()],
        );

        if let Some(prev_id) = prev_turn_id {
            self.add_edge(prev_id, turn_id, EdgeKind::FollowedBy, 1.0);
        }

        let concepts = unique_terms(tokenizer::content_tokens(clean_text), 12);
        for term in concepts {
            let cid = self.add_node(NodeKind::Concept, &term, &term, 0.9, Vec::new());
            self.add_edge(turn_id, cid, EdgeKind::Mentions, 0.8);
        }

        for entity in extract_entities(clean_text) {
            let eid = self.add_node(NodeKind::Entity, &entity, &entity, 1.1, Vec::new());
            self.add_edge(turn_id, eid, EdgeKind::Mentions, 1.0);
        }

        if clean_role == "user" {
            for extracted in extract_personal_facts(clean_text) {
                let fact_id = self.record_fact(&extracted.fact, extracted.tags);
                // Give user-provided personal memories slightly higher salience.
                if let Some(node) = self.nodes.get_mut(&fact_id) {
                    node.weight = node.weight.max(2.0).min(MAX_NODE_WEIGHT);
                }
                if let Some(entity_name) = extracted.entity {
                    let eid = self.add_node(
                        NodeKind::Entity,
                        &entity_name,
                        &entity_name,
                        1.4,
                        vec![extracted.entity_tag.to_string()],
                    );
                    self.add_edge(fact_id, eid, EdgeKind::Mentions, 1.2);
                    self.add_edge(turn_id, eid, EdgeKind::Mentions, 1.2);
                }
                self.add_edge(turn_id, fact_id, EdgeKind::Supports, 1.2);
            }
        }

        turn_id
    }

    /// Cycle-safe weighted BFS spreading activation traversing outgoing edges
    /// and reverse-discounted incoming edges.
    pub fn spreading_activation(
        &self,
        seeds: &[u64],
        max_hops: usize,
        decay: f64,
        top_k: usize,
    ) -> Vec<ActivatedNode> {
        if seeds.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let safe_decay = if decay.is_finite() {
            decay.clamp(0.0, 1.0)
        } else {
            0.6
        };

        let mut scores: HashMap<u64, f64> = HashMap::new();
        let mut hops_map: HashMap<u64, usize> = HashMap::new();
        let mut via_map: HashMap<u64, Option<EdgeKind>> = HashMap::new();
        let mut current_layer: Vec<u64> = Vec::new();

        for &seed in seeds {
            if self.nodes.contains_key(&seed) && !scores.contains_key(&seed) {
                scores.insert(seed, 1.0);
                hops_map.insert(seed, 0);
                via_map.insert(seed, None);
                current_layer.push(seed);
            }
        }

        if current_layer.is_empty() {
            return Vec::new();
        }

        for hop in 0..max_hops {
            let mut next_scores: HashMap<u64, f64> = HashMap::new();
            let mut next_via: HashMap<u64, (f64, EdgeKind)> = HashMap::new();

            for &node_id in &current_layer {
                let energy = scores.get(&node_id).copied().unwrap_or(0.0);
                if energy < MIN_PROPAGATION_ENERGY {
                    continue;
                }

                let out_edges = self.outgoing.get(&node_id).map(Vec::as_slice).unwrap_or(&[]);
                let in_edges = self.incoming.get(&node_id).map(Vec::as_slice).unwrap_or(&[]);
                let degree = (out_edges.len() + in_edges.len()).max(1) as f64;
                let norm = degree.sqrt();

                for &edge_idx in out_edges {
                    let edge = &self.edges[edge_idx];
                    let target = edge.to;
                    if hops_map.get(&target).map_or(false, |&h| h <= hop) {
                        continue;
                    }
                    let step = (edge.weight.clamp(0.1, 3.0) / norm).min(1.0);
                    let delta = energy * safe_decay * step;
                    if delta < MIN_PROPAGATION_ENERGY {
                        continue;
                    }
                    let entry = next_scores.entry(target).or_insert(0.0);
                    *entry = (*entry + delta).min(10.0);
                    match next_via.get_mut(&target) {
                        Some((best_d, best_kind)) if delta > *best_d => {
                            *best_d = delta;
                            *best_kind = edge.kind;
                        }
                        None => {
                            next_via.insert(target, (delta, edge.kind));
                        }
                        _ => {}
                    }
                }

                for &edge_idx in in_edges {
                    let edge = &self.edges[edge_idx];
                    let target = edge.from;
                    if hops_map.get(&target).map_or(false, |&h| h <= hop) {
                        continue;
                    }
                    let step = (edge.weight.clamp(0.1, 3.0) / norm).min(1.0);
                    let delta = energy * safe_decay * REVERSE_EDGE_DISCOUNT * step;
                    if delta < MIN_PROPAGATION_ENERGY {
                        continue;
                    }
                    let entry = next_scores.entry(target).or_insert(0.0);
                    *entry = (*entry + delta).min(10.0);
                    match next_via.get_mut(&target) {
                        Some((best_d, best_kind)) if delta > *best_d => {
                            *best_d = delta;
                            *best_kind = edge.kind;
                        }
                        None => {
                            next_via.insert(target, (delta, edge.kind));
                        }
                        _ => {}
                    }
                }
            }

            if next_scores.is_empty() {
                break;
            }

            let mut next_layer = Vec::with_capacity(next_scores.len());
            for (nid, s) in next_scores {
                scores.insert(nid, s);
                hops_map.insert(nid, hop + 1);
                if let Some((_d, kind)) = next_via.get(&nid) {
                    via_map.insert(nid, Some(*kind));
                }
                next_layer.push(nid);
            }
            next_layer.sort_unstable();
            current_layer = next_layer;
        }

        let mut results: Vec<ActivatedNode> = scores
            .into_iter()
            .map(|(node_id, score)| ActivatedNode {
                node_id,
                score,
                hops: hops_map.get(&node_id).copied().unwrap_or(0),
                via_edge: via_map.get(&node_id).copied().flatten(),
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.hops.cmp(&b.hops))
                .then_with(|| a.node_id.cmp(&b.node_id))
        });
        results.truncate(top_k);
        results
    }

    /// Retrieves relevant nodes using cosine TF similarity, label match boosts,
    /// and multi-hop spreading activation from the top seed matches.
    pub fn retrieve_relevant(
        &self,
        query: &str,
        max_hops: usize,
        top_k: usize,
    ) -> Vec<(f64, &Node, usize)> {
        if top_k == 0 || self.nodes.is_empty() {
            return Vec::new();
        }

        let query_tokens = {
            let ct = tokenizer::content_tokens(query);
            if ct.is_empty() {
                tokenizer::tokenize(query)
            } else {
                ct
            }
        };
        if query_tokens.is_empty() {
            return Vec::new();
        }
        let query_lower = query.trim().to_lowercase();
        let query_set: HashSet<&str> = query_tokens.iter().map(String::as_str).collect();

        let mut scored_seeds: Vec<(f64, u64)> = Vec::new();
        for node in self.nodes.values() {
            let is_turn_label = node.kind == NodeKind::Turn;
            let content_toks = tokenizer::content_tokens(&node.content);
            let node_toks = if content_toks.is_empty() {
                tokenizer::tokenize(&node.content)
            } else {
                content_toks
            };

            let mut sim = tokenizer::cosine_tf_similarity(&query_tokens, &node_toks);

            if !node_toks.is_empty() {
                let node_set: HashSet<&str> = node_toks.iter().map(String::as_str).collect();
                let coverage_hits = query_set
                    .iter()
                    .filter(|t| node_set.contains(**t))
                    .count();
                if coverage_hits > 0 {
                    sim += 0.35 * (coverage_hits as f64 / query_set.len() as f64);
                }
            }

            if !is_turn_label {
                let (exact_boost, phrase_boost, label_tok_boost) = match node.kind {
                    NodeKind::Concept => (0.18, 0.12, 0.08),
                    NodeKind::Topic => (0.45, 0.28, 0.18),
                    NodeKind::Entity | NodeKind::Fact => (0.65, 0.45, 0.25),
                    NodeKind::Turn => (0.0, 0.0, 0.0),
                };
                let label_lower = node.label.to_lowercase();
                if label_lower.len() >= 2 {
                    if query_lower == label_lower {
                        sim += exact_boost;
                    } else if contains_whole_phrase(&query_lower, &label_lower) {
                        sim += phrase_boost;
                    }
                }

                let label_toks = tokenizer::content_tokens(&node.label);
                if !label_toks.is_empty() {
                    let hits = label_toks
                        .iter()
                        .filter(|t| query_set.contains(t.as_str()))
                        .count();
                    if hits > 0 {
                        sim += label_tok_boost * (hits as f64 / label_toks.len() as f64);
                    }
                }
            }

            if sim <= 0.05 {
                continue;
            }

            let kind_boost = match node.kind {
                NodeKind::Fact => 1.25,
                NodeKind::Entity | NodeKind::Topic => 1.02,
                NodeKind::Concept => 0.85,
                NodeKind::Turn => 0.80,
            };
            let weight_boost = 0.85 + 0.15 * node.weight.clamp(0.1, 5.0).sqrt();
            scored_seeds.push((sim * kind_boost * weight_boost, node.id));
        }

        if scored_seeds.is_empty() {
            return Vec::new();
        }

        scored_seeds.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        scored_seeds.truncate(6);

        let max_seed_score = scored_seeds[0].0.max(0.01);
        let seed_score_map: HashMap<u64, f64> = scored_seeds.iter().map(|&(s, id)| (id, s)).collect();
        let seed_ids: Vec<u64> = scored_seeds.iter().map(|&(_, id)| id).collect();

        let activated = self.spreading_activation(
            &seed_ids,
            max_hops,
            0.65,
            top_k.saturating_mul(3).max(16),
        );

        let mut results: Vec<(f64, &Node, usize)> = activated
            .into_iter()
            .filter_map(|act| {
                let node = self.nodes.get(&act.node_id)?;
                let base_score = if let Some(&seed_score) = seed_score_map.get(&act.node_id) {
                    0.65 * seed_score + 0.35 * act.score * max_seed_score
                } else {
                    act.score * max_seed_score
                };
                let weight_factor = 0.85 + 0.15 * node.weight.clamp(0.1, 5.0).sqrt();
                Some((base_score * weight_factor, node, act.hops))
            })
            .collect();

        results.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.1.id.cmp(&b.1.id))
        });
        results.truncate(top_k);
        results
    }

    /// Multiplies all node and edge weights by `factor`, floored at `min_weight`.
    pub fn apply_decay(&mut self, factor: f64, min_weight: f64) {
        let safe_factor = if factor.is_finite() {
            factor.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let safe_min = if min_weight.is_finite() {
            min_weight.max(0.0)
        } else {
            0.0
        };

        for node in self.nodes.values_mut() {
            node.weight = (node.weight * safe_factor).max(safe_min);
        }
        for edge in &mut self.edges {
            edge.weight = (edge.weight * safe_factor).max(safe_min);
        }
    }

    pub fn stats(&self) -> GraphStats {
        let mut stats = GraphStats {
            node_count: self.nodes.len(),
            edge_count: self.edges.len(),
            turn_count: 0,
            fact_count: 0,
            concept_count: 0,
            entity_count: 0,
            topic_count: 0,
        };

        for node in self.nodes.values() {
            match node.kind {
                NodeKind::Turn => stats.turn_count += 1,
                NodeKind::Fact => stats.fact_count += 1,
                NodeKind::Concept => stats.concept_count += 1,
                NodeKind::Entity => stats.entity_count += 1,
                NodeKind::Topic => stats.topic_count += 1,
            }
        }

        stats
    }

    /// Returns a human-readable summary of the graph and its highest-weight nodes.
    pub fn format_summary(&self, max_nodes: usize) -> String {
        let s = self.stats();
        let mut out = format!(
            "Graph Memory: {} nodes ({} facts, {} concepts, {} entities, {} topics, {} turns), {} edges\n",
            s.node_count,
            s.fact_count,
            s.concept_count,
            s.entity_count,
            s.topic_count,
            s.turn_count,
            s.edge_count
        );

        if max_nodes == 0 || self.nodes.is_empty() {
            return out;
        }

        let mut ordered: Vec<&Node> = self.nodes.values().collect();
        ordered.sort_by(|a, b| {
            b.weight
                .total_cmp(&a.weight)
                .then_with(|| b.access_count.cmp(&a.access_count))
                .then_with(|| a.id.cmp(&b.id))
        });

        for node in ordered.into_iter().take(max_nodes) {
            let deg = self.outgoing.get(&node.id).map_or(0, Vec::len)
                + self.incoming.get(&node.id).map_or(0, Vec::len);
            let snippet = truncate_chars(&node.content.replace('\n', " "), 80);
            out.push_str(&format!(
                "  [{}] ({}) {} [w={:.2}, acc={}, deg={}]: {}\n",
                node.id, node.kind, node.label, node.weight, node.access_count, deg, snippet
            ));
        }

        out
    }

    /// Saves the graph in a lossless escaped line-based TSV format, creating
    /// parent directories when needed.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);

        writeln!(writer, "{FILE_HEADER}")?;
        writeln!(writer, "META\t{}", self.next_id.max(1))?;

        let mut nodes: Vec<&Node> = self.nodes.values().collect();
        nodes.sort_by_key(|n| n.id);
        for node in nodes {
            write!(
                writer,
                "N\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                node.id,
                node.kind.as_str(),
                escape_field(&node.label),
                escape_field(&node.content),
                node.weight,
                node.access_count,
                node.timestamp,
                node.tags.len()
            )?;
            for tag in &node.tags {
                write!(writer, "\t{}", escape_field(tag))?;
            }
            writeln!(writer)?;
        }

        let mut edges: Vec<&Edge> = self.edges.iter().collect();
        edges.sort_by(|a, b| {
            a.from
                .cmp(&b.from)
                .then_with(|| a.to.cmp(&b.to))
                .then_with(|| a.kind.as_str().cmp(b.kind.as_str()))
        });
        for edge in edges {
            writeln!(
                writer,
                "E\t{}\t{}\t{}\t{}\t{}",
                edge.from,
                edge.to,
                edge.kind.as_str(),
                edge.weight,
                edge.reinforcement
            )?;
        }

        writer.flush()
    }

    /// Loads a graph previously written with [`KnowledgeGraph::save_to_file`].
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty graph file"))??;
        if header != FILE_HEADER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected graph file header: {header}"),
            ));
        }

        let mut graph = Self::new();
        let mut max_seen_id = 0u64;

        for (line_idx, line_res) in lines.enumerate() {
            let line = line_res?;
            if line.is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let line_no = line_idx + 2;

            match fields[0] {
                "META" => {
                    if fields.len() != 2 {
                        return Err(invalid_data(line_no, "invalid META field count"));
                    }
                    let parsed_next: u64 = fields[1]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid META next_id"))?;
                    graph.next_id = graph.next_id.max(parsed_next);
                }
                "N" => {
                    if fields.len() < 9 {
                        return Err(invalid_data(line_no, "invalid node field count"));
                    }
                    let id: u64 = fields[1]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node id"))?;
                    let kind = NodeKind::parse(fields[2])
                        .ok_or_else(|| invalid_data(line_no, "invalid node kind"))?;
                    let label = unescape_field(fields[3])
                        .map_err(|e| invalid_data(line_no, &format!("bad node label: {e}")))?;
                    let content = unescape_field(fields[4])
                        .map_err(|e| invalid_data(line_no, &format!("bad node content: {e}")))?;
                    let weight: f64 = fields[5]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node weight"))?;
                    let access_count: u64 = fields[6]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node access_count"))?;
                    let timestamp: u64 = fields[7]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node timestamp"))?;
                    let tag_count: usize = fields[8]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid tag count"))?;
                    if fields.len() != 9 + tag_count {
                        return Err(invalid_data(line_no, "tag count mismatch"));
                    }
                    let mut tags = Vec::with_capacity(tag_count);
                    for raw_tag in &fields[9..] {
                        let tag = unescape_field(raw_tag)
                            .map_err(|e| invalid_data(line_no, &format!("bad tag: {e}")))?;
                        tags.push(tag);
                    }

                    max_seen_id = max_seen_id.max(id);
                    match kind {
                        NodeKind::Concept | NodeKind::Entity | NodeKind::Topic => {
                            graph
                                .label_index
                                .insert((kind, canonical_label_key(kind, &label)), id);
                        }
                        NodeKind::Fact => {
                            graph.fact_index.insert(content.to_lowercase(), id);
                        }
                        NodeKind::Turn => {}
                    }
                    graph.nodes.insert(
                        id,
                        Node {
                            id,
                            kind,
                            label,
                            content,
                            weight,
                            access_count,
                            timestamp,
                            tags,
                        },
                    );
                }
                "E" => {
                    if fields.len() != 6 {
                        return Err(invalid_data(line_no, "invalid edge field count"));
                    }
                    let from: u64 = fields[1]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge from"))?;
                    let to: u64 = fields[2]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge to"))?;
                    let kind = EdgeKind::parse(fields[3])
                        .ok_or_else(|| invalid_data(line_no, "invalid edge kind"))?;
                    let weight: f64 = fields[4]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge weight"))?;
                    let reinforcement: u64 = fields[5]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge reinforcement"))?;

                    let idx = graph.edges.len();
                    graph.edges.push(Edge {
                        from,
                        to,
                        kind,
                        weight,
                        reinforcement,
                    });
                    graph.edge_index.insert((from, to, kind), idx);
                    graph.outgoing.entry(from).or_default().push(idx);
                    graph.incoming.entry(to).or_default().push(idx);
                }
                other => {
                    return Err(invalid_data(
                        line_no,
                        &format!("unknown record tag: {other}"),
                    ));
                }
            }
        }

        graph.next_id = graph.next_id.max(max_seen_id + 1);
        Ok(graph)
    }
}

struct ExtractedFact {
    fact: String,
    tags: Vec<String>,
    entity: Option<String>,
    entity_tag: &'static str,
}

fn invalid_data(line_no: usize, msg: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("graph file line {line_no}: {msg}"),
    )
}

fn escape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn unescape_field(s: &str) -> Result<String, &'static str> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch != '\\' {
            out.push(ch);
            continue;
        }
        match chars.next() {
            Some('\\') => out.push('\\'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some('t') => out.push('\t'),
            Some(_) => return Err("unknown escape sequence"),
            None => return Err("trailing backslash"),
        }
    }
    Ok(out)
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let truncated: String = s.chars().take(max_chars.saturating_sub(3)).collect();
    format!("{}...", truncated.trim_end())
}

fn unique_terms(terms: Vec<String>, limit: usize) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for term in terms {
        if seen.insert(term.clone()) {
            out.push(term);
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

fn contains_whole_phrase(haystack: &str, needle: &str) -> bool {
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let end = abs + needle.len();
        let before_ok = haystack[..abs]
            .chars()
            .next_back()
            .map_or(true, |c| !c.is_alphanumeric());
        let after_ok = haystack[end..]
            .chars()
            .next()
            .map_or(true, |c| !c.is_alphanumeric());
        if before_ok && after_ok {
            return true;
        }
        start = abs + needle.len();
    }
    false
}

fn extract_entities(text: &str) -> Vec<String> {
    let skip_words = [
        "I", "The", "This", "That", "These", "Those", "What", "When", "Where", "Why", "How", "Who",
        "And", "But", "Or", "If", "My", "Your", "Our", "Their", "Yes", "No", "Hey", "Hello", "Hi",
        "Please", "Remember", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
        "Sunday",
    ];
    let mut seen = HashSet::new();
    let mut out = Vec::new();

    for sentence in text.split(['.', '!', '?', '\n']) {
        let words: Vec<&str> = sentence.split_whitespace().collect();
        for (idx, raw) in words.iter().enumerate() {
            let cleaned = raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_');
            if cleaned.len() < 2 {
                continue;
            }
            let first = cleaned.chars().next().unwrap_or('a');
            let is_acronym = cleaned.len() >= 2
                && cleaned.len() <= 8
                && cleaned
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            let is_mid_cap = idx > 0 && first.is_ascii_uppercase();
            if (is_acronym || is_mid_cap) && !skip_words.contains(&cleaned) {
                let lower = cleaned.to_lowercase();
                if seen.insert(lower) {
                    out.push(cleaned.to_string());
                    if out.len() >= 8 {
                        return out;
                    }
                }
            }
        }
    }

    out
}

fn clean_clause_tail(s: &str) -> &str {
    let mut end = s.len();
    let lower = s.to_ascii_lowercase();
    for sep in [
        " and i ", ", i ", " but i ", "; i ", " and my ", ", my ", " then i ", ", then ",
    ] {
        if let Some(pos) = lower.find(sep) {
            end = end.min(pos);
        }
    }
    s[..end]
        .trim()
        .trim_matches(|c: char| matches!(c, '.' | '!' | ',' | ';' | ':' | '"' | '\'' | '*'))
}

fn strip_leading_article(s: &str) -> &str {
    let lower = s.to_ascii_lowercase();
    for art in ["the ", "an ", "a ", "my ", "some "] {
        if lower.starts_with(art) {
            let rest = s[art.len()..].trim();
            if !rest.is_empty() {
                return rest;
            }
        }
    }
    s
}

fn canonical_label_key(kind: NodeKind, label: &str) -> String {
    let trimmed = label.trim();
    if kind == NodeKind::Entity {
        strip_leading_article(trimmed).to_lowercase()
    } else {
        trimmed.to_lowercase()
    }
}

fn find_prefix_ci<'a>(sentence: &'a str, prefix: &str) -> Option<&'a str> {
    let trimmed = sentence.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(pos) = lower.find(prefix) {
        let before_ok = lower[..pos]
            .chars()
            .next_back()
            .map_or(true, |c| !c.is_alphanumeric());
        if before_ok {
            return Some(&trimmed[pos + prefix.len()..]);
        }
    }
    None
}

fn extract_personal_facts(text: &str) -> Vec<ExtractedFact> {
    let mut facts = Vec::new();
    let mut seen_facts = HashSet::new();

    let mut push_fact =
        |fact: String, tags: Vec<&str>, entity: Option<String>, entity_tag: &'static str| {
            let key = fact.to_lowercase();
            if !fact.trim().is_empty() && seen_facts.insert(key) {
                facts.push(ExtractedFact {
                    fact,
                    tags: tags.into_iter().map(String::from).collect(),
                    entity,
                    entity_tag,
                });
            }
        };

    for raw_chunk in text.split_inclusive(['.', '!', '?', '\n']) {
        let trimmed = raw_chunk.trim().trim_matches('*').trim();
        if trimmed.is_empty() || trimmed.ends_with('?') {
            continue;
        }
        let sentence = trimmed
            .trim_end_matches(['.', '!', '\n', '*'])
            .trim_start_matches('*')
            .trim();
        if sentence.is_empty() {
            continue;
        }

        // Identity patterns.
        for prefix in ["my name is ", "i'm called ", "i am called ", "call me "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let name = clean_clause_tail(rest);
                if !name.is_empty() && name.split_whitespace().count() <= 4 {
                    push_fact(
                        format!("User's name is {name}"),
                        vec!["user-memory", "identity"],
                        Some(name.to_string()),
                        "identity",
                    );
                }
            }
        }

        // RP character class / role patterns.
        for (prefix, article) in [
            ("i am a ", "a"),
            ("i'm a ", "a"),
            ("i am an ", "an"),
            ("i'm an ", "an"),
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let role = clean_clause_tail(rest);
                let lower_role = role.to_ascii_lowercase();
                let is_filler = ["little ", "bit ", "lot ", "very ", "tiny "]
                    .iter()
                    .any(|p| lower_role.starts_with(p));
                if !role.is_empty() && !is_filler && role.split_whitespace().count() <= 6 {
                    push_fact(
                        format!("User is {article} {role}"),
                        vec!["user-memory", "character", "rp"],
                        None,
                        "character",
                    );
                }
            }
        }

        // RP inventory / item patterns.
        for prefix in [
            "i am carrying ",
            "i'm carrying ",
            "i carry ",
            "i picked up ",
            "i pick up ",
            "i take ",
            "i grab ",
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let item = clean_clause_tail(rest);
                if !item.is_empty() && item.split_whitespace().count() <= 8 {
                    let entity = strip_leading_article(item).to_string();
                    push_fact(
                        format!("User carries {item}"),
                        vec!["user-memory", "inventory", "rp"],
                        Some(entity),
                        "inventory",
                    );
                }
            }
        }

        // RP location / navigation patterns.
        for prefix in [
            "i walk into ",
            "i travel to ",
            "i head to ",
            "i walk to ",
            "i went to ",
            "i go to ",
            "i entered ",
            "i enter ",
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let place = clean_clause_tail(rest);
                if !place.is_empty() && place.split_whitespace().count() <= 8 {
                    let entity = strip_leading_article(place).to_string();
                    push_fact(
                        format!("User visited {place}"),
                        vec!["user-memory", "location", "rp"],
                        Some(entity),
                        "location",
                    );
                }
            }
        }

        // RP NPC encounter patterns.
        for prefix in [
            "i speak with ",
            "i speak to ",
            "i talk to ",
            "i met ",
            "i meet ",
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let npc = clean_clause_tail(rest);
                if !npc.is_empty() && npc.split_whitespace().count() <= 6 {
                    let entity = strip_leading_article(npc).to_string();
                    push_fact(
                        format!("User met {npc}"),
                        vec!["user-memory", "npc", "rp"],
                        Some(entity),
                        "npc",
                    );
                }
            }
        }

        // Preference patterns.
        for (prefix, verb) in [
            ("i like ", "likes"),
            ("i love ", "loves"),
            ("i prefer ", "prefers"),
            ("i enjoy ", "enjoys"),
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let obj = clean_clause_tail(rest);
                if !obj.is_empty() {
                    push_fact(
                        format!("User {verb} {obj}"),
                        vec!["user-memory", "preference"],
                        None,
                        "preference",
                    );
                }
            }
        }

        if let Some(rest) = find_prefix_ci(sentence, "my favorite ") {
            let tail = clean_clause_tail(rest);
            let lower_tail = tail.to_ascii_lowercase();
            if let Some(is_pos) = lower_tail.find(" is ") {
                let slot = tail[..is_pos].trim();
                let value = tail[is_pos + 4..].trim();
                if !slot.is_empty() && !value.is_empty() {
                    push_fact(
                        format!("User's favorite {slot} is {value}"),
                        vec!["user-memory", "preference"],
                        None,
                        "preference",
                    );
                }
            }
        }

        if let Some(rest) = find_prefix_ci(sentence, "i live in ") {
            let place = clean_clause_tail(rest);
            if !place.is_empty() {
                push_fact(
                    format!("User lives in {place}"),
                    vec!["user-memory", "profile"],
                    Some(place.to_string()),
                    "profile",
                );
            }
        }

        if let Some(rest) = find_prefix_ci(sentence, "i work as ") {
            let role = clean_clause_tail(rest);
            if !role.is_empty() {
                push_fact(
                    format!("User works as {role}"),
                    vec!["user-memory", "profile"],
                    None,
                    "profile",
                );
            }
        }

        // Explicit remember directives.
        let lower = sentence.to_ascii_lowercase();
        let explicit_body = lower
            .strip_prefix("please remember that ")
            .map(|_| &sentence["please remember that ".len()..])
            .or_else(|| {
                lower
                    .strip_prefix("remember that ")
                    .map(|_| &sentence["remember that ".len()..])
            })
            .or_else(|| {
                lower
                    .strip_prefix("please remember ")
                    .map(|_| &sentence["please remember ".len()..])
            })
            .or_else(|| {
                lower
                    .strip_prefix("remember ")
                    .map(|_| &sentence["remember ".len()..])
            });

        if let Some(body) = explicit_body {
            let clean_body = body
                .trim()
                .trim_matches(|c: char| matches!(c, '.' | '!' | ':' | '"' | '\'' | '*'));
            if !clean_body.is_empty() {
                push_fact(
                    clean_body.to_string(),
                    vec!["user-memory", "explicit"],
                    None,
                    "explicit",
                );
            }
        }
    }

    facts
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn unique_temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir()
            .join(format!("graph_chat_rs_test_{}_{}", std::process::id(), nanos))
            .join(name)
    }

    #[test]
    fn enum_parse_and_display_round_trip() {
        for kind in [
            NodeKind::Concept,
            NodeKind::Fact,
            NodeKind::Turn,
            NodeKind::Entity,
            NodeKind::Topic,
        ] {
            assert_eq!(NodeKind::parse(kind.as_str()), Some(kind));
            assert_eq!(NodeKind::parse(&kind.to_string().to_uppercase()), Some(kind));
        }
        assert_eq!(NodeKind::parse("unknown"), None);

        for kind in [
            EdgeKind::RelatedTo,
            EdgeKind::Mentions,
            EdgeKind::FollowedBy,
            EdgeKind::DerivedFrom,
            EdgeKind::Supports,
            EdgeKind::PartOf,
        ] {
            assert_eq!(EdgeKind::parse(kind.as_str()), Some(kind));
            assert_eq!(EdgeKind::parse(&kind.to_string().to_uppercase()), Some(kind));
        }
        assert_eq!(EdgeKind::parse("missing"), None);
    }

    #[test]
    fn node_dedup_and_reinforcement() {
        let mut g = KnowledgeGraph::new();
        let c1 = g.add_node(NodeKind::Concept, "Rust", "Systems language", 1.0, vec!["lang".into()]);
        let w1 = g.get_node(c1).unwrap().weight;
        let c2 = g.add_node(NodeKind::Concept, "rust", "", 1.0, vec!["systems".into()]);
        assert_eq!(c1, c2);
        let node = g.get_node(c1).unwrap();
        assert!(node.weight > w1);
        assert_eq!(node.access_count, 2);
        assert_eq!(node.content, "Systems language");
        assert!(node.tags.contains(&"lang".to_string()));
        assert!(node.tags.contains(&"systems".to_string()));

        let f1 = g.add_node(NodeKind::Fact, "f1", "Rust has ownership.", 1.0, vec![]);
        let f2 = g.add_node(NodeKind::Fact, "f2", "rust has ownership.", 1.0, vec![]);
        assert_eq!(f1, f2);

        let t1 = g.add_node(NodeKind::Turn, "turn:user", "hello", 1.0, vec![]);
        let t2 = g.add_node(NodeKind::Turn, "turn:user", "hello", 1.0, vec![]);
        assert_ne!(t1, t2);
    }

    #[test]
    fn edge_reinforcement_and_neighbors() {
        let mut g = KnowledgeGraph::new();
        let a = g.add_node(NodeKind::Concept, "Rust", "Rust", 1.0, vec![]);
        let b = g.add_node(NodeKind::Concept, "Cargo", "Cargo", 1.0, vec![]);

        g.add_edge(a, b, EdgeKind::RelatedTo, 1.0);
        let initial_w = g.neighbors(a)[0].0.weight;
        assert_eq!(g.neighbors(a)[0].0.reinforcement, 1);

        g.add_edge(a, b, EdgeKind::RelatedTo, 1.0);
        let nbrs = g.neighbors(a);
        assert_eq!(nbrs.len(), 1);
        assert!(nbrs[0].0.weight > initial_w);
        assert_eq!(nbrs[0].0.reinforcement, 2);
        assert_eq!(nbrs[0].1.id, b);
    }

    #[test]
    fn record_turn_auto_extracts_personal_facts() {
        let mut g = KnowledgeGraph::new();
        let t1 = g.record_turn(
            "user",
            "Hi! My name is Alex and I like Rust. I prefer dark mode. Remember that my dog is named Pixel.",
            None,
        );
        let t2 = g.record_turn("assistant", "Nice to meet you, Alex!", Some(t1));

        assert!(g
            .neighbors(t1)
            .iter()
            .any(|(e, n)| e.kind == EdgeKind::FollowedBy && n.id == t2));

        let facts: Vec<&str> = g
            .nodes
            .values()
            .filter(|n| n.kind == NodeKind::Fact)
            .map(|n| n.content.as_str())
            .collect();

        assert!(facts.iter().any(|f| f.contains("User's name is Alex")));
        assert!(facts.iter().any(|f| f.contains("User likes Rust")));
        assert!(facts.iter().any(|f| f.contains("User prefers dark mode")));
        assert!(facts.iter().any(|f| f.contains("my dog is named Pixel")));
        assert!(g.find_by_label("Alex").is_some());

        // Questions should not create false personal facts.
        let before = g.stats().fact_count;
        g.record_turn("user", "Do you remember my name?", Some(t2));
        assert_eq!(g.stats().fact_count, before);
    }

    #[test]
    fn spreading_activation_multi_hop_and_cycle_safe() {
        let mut g = KnowledgeGraph::new();
        let a = g.add_node(NodeKind::Concept, "alpha", "alpha", 1.0, vec![]);
        let b = g.add_node(NodeKind::Concept, "beta", "beta", 1.0, vec![]);
        let c = g.add_node(NodeKind::Concept, "gamma", "gamma", 1.0, vec![]);
        let d = g.add_node(NodeKind::Concept, "delta", "delta", 1.0, vec![]);

        g.add_edge(a, b, EdgeKind::RelatedTo, 1.0);
        g.add_edge(b, c, EdgeKind::RelatedTo, 1.0);
        g.add_edge(c, a, EdgeKind::RelatedTo, 1.0); // cycle
        g.add_edge(d, b, EdgeKind::Supports, 1.0); // incoming edge to b

        let res = g.spreading_activation(&[a], 2, 0.6, 10);
        assert_eq!(res[0].node_id, a);
        assert_eq!(res[0].hops, 0);

        let score_b = res.iter().find(|r| r.node_id == b).unwrap();
        let score_d = res.iter().find(|r| r.node_id == d).unwrap();
        assert_eq!(score_b.hops, 1);
        assert_eq!(score_d.hops, 2);
        assert!(score_b.score > score_d.score);
        // Verify reverse traversal propagated from b back to d.
        assert!(score_d.score > 0.0);
    }

    #[test]
    fn retrieve_relevant_and_decay() {
        let mut g = KnowledgeGraph::new();
        let f_rust = g.record_fact(
            "Rust enforces memory safety via ownership and borrowing.",
            vec!["rust".into()],
        );
        let f_space = g.record_fact(
            "Mars is the fourth planet from the Sun.",
            vec!["space".into()],
        );

        let hits = g.retrieve_relevant("how does rust memory safety work", 2, 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].1.id, f_rust);
        assert!(!hits.iter().any(|(_, n, _)| n.id == f_space));

        let before = g.get_node(f_rust).unwrap().weight;
        g.apply_decay(0.5, 0.2);
        let after = g.get_node(f_rust).unwrap().weight;
        assert!(after < before);
        assert!(after >= 0.2);

        g.apply_decay(0.01, 0.2);
        assert!((g.get_node(f_rust).unwrap().weight - 0.2).abs() < 1e-9);
    }

    #[test]
    fn save_and_load_round_trip_handles_special_chars() {
        let mut g = KnowledgeGraph::new();
        let n1 = g.add_node(
            NodeKind::Fact,
            "line1\nline2\t\"tab\"\\slash",
            "Content with\nnewlines,\ttabs, and \\backslashes\\.",
            2.25,
            vec!["tag\twith\ttab".into(), "tag\\slash".into(), "a,b".into()],
        );
        let n2 = g.add_node(NodeKind::Topic, "rust", "Rust topic", 1.5, vec!["core".into()]);
        g.add_edge(n1, n2, EdgeKind::PartOf, 1.75);
        g.add_edge(n1, n2, EdgeKind::PartOf, 1.0); // reinforcement == 2

        let path = unique_temp_path("nested/graph.db");
        g.save_to_file(&path).expect("save should succeed");

        let loaded = KnowledgeGraph::load_from_file(&path).expect("load should succeed");
        assert_eq!(loaded.stats(), g.stats());

        let orig = g.get_node(n1).unwrap();
        let rest = loaded.get_node(n1).unwrap();
        assert_eq!(rest.label, orig.label);
        assert_eq!(rest.content, orig.content);
        assert_eq!(rest.tags, orig.tags);
        assert!((rest.weight - orig.weight).abs() < 1e-9);
        assert_eq!(rest.access_count, orig.access_count);

        let nbrs = loaded.neighbors(n1);
        assert_eq!(nbrs.len(), 1);
        assert_eq!(nbrs[0].0.kind, EdgeKind::PartOf);
        assert_eq!(nbrs[0].0.reinforcement, 2);
        assert_eq!(nbrs[0].1.id, n2);

        // Next inserted node must get a fresh non-colliding ID.
        let n3 = loaded.clone().add_node(NodeKind::Turn, "turn:user", "hi", 1.0, vec![]);
        assert!(n3 > n2);

        if let Some(dir) = path.parent().and_then(|p| p.parent()) {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn format_summary_includes_stats_and_nodes() {
        let mut g = KnowledgeGraph::new();
        g.record_fact("Spreading activation retrieves related facts.", vec!["memory".into()]);
        let summary = g.format_summary(3);
        assert!(summary.contains("Graph Memory:"));
        assert!(summary.contains("facts"));
        assert!(summary.contains("Spreading activation"));
    }

    #[test]
    fn record_turn_auto_extracts_rp_facts() {
        let mut g = KnowledgeGraph::new();
        let t1 = g.record_turn(
            "user",
            "My name is Lyra. I am a ranger. I carry a brass compass. *I pick up the silver lantern.* I enter the Whispering Woods. I meet Captain Vael.",
            None,
        );

        let supported_facts: Vec<&str> = g
            .neighbors(t1)
            .into_iter()
            .filter(|(e, n)| e.kind == EdgeKind::Supports && n.kind == NodeKind::Fact)
            .map(|(_, n)| n.content.as_str())
            .collect();

        assert!(supported_facts.iter().any(|f| f.contains("User's name is Lyra")));
        assert!(supported_facts.iter().any(|f| f.contains("User is a ranger")));
        assert!(supported_facts.iter().any(|f| f.contains("User carries a brass compass")));
        assert!(supported_facts.iter().any(|f| f.contains("User carries the silver lantern")));
        assert!(supported_facts.iter().any(|f| f.contains("User visited the Whispering Woods")));
        assert!(supported_facts.iter().any(|f| f.contains("User met Captain Vael")));

        assert_eq!(g.find_by_label("Lyra").map(|n| n.kind), Some(NodeKind::Entity));
        assert_eq!(g.find_by_label("brass compass").map(|n| n.kind), Some(NodeKind::Entity));
        assert_eq!(g.find_by_label("silver lantern").map(|n| n.kind), Some(NodeKind::Entity));
        assert_eq!(g.find_by_label("Whispering Woods").map(|n| n.kind), Some(NodeKind::Entity));
        assert_eq!(g.find_by_label("Captain Vael").map(|n| n.kind), Some(NodeKind::Entity));

        let lantern_hits = g.retrieve_relevant("silver lantern", 2, 5);
        assert!(lantern_hits
            .iter()
            .any(|(_, n, _)| n.kind == NodeKind::Fact && n.content.contains("silver lantern")));

        let carry_hits = g.retrieve_relevant("what do I carry", 2, 10);
        assert!(carry_hits
            .iter()
            .any(|(_, n, _)| n.kind == NodeKind::Fact && n.content.contains("User carries")));
    }
}
