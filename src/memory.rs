//! Persistent graph-based memory with spreading activation and lossless TSV I/O.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tokenizer;

const FILE_HEADER: &str = "GRAPH_CHAT_MEMORY\t1";
const FILE_HEADER_V2: &str = "GRAPH_CHAT_MEMORY\t2\tCOMPACT";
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
    LocatedIn,
    Carries,
    AlliedWith,
    HostileTo,
    QuestFor,
    Knows,
    IsA,
    Prefers,
    Contradicts,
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
            EdgeKind::LocatedIn => "located_in",
            EdgeKind::Carries => "carries",
            EdgeKind::AlliedWith => "allied_with",
            EdgeKind::HostileTo => "hostile_to",
            EdgeKind::QuestFor => "quest_for",
            EdgeKind::Knows => "knows",
            EdgeKind::IsA => "is_a",
            EdgeKind::Prefers => "prefers",
            EdgeKind::Contradicts => "contradicts",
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
            "located_in" | "locatedin" => Some(EdgeKind::LocatedIn),
            "carries" => Some(EdgeKind::Carries),
            "allied_with" | "alliedwith" => Some(EdgeKind::AlliedWith),
            "hostile_to" | "hostileto" => Some(EdgeKind::HostileTo),
            "quest_for" | "questfor" => Some(EdgeKind::QuestFor),
            "knows" => Some(EdgeKind::Knows),
            "is_a" | "isa" => Some(EdgeKind::IsA),
            "prefers" => Some(EdgeKind::Prefers),
            "contradicts" => Some(EdgeKind::Contradicts),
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
    pub path: Vec<u64>,
}

/// A canon contradiction detected between a newer claim and an older graph edge/fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContradictionReport {
    pub newer_id: u64,
    pub older_id: u64,
    pub reason: String,
    pub resolved_by: &'static str,
}

/// Report returned by graph consolidation or stale-node pruning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaintenanceReport {
    pub removed_nodes: usize,
    pub merged_facts: usize,
    pub removed_edges: usize,
}

/// Summary of a detected world-graph community / region cluster.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommunitySummary {
    pub id: usize,
    pub title: String,
    pub node_count: usize,
    pub key_entities: Vec<String>,
    pub sample_fact: Option<String>,
}

/// Structured RP relation extracted from natural-language dialogue or lore text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedRelation {
    pub subject: String,
    pub subject_kind: NodeKind,
    pub relation: EdgeKind,
    pub object: String,
    pub object_kind: NodeKind,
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

        for rel in extract_rp_relations(clean) {
            self.apply_relation(&rel, Some(fact_id));
        }

        fact_id
    }

    /// Records a conversational turn, linking sequential flow, extracted concepts
    /// and entities, typed RP relations, and auto-extracted personal facts.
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

            // Directly extract typed RP relations (trust/hostility, location, quest, drop, etc.).
            for rel in extract_rp_relations(clean_text) {
                self.apply_relation(&rel, Some(turn_id));
            }
            for dropped in extract_dropped_items(clean_text) {
                self.mark_item_dropped(&dropped, Some(turn_id));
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
        let mut parent_map: HashMap<u64, u64> = HashMap::new();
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
            let mut next_via: HashMap<u64, (f64, EdgeKind, u64)> = HashMap::new();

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
                        Some((best_d, best_kind, best_parent)) if delta > *best_d => {
                            *best_d = delta;
                            *best_kind = edge.kind;
                            *best_parent = node_id;
                        }
                        None => {
                            next_via.insert(target, (delta, edge.kind, node_id));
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
                        Some((best_d, best_kind, best_parent)) if delta > *best_d => {
                            *best_d = delta;
                            *best_kind = edge.kind;
                            *best_parent = node_id;
                        }
                        None => {
                            next_via.insert(target, (delta, edge.kind, node_id));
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
                if let Some(&(_d, kind, parent)) = next_via.get(&nid) {
                    via_map.insert(nid, Some(kind));
                    parent_map.insert(nid, parent);
                }
                next_layer.push(nid);
            }
            next_layer.sort_unstable();
            current_layer = next_layer;
        }

        let mut results: Vec<ActivatedNode> = scores
            .into_iter()
            .map(|(node_id, score)| {
                let mut path = vec![node_id];
                let mut cursor = node_id;
                let mut guard = 0usize;
                while let Some(&p) = parent_map.get(&cursor) {
                    path.push(p);
                    cursor = p;
                    guard += 1;
                    if guard > max_hops + 2 {
                        break;
                    }
                }
                path.reverse();
                ActivatedNode {
                    node_id,
                    score,
                    hops: hops_map.get(&node_id).copied().unwrap_or(0),
                    via_edge: via_map.get(&node_id).copied().flatten(),
                    path,
                }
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

    /// Formats a node-ID path into a human-readable `"A --edge--> B --edge--> C"` explanation.
    pub fn explain_path(&self, path: &[u64]) -> String {
        if path.is_empty() {
            return String::new();
        }
        let mut parts = Vec::new();
        for (i, &nid) in path.iter().enumerate() {
            let label = self
                .nodes
                .get(&nid)
                .map(|n| truncate_chars(&n.label.replace('\n', " "), 28))
                .unwrap_or_else(|| format!("#{nid}"));
            if i == 0 {
                parts.push(label);
            } else {
                let prev = path[i - 1];
                let edge_label = self
                    .edges
                    .iter()
                    .find(|e| e.from == prev && e.to == nid)
                    .map(|e| e.kind.as_str())
                    .or_else(|| {
                        self.edges
                            .iter()
                            .find(|e| e.from == nid && e.to == prev)
                            .map(|e| e.kind.as_str())
                    })
                    .unwrap_or("linked_to");
                parts.push(format!("--{edge_label}--> {label}"));
            }
        }
        parts.join(" ")
    }

    /// Retrieves relevant nodes using cosine TF similarity, label match boosts,
    /// and multi-hop spreading activation from the top seed matches.
    pub fn retrieve_relevant(
        &self,
        query: &str,
        max_hops: usize,
        top_k: usize,
    ) -> Vec<(f64, &Node, usize)> {
        self.retrieve_relevant_with_paths(query, max_hops, top_k)
            .into_iter()
            .map(|(score, node, hops, _path)| (score, node, hops))
            .collect()
    }

    /// Retrieves relevant nodes together with their spreading-activation node-ID paths.
    pub fn retrieve_relevant_with_paths(
        &self,
        query: &str,
        max_hops: usize,
        top_k: usize,
    ) -> Vec<(f64, &Node, usize, Vec<u64>)> {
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
                NodeKind::Fact => {
                    if node.tags.iter().any(|t| t == "superseded") {
                        0.60
                    } else if node.tags.iter().any(|t| t == "user-memory") {
                        1.35
                    } else {
                        1.25
                    }
                }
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

        let mut results: Vec<(f64, &Node, usize, Vec<u64>)> = activated
            .into_iter()
            .filter_map(|act| {
                let node = self.nodes.get(&act.node_id)?;
                let base_score = if let Some(&seed_score) = seed_score_map.get(&act.node_id) {
                    0.65 * seed_score + 0.35 * act.score * max_seed_score
                } else {
                    act.score * max_seed_score
                };
                let fact_bonus = if node.kind == NodeKind::Fact {
                    if node.tags.iter().any(|t| t == "superseded") {
                        0.65
                    } else if node.tags.iter().any(|t| t == "user-memory") {
                        1.35
                    } else {
                        1.10
                    }
                } else {
                    1.0
                };
                let weight_factor = 0.85 + 0.15 * node.weight.clamp(0.1, 5.0).sqrt();
                Some((base_score * weight_factor * fact_bonus, node, act.hops, act.path))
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

    /// Iterates over all nodes currently stored in the graph.
    pub fn iter_nodes(&self) -> impl Iterator<Item = &Node> {
        self.nodes.values()
    }

    /// Saves the graph in compact checksummed v2 format (`GRAPH_CHAT_MEMORY\t2\tCOMPACT`
    /// with trailing FNV-1a 64-bit `CHECKSUM`), creating parent directories when needed.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut payload = String::with_capacity(32768);
        payload.push_str(FILE_HEADER_V2);
        payload.push('\n');
        payload.push_str(&format!("M\t{}\n", self.next_id.max(1)));

        let mut nodes: Vec<&Node> = self.nodes.values().collect();
        nodes.sort_by_key(|n| n.id);
        for node in nodes {
            let kcode = node_kind_code(node.kind);
            let content_enc = if node.content == node.label {
                "=".to_string()
            } else {
                escape_field(&node.content)
            };
            let tags_enc: Vec<String> = node
                .tags
                .iter()
                .map(|t| escape_field(t).replace(',', "\\c"))
                .collect();
            payload.push_str(&format!(
                "n\t{}\t{}\t{}\t{}\t{:.2}\t{}\t{}\t{}\n",
                node.id,
                kcode,
                escape_field(&node.label),
                content_enc,
                node.weight,
                node.access_count,
                node.timestamp,
                tags_enc.join(",")
            ));
        }

        let mut edges: Vec<&Edge> = self.edges.iter().collect();
        edges.sort_by(|a, b| {
            a.from
                .cmp(&b.from)
                .then_with(|| a.to.cmp(&b.to))
                .then_with(|| a.kind.as_str().cmp(b.kind.as_str()))
        });
        for edge in edges {
            let ecode = edge_kind_code(edge.kind);
            if edge.reinforcement == 1 {
                payload.push_str(&format!(
                    "e\t{}\t{}\t{}\t{:.2}\n",
                    edge.from, edge.to, ecode, edge.weight
                ));
            } else {
                payload.push_str(&format!(
                    "e\t{}\t{}\t{}\t{:.2}\t{}\n",
                    edge.from, edge.to, ecode, edge.weight, edge.reinforcement
                ));
            }
        }

        let checksum = crate::model::fnv1a64(payload.as_bytes());
        let file = File::create(path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(payload.as_bytes())?;
        writeln!(writer, "CHECKSUM\t{:016x}", checksum)?;
        writer.flush()
    }

    /// Loads a graph previously written with [`KnowledgeGraph::save_to_file`],
    /// supporting both v2 compact checksummed and legacy v1 formats.
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let (body, expected_checksum) = crate::model::split_and_extract_checksum(&raw)?;
        if let Some(expected) = expected_checksum {
            let actual = crate::model::fnv1a64(body.as_bytes());
            if actual != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "graph checksum mismatch (expected {:016x}, got {:016x})",
                        expected, actual
                    ),
                ));
            }
        }

        let mut lines = body.lines();
        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty graph file"))?;
        let is_v2 = if header == FILE_HEADER_V2 {
            if expected_checksum.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing CHECKSUM footer in v2 graph file",
                ));
            }
            true
        } else if header == FILE_HEADER {
            false
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected graph file header: {header}"),
            ));
        };

        let mut graph = Self::new();
        let mut max_seen_id = 0u64;

        for (line_idx, line) in lines.enumerate() {
            if line.is_empty() {
                continue;
            }
            let fields: Vec<&str> = line.split('\t').collect();
            let line_no = line_idx + 2;

            match fields[0] {
                "META" | "M" => {
                    if fields.len() != 2 {
                        return Err(invalid_data(line_no, "invalid META field count"));
                    }
                    let parsed_next: u64 = fields[1]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid META next_id"))?;
                    graph.next_id = graph.next_id.max(parsed_next);
                }
                "N" if !is_v2 => {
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
                    graph.insert_loaded_node(Node {
                        id,
                        kind,
                        label,
                        content,
                        weight,
                        access_count,
                        timestamp,
                        tags,
                    });
                }
                "n" if is_v2 => {
                    if fields.len() != 9 {
                        return Err(invalid_data(line_no, "invalid compact node field count"));
                    }
                    let id: u64 = fields[1]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node id"))?;
                    let kind = parse_node_kind_code(fields[2])
                        .ok_or_else(|| invalid_data(line_no, "invalid node kind code"))?;
                    let label = unescape_field(fields[3])
                        .map_err(|e| invalid_data(line_no, &format!("bad node label: {e}")))?;
                    let content = if fields[4] == "=" {
                        label.clone()
                    } else {
                        unescape_field(fields[4])
                            .map_err(|e| invalid_data(line_no, &format!("bad node content: {e}")))?
                    };
                    let weight: f64 = fields[5]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node weight"))?;
                    let access_count: u64 = fields[6]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node access_count"))?;
                    let timestamp: u64 = fields[7]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid node timestamp"))?;
                    let mut tags = Vec::new();
                    if !fields[8].is_empty() {
                        for raw_tag in fields[8].split(',') {
                            let tag = unescape_field(&raw_tag.replace("\\c", ","))
                                .map_err(|e| invalid_data(line_no, &format!("bad tag: {e}")))?;
                            tags.push(tag);
                        }
                    }

                    max_seen_id = max_seen_id.max(id);
                    graph.insert_loaded_node(Node {
                        id,
                        kind,
                        label,
                        content,
                        weight,
                        access_count,
                        timestamp,
                        tags,
                    });
                }
                "E" if !is_v2 => {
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
                    graph.insert_loaded_edge(Edge {
                        from,
                        to,
                        kind,
                        weight,
                        reinforcement,
                    });
                }
                "e" if is_v2 => {
                    if fields.len() != 5 && fields.len() != 6 {
                        return Err(invalid_data(line_no, "invalid compact edge field count"));
                    }
                    let from: u64 = fields[1]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge from"))?;
                    let to: u64 = fields[2]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge to"))?;
                    let kind = parse_edge_kind_code(fields[3])
                        .ok_or_else(|| invalid_data(line_no, "invalid edge kind code"))?;
                    let weight: f64 = fields[4]
                        .parse()
                        .map_err(|_| invalid_data(line_no, "invalid edge weight"))?;
                    let reinforcement: u64 = if fields.len() == 6 {
                        fields[5]
                            .parse()
                            .map_err(|_| invalid_data(line_no, "invalid edge reinforcement"))?
                    } else {
                        1
                    };
                    graph.insert_loaded_edge(Edge {
                        from,
                        to,
                        kind,
                        weight,
                        reinforcement,
                    });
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

    fn insert_loaded_node(&mut self, node: Node) {
        match node.kind {
            NodeKind::Concept | NodeKind::Entity | NodeKind::Topic => {
                self.label_index
                    .insert((node.kind, canonical_label_key(node.kind, &node.label)), node.id);
            }
            NodeKind::Fact => {
                self.fact_index.insert(node.content.to_lowercase(), node.id);
            }
            NodeKind::Turn => {}
        }
        self.nodes.insert(node.id, node);
    }

    fn insert_loaded_edge(&mut self, edge: Edge) {
        let idx = self.edges.len();
        let key = (edge.from, edge.to, edge.kind);
        self.outgoing.entry(edge.from).or_default().push(idx);
        self.incoming.entry(edge.to).or_default().push(idx);
        self.edges.push(edge);
        self.edge_index.insert(key, idx);
    }

    /// Returns a read-only view of all directed edges in the graph.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Pins a node so [`KnowledgeGraph::prune_stale`] never removes it.
    pub fn pin_node(&mut self, id: u64) -> bool {
        if let Some(node) = self.nodes.get_mut(&id) {
            Self::merge_tags(&mut node.tags, vec!["pinned".to_string()]);
            true
        } else {
            false
        }
    }

    /// Applies a structured RP relation as a typed edge, detecting and resolving
    /// canon contradictions in favor of the most recent claim.
    pub fn apply_relation(
        &mut self,
        rel: &ExtractedRelation,
        source_id: Option<u64>,
    ) -> Vec<ContradictionReport> {
        let mut reports = Vec::new();
        let subj_clean = rel.subject.trim();
        let obj_clean = rel.object.trim();
        if subj_clean.is_empty() || obj_clean.is_empty() {
            return reports;
        }

        let subj_tags = if subj_clean.eq_ignore_ascii_case("player") {
            vec!["player".to_string(), "pinned".to_string()]
        } else {
            Vec::new()
        };
        let mut obj_tags = Vec::new();
        match rel.relation {
            EdgeKind::LocatedIn => obj_tags.push("location".to_string()),
            EdgeKind::Carries => obj_tags.push("item".to_string()),
            EdgeKind::QuestFor => {
                obj_tags.push("quest".to_string());
                obj_tags.push("active-quest".to_string());
            }
            EdgeKind::AlliedWith | EdgeKind::HostileTo | EdgeKind::Knows => {
                if !obj_clean.eq_ignore_ascii_case("player") {
                    obj_tags.push("npc".to_string());
                }
            }
            _ => {}
        }

        let subj_id = self.add_node(rel.subject_kind, subj_clean, subj_clean, 1.3, subj_tags);
        let obj_id = self.add_node(rel.object_kind, obj_clean, obj_clean, 1.3, obj_tags);
        if subj_id == obj_id {
            return reports;
        }

        // Handle conflicting NPC disposition: AlliedWith vs HostileTo.
        let opposite = match rel.relation {
            EdgeKind::AlliedWith => Some(EdgeKind::HostileTo),
            EdgeKind::HostileTo => Some(EdgeKind::AlliedWith),
            _ => None,
        };
        if let Some(opp_kind) = opposite {
            let mut removed_opp = false;
            let mut obsolete_indices = Vec::new();
            for (idx, e) in self.edges.iter().enumerate() {
                if e.kind == opp_kind
                    && ((e.from == subj_id && e.to == obj_id)
                        || (e.from == obj_id && e.to == subj_id))
                {
                    obsolete_indices.push(idx);
                    removed_opp = true;
                }
            }
            if removed_opp {
                let newer_marker = source_id.unwrap_or(subj_id);
                let older_marker = obj_id;
                let reason = format!(
                    "{subj_clean} {} {obj_clean} supersedes prior {}",
                    rel.relation, opp_kind
                );
                // Remove obsolete opposing edge and record a Contradicts link on the marker nodes.
                let opp_set: HashSet<usize> = obsolete_indices.into_iter().collect();
                self.edges = self
                    .edges
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !opp_set.contains(i))
                    .map(|(_, e)| e.clone())
                    .collect();
                self.rebuild_indexes();

                self.add_edge(newer_marker, older_marker, EdgeKind::Contradicts, 1.2);
                reports.push(ContradictionReport {
                    newer_id: newer_marker,
                    older_id: older_marker,
                    reason,
                    resolved_by: "recency",
                });
            }
        }

        // Exclusive single-location tracking: moving to a new place supersedes prior LocatedIn.
        if rel.relation == EdgeKind::LocatedIn {
            let mut old_targets: Vec<(usize, u64, String)> = Vec::new();
            for (idx, e) in self.edges.iter().enumerate() {
                if e.from == subj_id && e.kind == EdgeKind::LocatedIn && e.to != obj_id {
                    let old_label = self
                        .nodes
                        .get(&e.to)
                        .map(|n| n.label.clone())
                        .unwrap_or_default();
                    old_targets.push((idx, e.to, old_label));
                }
            }
            if !old_targets.is_empty() {
                let drop_set: HashSet<usize> = old_targets.iter().map(|(i, _, _)| *i).collect();
                self.edges = self
                    .edges
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| !drop_set.contains(i))
                    .map(|(_, e)| e.clone())
                    .collect();
                self.rebuild_indexes();

                for (_, old_loc_id, old_loc_label) in old_targets {
                    // Only flag non-player entity location flips as contradictions (player travel is normal).
                    if !subj_clean.eq_ignore_ascii_case("player") {
                        let newer_marker = source_id.unwrap_or(subj_id);
                        self.add_edge(newer_marker, old_loc_id, EdgeKind::Contradicts, 1.0);
                        reports.push(ContradictionReport {
                            newer_id: newer_marker,
                            older_id: old_loc_id,
                            reason: format!(
                                "{subj_clean} moved from {old_loc_label} to {obj_clean}"
                            ),
                            resolved_by: "recency",
                        });
                    }
                }
            }
        }

        // Detect conflicting IsA role assignments for named NPCs/entities (e.g. innkeeper vs spy).
        if rel.relation == EdgeKind::IsA && !subj_clean.eq_ignore_ascii_case("player") {
            let mut old_roles: Vec<(u64, String)> = Vec::new();
            for e in &self.edges {
                if e.from == subj_id && e.kind == EdgeKind::IsA && e.to != obj_id {
                    if let Some(old_node) = self.nodes.get(&e.to) {
                        old_roles.push((old_node.id, old_node.label.clone()));
                    }
                }
            }
            for (old_role_id, old_role_label) in old_roles {
                let newer_marker = source_id.unwrap_or(subj_id);
                self.add_edge(newer_marker, old_role_id, EdgeKind::Contradicts, 1.1);
                reports.push(ContradictionReport {
                    newer_id: newer_marker,
                    older_id: old_role_id,
                    reason: format!(
                        "{subj_clean} is_a {obj_clean} conflicts with prior is_a {old_role_label}"
                    ),
                    resolved_by: "recency",
                });
            }
        }

        self.add_edge(subj_id, obj_id, rel.relation, 1.25);

        // Mark entity nodes as NPC when involved in social relations.
        if matches!(
            rel.relation,
            EdgeKind::AlliedWith | EdgeKind::HostileTo | EdgeKind::Knows
        ) {
            if !subj_clean.eq_ignore_ascii_case("player") {
                if let Some(n) = self.nodes.get_mut(&subj_id) {
                    Self::merge_tags(&mut n.tags, vec!["npc".to_string()]);
                }
            }
            if !obj_clean.eq_ignore_ascii_case("player") {
                if let Some(n) = self.nodes.get_mut(&obj_id) {
                    Self::merge_tags(&mut n.tags, vec!["npc".to_string()]);
                }
            }
        }

        if let Some(src) = source_id {
            self.add_edge(src, subj_id, EdgeKind::Mentions, 0.9);
            self.add_edge(src, obj_id, EdgeKind::Mentions, 0.9);
        }

        reports
    }

    /// Marks an item as dropped by the player, removing any active `(player, Carries, item)`
    /// edge and recording a `Contradicts` edge to the prior carrying fact if found.
    pub fn mark_item_dropped(&mut self, item: &str, source_id: Option<u64>) {
        let item_key = canonical_label_key(NodeKind::Entity, item);
        let player_id = self
            .label_index
            .get(&(NodeKind::Entity, "player".to_string()))
            .copied();
        let item_id = self
            .label_index
            .get(&(NodeKind::Entity, item_key.clone()))
            .copied();

        if let (Some(pid), Some(iid)) = (player_id, item_id) {
            let before = self.edges.len();
            self.edges
                .retain(|e| !(e.from == pid && e.to == iid && e.kind == EdgeKind::Carries));
            if self.edges.len() != before {
                self.rebuild_indexes();
            }
        }

        // Tag older "carries <item>" facts as superseded and link Contradicts.
        let mut prior_facts = Vec::new();
        for node in self.nodes.values() {
            if node.kind == NodeKind::Fact {
                let low = node.content.to_lowercase();
                if (low.contains("carries") || low.contains("carrying"))
                    && low.contains(&item_key)
                    && !node.tags.iter().any(|t| t == "superseded")
                {
                    prior_facts.push(node.id);
                }
            }
        }
        for fid in prior_facts {
            if let Some(n) = self.nodes.get_mut(&fid) {
                Self::merge_tags(&mut n.tags, vec!["superseded".to_string()]);
                n.weight = (n.weight * 0.4).max(0.2);
            }
            if let Some(src) = source_id {
                self.add_edge(src, fid, EdgeKind::Contradicts, 1.0);
            }
        }
    }

    /// Returns all currently recorded canon contradictions linked via `Contradicts` edges.
    pub fn contradictions(&self) -> Vec<ContradictionReport> {
        let mut out = Vec::new();
        for edge in &self.edges {
            if edge.kind == EdgeKind::Contradicts {
                let newer = self
                    .nodes
                    .get(&edge.from)
                    .map(|n| truncate_chars(&n.content, 60))
                    .unwrap_or_else(|| format!("#{}", edge.from));
                let older = self
                    .nodes
                    .get(&edge.to)
                    .map(|n| truncate_chars(&n.content, 60))
                    .unwrap_or_else(|| format!("#{}", edge.to));
                out.push(ContradictionReport {
                    newer_id: edge.from,
                    older_id: edge.to,
                    reason: format!("\"{newer}\" conflicts with \"{older}\""),
                    resolved_by: "recency",
                });
            }
        }
        out.sort_by_key(|r| (r.newer_id, r.older_id));
        out
    }

    pub fn format_contradictions(&self) -> String {
        let items = self.contradictions();
        if items.is_empty() {
            return "No canon contradictions detected in the world graph.".to_string();
        }
        let mut out = format!("Canon contradictions ({}):\n", items.len());
        for (i, c) in items.iter().enumerate() {
            out.push_str(&format!(
                "  {}. [{} -> {}] {} (resolved by: {})\n",
                i + 1,
                c.newer_id,
                c.older_id,
                c.reason,
                c.resolved_by
            ));
        }
        out.trim_end().to_string()
    }

    /// Returns `(npc_name, disposition, edge_weight)` for every tracked NPC in the graph.
    pub fn active_npc_dispositions(&self) -> Vec<(String, &'static str, f64)> {
        let player_id = self
            .label_index
            .get(&(NodeKind::Entity, "player".to_string()))
            .copied();

        let mut disp: HashMap<u64, (&'static str, f64)> = HashMap::new();
        for edge in &self.edges {
            let (other_id, is_social) = match player_id {
                Some(pid) if edge.from == pid => (edge.to, true),
                Some(pid) if edge.to == pid => (edge.from, true),
                _ => (edge.to, false),
            };
            if !is_social {
                continue;
            }
            let status = match edge.kind {
                EdgeKind::AlliedWith => Some("allied"),
                EdgeKind::HostileTo => Some("hostile"),
                EdgeKind::Knows => Some("known"),
                _ => None,
            };
            if let Some(st) = status {
                let rank = |s: &str| match s {
                    "hostile" => 3,
                    "allied" => 2,
                    "known" => 1,
                    _ => 0,
                };
                match disp.get(&other_id).copied() {
                    Some((prev_st, _)) if rank(prev_st) > rank(st) => {}
                    _ => {
                        disp.insert(other_id, (st, edge.weight));
                    }
                }
            }
        }

        // Also include entities tagged `npc` even without an explicit player edge yet.
        for node in self.nodes.values() {
            if node.kind == NodeKind::Entity
                && node.tags.iter().any(|t| t == "npc")
                && !node.label.eq_ignore_ascii_case("player")
            {
                disp.entry(node.id).or_insert(("met", node.weight));
            }
        }

        let mut out: Vec<(String, &'static str, f64)> = disp
            .into_iter()
            .filter_map(|(id, (st, w))| {
                let n = self.nodes.get(&id)?;
                if n.label.eq_ignore_ascii_case("player") {
                    None
                } else {
                    Some((n.label.clone(), st, w))
                }
            })
            .collect();
        out.sort_by(|a, b| a.0.to_lowercase().cmp(&b.0.to_lowercase()));
        out
    }

    /// Looks up a single NPC's current disposition toward the player.
    pub fn npc_disposition(&self, name: &str) -> Option<(&'static str, f64)> {
        let key = canonical_label_key(NodeKind::Entity, name);
        self.active_npc_dispositions()
            .into_iter()
            .find(|(label, _, _)| canonical_label_key(NodeKind::Entity, label) == key)
            .map(|(_, st, w)| (st, w))
    }

    pub fn format_npcs(&self) -> String {
        let npcs = self.active_npc_dispositions();
        if npcs.is_empty() {
            return "No NPCs recorded yet. Try \"I meet Mara Voss\" or \"Torin trusts me\"."
                .to_string();
        }
        let mut out = format!("Tracked NPCs ({}):\n", npcs.len());
        for (name, status, weight) in npcs {
            out.push_str(&format!("  - {name} [{status}, w={weight:.2}]\n"));
        }
        out.trim_end().to_string()
    }

    /// Returns active quest facts/rumors from the world graph (excluding superseded/completed).
    pub fn active_quests(&self) -> Vec<(u64, String)> {
        let mut quest_ids: HashSet<u64> = HashSet::new();
        for node in self.nodes.values() {
            let is_quest_tag = node
                .tags
                .iter()
                .any(|t| t == "quest" || t == "active-quest");
            let is_closed = node
                .tags
                .iter()
                .any(|t| t == "completed" || t == "superseded");
            if (node.kind == NodeKind::Fact || node.kind == NodeKind::Entity)
                && is_quest_tag
                && !is_closed
                && !node.content.is_empty()
            {
                quest_ids.insert(node.id);
            }
        }
        for edge in &self.edges {
            if edge.kind == EdgeKind::QuestFor {
                if let Some(n) = self.nodes.get(&edge.to) {
                    let is_closed = n
                        .tags
                        .iter()
                        .any(|t| t == "completed" || t == "superseded");
                    if !is_closed && !n.content.is_empty() {
                        quest_ids.insert(n.id);
                    }
                }
            }
        }
        let mut out: Vec<(u64, String)> = quest_ids
            .into_iter()
            .filter_map(|id| {
                let n = self.nodes.get(&id)?;
                Some((id, n.content.clone()))
            })
            .collect();
        out.sort_by_key(|&(id, _)| id);
        out
    }

    pub fn format_quests(&self) -> String {
        let quests = self.active_quests();
        if quests.is_empty() {
            return "No active quests logged yet. Try \"I accept the quest to find the Cipher Key\"."
                .to_string();
        }
        let mut out = format!("Active Quests & Rumors ({}):\n", quests.len());
        for (id, text) in quests {
            out.push_str(&format!("  - [#{id}] {text}\n"));
        }
        out.trim_end().to_string()
    }

    /// Merges duplicate or near-duplicate `Fact` nodes whose content-token Jaccard
    /// similarity is at least `similarity_threshold`, skipping contradictory pairs and
    /// preserving all edges by redirecting them to the winning node.
    pub fn consolidate_duplicates(&mut self, similarity_threshold: f64) -> MaintenanceReport {
        let threshold = similarity_threshold.clamp(0.5, 1.0);
        let contradicted_pairs: HashSet<(u64, u64)> = self
            .edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Contradicts)
            .flat_map(|e| [(e.from, e.to), (e.to, e.from)])
            .collect();

        let mut facts: Vec<(u64, Vec<String>, f64, u64, String)> = self
            .nodes
            .values()
            .filter(|n| n.kind == NodeKind::Fact)
            .map(|n| {
                let norm_tokens: Vec<String> = tokenizer::content_tokens(&n.content)
                    .into_iter()
                    .map(|t| if t == "user" { "player".to_string() } else { t })
                    .collect();
                (
                    n.id,
                    norm_tokens,
                    n.weight,
                    n.access_count,
                    n.content.to_lowercase(),
                )
            })
            .collect();
        facts.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| b.3.cmp(&a.3))
                .then_with(|| a.0.cmp(&b.0))
        });

        let mut redirect: HashMap<u64, u64> = HashMap::new();
        let mut kept: Vec<(u64, Vec<String>, String)> = Vec::new();
        let mut merged_facts = 0usize;

        for (id, tokens, _w, _acc, low) in facts {
            if tokens.is_empty() {
                continue;
            }
            let polarity = fact_polarity_key(&low);
            let matched_winner = kept.iter().find(|(kid, ktoks, klow)| {
                !contradicted_pairs.contains(&(id, *kid))
                    && fact_polarity_key(klow) == polarity
                    && tokenizer::jaccard_similarity(ktoks, &tokens) >= threshold
            });

            if let Some(&(winner_id, _, _)) = matched_winner {
                redirect.insert(id, winner_id);
                merged_facts += 1;
                if let (Some(loser), Some(mut winner)) = (
                    self.nodes.get(&id).cloned(),
                    self.nodes.get(&winner_id).cloned(),
                ) {
                    winner.weight = (winner.weight + loser.weight * 0.25).min(MAX_NODE_WEIGHT);
                    winner.access_count += loser.access_count;
                    Self::merge_tags(&mut winner.tags, loser.tags);
                    self.nodes.insert(winner_id, winner);
                }
            } else {
                kept.push((id, tokens, low));
            }
        }

        if redirect.is_empty() {
            return MaintenanceReport {
                removed_nodes: 0,
                merged_facts: 0,
                removed_edges: 0,
            };
        }

        for loser_id in redirect.keys() {
            self.nodes.remove(loser_id);
        }

        let old_edge_count = self.edges.len();
        let mut new_edges: Vec<Edge> = Vec::with_capacity(old_edge_count);
        let mut seen: HashMap<(u64, u64, EdgeKind), usize> = HashMap::new();

        for mut edge in std::mem::take(&mut self.edges) {
            if let Some(&target) = redirect.get(&edge.from) {
                edge.from = target;
            }
            if let Some(&target) = redirect.get(&edge.to) {
                edge.to = target;
            }
            if edge.from == edge.to
                || !self.nodes.contains_key(&edge.from)
                || !self.nodes.contains_key(&edge.to)
            {
                continue;
            }
            let key = (edge.from, edge.to, edge.kind);
            if let Some(&idx) = seen.get(&key) {
                new_edges[idx].weight =
                    (new_edges[idx].weight + edge.weight * 0.25).min(MAX_EDGE_WEIGHT);
                new_edges[idx].reinforcement += edge.reinforcement;
            } else {
                let idx = new_edges.len();
                seen.insert(key, idx);
                new_edges.push(edge);
            }
        }

        let removed_edges = old_edge_count.saturating_sub(new_edges.len());
        self.edges = new_edges;
        self.rebuild_indexes();

        MaintenanceReport {
            removed_nodes: redirect.len(),
            merged_facts,
            removed_edges,
        }
    }

    /// Prunes low-weight stale nodes below `min_weight` while preserving pinned nodes,
    /// canon lore, active quests, player identity nodes, and frequently accessed hubs.
    pub fn prune_stale(&mut self, min_weight: f64) -> MaintenanceReport {
        let cutoff = if min_weight.is_finite() {
            min_weight.max(0.0)
        } else {
            0.5
        };

        let to_remove: HashSet<u64> = self
            .nodes
            .values()
            .filter(|n| n.weight < cutoff && !is_protected_node(n) && n.access_count < 3)
            .map(|n| n.id)
            .collect();

        if to_remove.is_empty() {
            return MaintenanceReport {
                removed_nodes: 0,
                merged_facts: 0,
                removed_edges: 0,
            };
        }

        for id in &to_remove {
            self.nodes.remove(id);
        }

        let old_edge_count = self.edges.len();
        self.edges
            .retain(|e| !to_remove.contains(&e.from) && !to_remove.contains(&e.to));
        let removed_edges = old_edge_count.saturating_sub(self.edges.len());
        self.rebuild_indexes();

        MaintenanceReport {
            removed_nodes: to_remove.len(),
            merged_facts: 0,
            removed_edges,
        }
    }

    /// Detects lightweight regional/thematic communities via deterministic label propagation
    /// over `Entity`, `Topic`, and `Fact` nodes.
    pub fn communities(&self, min_size: usize) -> Vec<CommunitySummary> {
        let mut eligible: Vec<u64> = self
            .nodes
            .values()
            .filter(|n| matches!(n.kind, NodeKind::Entity | NodeKind::Topic | NodeKind::Fact))
            .map(|n| n.id)
            .collect();
        eligible.sort_unstable();
        if eligible.is_empty() {
            return Vec::new();
        }
        let eligible_set: HashSet<u64> = eligible.iter().copied().collect();

        // Build undirected weighted neighbor lists excluding generic meta-topics.
        let mut adj: HashMap<u64, Vec<(u64, f64)>> = HashMap::new();
        for edge in &self.edges {
            if !eligible_set.contains(&edge.from) || !eligible_set.contains(&edge.to) {
                continue;
            }
            if edge.kind == EdgeKind::Contradicts {
                continue;
            }
            let from_noise = self
                .nodes
                .get(&edge.from)
                .map_or(false, |n| is_meta_hub_node(n));
            let to_noise = self
                .nodes
                .get(&edge.to)
                .map_or(false, |n| is_meta_hub_node(n));
            if from_noise || to_noise {
                continue;
            }
            adj.entry(edge.from)
                .or_default()
                .push((edge.to, edge.weight));
            adj.entry(edge.to)
                .or_default()
                .push((edge.from, edge.weight));
        }

        let mut labels: HashMap<u64, u64> = eligible.iter().map(|&id| (id, id)).collect();
        for _ in 0..6 {
            let mut changed = false;
            for &id in &eligible {
                let Some(nbrs) = adj.get(&id) else {
                    continue;
                };
                if nbrs.is_empty() {
                    continue;
                }
                let mut scores: HashMap<u64, f64> = HashMap::new();
                for &(nid, w) in nbrs {
                    if let Some(&lbl) = labels.get(&nid) {
                        *scores.entry(lbl).or_insert(0.0) += w;
                    }
                }
                if let Some((best_lbl, _)) = scores
                    .into_iter()
                    .max_by(|(l1, s1), (l2, s2)| s1.total_cmp(s2).then_with(|| l2.cmp(l1)))
                {
                    if labels.get(&id).copied() != Some(best_lbl) {
                        labels.insert(id, best_lbl);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut groups: HashMap<u64, Vec<u64>> = HashMap::new();
        for (nid, lbl) in labels {
            groups.entry(lbl).or_default().push(nid);
        }

        let mut raw_groups: Vec<Vec<u64>> = groups
            .into_values()
            .filter(|g| g.len() >= min_size.max(1))
            .collect();
        raw_groups.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a[0].cmp(&b[0])));

        raw_groups
            .into_iter()
            .enumerate()
            .map(|(idx, member_ids)| {
                let mut members: Vec<&Node> = member_ids
                    .iter()
                    .filter_map(|id| self.nodes.get(id))
                    .collect();
                members.sort_by(|a, b| {
                    b.weight
                        .total_cmp(&a.weight)
                        .then_with(|| a.id.cmp(&b.id))
                });

                let title = members
                    .iter()
                    .find(|n| n.kind == NodeKind::Entity && !is_meta_hub_node(n))
                    .or_else(|| members.iter().find(|n| n.kind == NodeKind::Topic && !is_meta_hub_node(n)))
                    .map(|n| n.label.clone())
                    .unwrap_or_else(|| format!("Cluster {}", idx + 1));

                let key_entities: Vec<String> = members
                    .iter()
                    .filter(|n| {
                        matches!(n.kind, NodeKind::Entity | NodeKind::Topic) && !is_meta_hub_node(n)
                    })
                    .take(5)
                    .map(|n| n.label.clone())
                    .collect();

                let sample_fact = members
                    .iter()
                    .find(|n| n.kind == NodeKind::Fact)
                    .map(|n| truncate_chars(&n.content, 96));

                CommunitySummary {
                    id: idx + 1,
                    title,
                    node_count: members.len(),
                    key_entities,
                    sample_fact,
                }
            })
            .collect()
    }

    pub fn format_communities(&self) -> String {
        let comms = self.communities(2);
        if comms.is_empty() {
            return "No multi-node communities detected yet.".to_string();
        }
        let mut out = format!("World Graph Communities ({}):\n", comms.len());
        for c in comms.iter().take(10) {
            let keys = if c.key_entities.is_empty() {
                "none".to_string()
            } else {
                c.key_entities.join(", ")
            };
            out.push_str(&format!(
                "  {}. {} ({} nodes) [{}]",
                c.id, c.title, c.node_count, keys
            ));
            if let Some(fact) = &c.sample_fact {
                out.push_str(&format!("\n     sample: {fact}"));
            }
            out.push('\n');
        }
        out.trim_end().to_string()
    }

    /// Exports the graph as valid Graphviz DOT markup for visual world-map inspection.
    pub fn export_dot(&self, include_turns: bool, include_concepts: bool) -> String {
        let mut out = String::from("digraph WorldGraph {\n  rankdir=LR;\n  node [fontname=\"Helvetica\", fontsize=10];\n  edge [fontname=\"Helvetica\", fontsize=8];\n");

        let mut kept_ids: HashSet<u64> = HashSet::new();
        let mut nodes: Vec<&Node> = self.nodes.values().collect();
        nodes.sort_by_key(|n| n.id);

        for node in nodes {
            let keep = match node.kind {
                NodeKind::Turn => include_turns,
                NodeKind::Concept => include_concepts,
                NodeKind::Entity | NodeKind::Topic | NodeKind::Fact => true,
            };
            if !keep {
                continue;
            }
            kept_ids.insert(node.id);
            let superseded = node.tags.iter().any(|t| t == "superseded");
            let (shape, color) = match node.kind {
                NodeKind::Entity => ("box", "#ffe8a3"),
                NodeKind::Topic => ("ellipse", "#dcd6f7"),
                NodeKind::Fact => {
                    if superseded {
                        ("note", "#e2e2e2")
                    } else {
                        ("note", "#d4edda")
                    }
                }
                NodeKind::Concept => ("diamond", "#e7f1ff"),
                NodeKind::Turn => ("plaintext", "#f8f9fa"),
            };
            let display_label = truncate_chars(&node.label.replace('\n', " "), 40);
            out.push_str(&format!(
                "  n{} [label=\"{}\", shape={}, style=filled, fillcolor=\"{}\"];\n",
                node.id,
                dot_escape(&display_label),
                shape,
                color
            ));
        }

        let mut edges: Vec<&Edge> = self.edges.iter().collect();
        edges.sort_by(|a, b| {
            a.from
                .cmp(&b.from)
                .then_with(|| a.to.cmp(&b.to))
                .then_with(|| a.kind.as_str().cmp(b.kind.as_str()))
        });
        for edge in edges {
            if !kept_ids.contains(&edge.from) || !kept_ids.contains(&edge.to) {
                continue;
            }
            let (color, style) = match edge.kind {
                EdgeKind::AlliedWith => ("#2b8a3e", "bold"),
                EdgeKind::HostileTo => ("#c92a2a", "bold"),
                EdgeKind::Contradicts => ("#a61e4d", "dashed"),
                EdgeKind::QuestFor => ("#d9480f", "bold"),
                EdgeKind::LocatedIn => ("#1864ab", "solid"),
                EdgeKind::Carries => ("#0b7285", "solid"),
                EdgeKind::Knows => ("#5c940d", "solid"),
                EdgeKind::IsA => ("#5f3dc4", "solid"),
                EdgeKind::Prefers => ("#862e9c", "solid"),
                _ => ("#666666", "solid"),
            };
            out.push_str(&format!(
                "  n{} -> n{} [label=\"{}\", color=\"{}\", style={}];\n",
                edge.from,
                edge.to,
                dot_escape(edge.kind.as_str()),
                color,
                style
            ));
        }

        out.push_str("}\n");
        out
    }

    /// Exports the world graph (entities, topics, facts, and typed relations) to a DOT file.
    pub fn export_dot_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, self.export_dot(false, false))
    }

    fn rebuild_indexes(&mut self) {
        self.outgoing.clear();
        self.incoming.clear();
        self.edge_index.clear();
        self.label_index.clear();
        self.fact_index.clear();

        for node in self.nodes.values() {
            match node.kind {
                NodeKind::Concept | NodeKind::Entity | NodeKind::Topic => {
                    self.label_index
                        .insert((node.kind, canonical_label_key(node.kind, &node.label)), node.id);
                }
                NodeKind::Fact => {
                    self.fact_index.insert(node.content.to_lowercase(), node.id);
                }
                NodeKind::Turn => {}
            }
        }

        for (idx, edge) in self.edges.iter().enumerate() {
            self.edge_index.insert((edge.from, edge.to, edge.kind), idx);
            self.outgoing.entry(edge.from).or_default().push(idx);
            self.incoming.entry(edge.to).or_default().push(idx);
        }
    }
}

fn is_protected_node(node: &Node) -> bool {
    node.tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "pinned" | "canon" | "active-quest" | "quest" | "identity" | "player"
        )
    })
}

fn is_meta_hub_node(node: &Node) -> bool {
    matches!(
        node.label.to_ascii_lowercase().as_str(),
        "user-memory" | "user-taught" | "rp" | "player" | "location" | "npc" | "item" | "inventory" | "character" | "identity" | "preference" | "self" | "mechanics" | "custom"
    )
}

fn fact_polarity_key(low: &str) -> &'static str {
    if low.contains("dropped") || low.contains("no longer") || low.contains("lost ") {
        "neg_inv"
    } else if low.contains("carries") || low.contains("carrying") {
        "pos_inv"
    } else if low.contains("hostile") || low.contains("distrusts") || low.contains("attacks") {
        "neg_disp"
    } else if low.contains("trusts") || low.contains("ally") || low.contains("allied") {
        "pos_disp"
    } else {
        "neutral"
    }
}

fn dot_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

/// Extracts typed RP relations (`LocatedIn`, `Carries`, `AlliedWith`, `HostileTo`,
/// `QuestFor`, `Knows`, `IsA`, `Prefers`) from natural-language RP text.
pub fn extract_rp_relations(text: &str) -> Vec<ExtractedRelation> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    let mut push_rel = |subj: &str, sk: NodeKind, rel: EdgeKind, obj: &str, ok: NodeKind| {
        let s = strip_leading_article(clean_clause_tail(subj));
        let o = strip_leading_article(clean_clause_tail(obj));
        if s.is_empty() || o.is_empty() || s.eq_ignore_ascii_case(o) {
            return;
        }
        if s.split_whitespace().count() > 6 || o.split_whitespace().count() > 8 {
            return;
        }
        let key = (s.to_lowercase(), rel, o.to_lowercase());
        if seen.insert(key) {
            out.push(ExtractedRelation {
                subject: s.to_string(),
                subject_kind: sk,
                relation: rel,
                object: o.to_string(),
                object_kind: ok,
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
        let lower = sentence.to_ascii_lowercase();

        // Player meets NPC (optionally "at <place>").
        for prefix in ["i meet ", "i met ", "i talk to ", "i speak with ", "i speak to "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let tail = clean_clause_tail(rest);
                let tail_low = tail.to_ascii_lowercase();
                if let Some((npc, loc)) = split_on_first_ci(tail, &tail_low, &[" at ", " in ", " near "]) {
                    push_rel("player", NodeKind::Entity, EdgeKind::Knows, npc, NodeKind::Entity);
                    push_rel(npc, NodeKind::Entity, EdgeKind::LocatedIn, loc, NodeKind::Entity);
                } else {
                    push_rel("player", NodeKind::Entity, EdgeKind::Knows, tail, NodeKind::Entity);
                }
            }
        }

        // Player enters / travels to location.
        for prefix in [
            "i enter ",
            "i entered ",
            "i go to ",
            "i went to ",
            "i travel to ",
            "i walk into ",
            "i head to ",
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                push_rel("player", NodeKind::Entity, EdgeKind::LocatedIn, rest, NodeKind::Entity);
            }
        }

        // Player picks up / carries item.
        for prefix in [
            "i pick up ",
            "i picked up ",
            "i carry ",
            "i am carrying ",
            "i'm carrying ",
            "i take ",
            "i grab ",
        ] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                push_rel("player", NodeKind::Entity, EdgeKind::Carries, rest, NodeKind::Entity);
            }
        }

        // Player role IsA.
        for prefix in ["i am a ", "i'm a ", "i am an ", "i'm an "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let role = clean_clause_tail(rest);
                let role_low = role.to_ascii_lowercase();
                if !["little ", "bit ", "lot ", "very "]
                    .iter()
                    .any(|p| role_low.starts_with(p))
                {
                    push_rel("player", NodeKind::Entity, EdgeKind::IsA, role, NodeKind::Concept);
                }
            }
        }

        // Player preferences.
        for prefix in ["i prefer ", "i like ", "i love ", "i enjoy "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                push_rel("player", NodeKind::Entity, EdgeKind::Prefers, rest, NodeKind::Concept);
            }
        }

        // Player allies / befriends / trusts NPC.
        for prefix in ["i ally with ", "i befriend ", "i trust "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                push_rel("player", NodeKind::Entity, EdgeKind::AlliedWith, rest, NodeKind::Entity);
            }
        }

        // Player attacks / fights / distrusts NPC.
        for prefix in ["i attack ", "i fight ", "i distrust ", "i betray "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                push_rel("player", NodeKind::Entity, EdgeKind::HostileTo, rest, NodeKind::Entity);
            }
        }

        // Quest patterns.
        for prefix in ["i accept the quest to ", "i accept quest ", "quest: ", "i seek "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                push_rel("player", NodeKind::Entity, EdgeKind::QuestFor, rest, NodeKind::Fact);
            }
        }

        // Third-party patterns: "<X> trusts me", "<X> is hostile to me", "<X> is in <Y>", "<X> is a <Y>".
        for (pat, rel, obj_is_player, ok) in [
            (" trusts me", EdgeKind::AlliedWith, true, NodeKind::Entity),
            (" is loyal to me", EdgeKind::AlliedWith, true, NodeKind::Entity),
            (" is my ally", EdgeKind::AlliedWith, true, NodeKind::Entity),
            (" hates me", EdgeKind::HostileTo, true, NodeKind::Entity),
            (" distrusts me", EdgeKind::HostileTo, true, NodeKind::Entity),
            (" attacks me", EdgeKind::HostileTo, true, NodeKind::Entity),
            (" is hostile to me", EdgeKind::HostileTo, true, NodeKind::Entity),
            (" is allied with ", EdgeKind::AlliedWith, false, NodeKind::Entity),
            (" is hostile to ", EdgeKind::HostileTo, false, NodeKind::Entity),
            (" knows ", EdgeKind::Knows, false, NodeKind::Entity),
            (" prefers ", EdgeKind::Prefers, false, NodeKind::Concept),
            (" is located in ", EdgeKind::LocatedIn, false, NodeKind::Entity),
            (" is in ", EdgeKind::LocatedIn, false, NodeKind::Entity),
            (" is at ", EdgeKind::LocatedIn, false, NodeKind::Entity),
            (" is a ", EdgeKind::IsA, false, NodeKind::Concept),
            (" is an ", EdgeKind::IsA, false, NodeKind::Concept),
        ] {
            if let Some(pos) = lower.find(pat) {
                let subj = sentence[..pos].trim();
                if subj.is_empty()
                    || subj.eq_ignore_ascii_case("i")
                    || subj.eq_ignore_ascii_case("this")
                    || subj.eq_ignore_ascii_case("that")
                    || subj.eq_ignore_ascii_case("it")
                    || subj.to_ascii_lowercase().starts_with("user")
                    || subj.to_ascii_lowercase().starts_with("the player")
                    || subj.split_whitespace().count() > 4
                {
                    continue;
                }
                let obj = if obj_is_player {
                    "player"
                } else {
                    sentence[pos + pat.len()..].trim()
                };
                push_rel(subj, NodeKind::Entity, rel, obj, ok);
            }
        }
    }

    out
}

fn split_on_first_ci<'a>(text: &'a str, lower: &str, seps: &[&str]) -> Option<(&'a str, &'a str)> {
    let mut best: Option<(usize, usize)> = None;
    for sep in seps {
        if let Some(pos) = lower.find(sep) {
            match best {
                None => best = Some((pos, sep.len())),
                Some((bp, _)) if pos < bp => best = Some((pos, sep.len())),
                _ => {}
            }
        }
    }
    best.map(|(pos, len)| (text[..pos].trim(), text[pos + len..].trim()))
}

fn extract_dropped_items(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw_chunk in text.split_inclusive(['.', '!', '?', '\n']) {
        let sentence = raw_chunk
            .trim()
            .trim_matches('*')
            .trim_end_matches(['.', '!', '\n'])
            .trim();
        for prefix in ["i drop ", "i dropped ", "drop ", "i leave "] {
            if let Some(rest) = find_prefix_ci(sentence, prefix) {
                let item = clean_clause_tail(rest);
                if !item.is_empty() && item.split_whitespace().count() <= 8 {
                    out.push(item.to_string());
                }
            }
        }
    }
    out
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

fn node_kind_code(kind: NodeKind) -> &'static str {
    match kind {
        NodeKind::Concept => "c",
        NodeKind::Fact => "f",
        NodeKind::Turn => "t",
        NodeKind::Entity => "e",
        NodeKind::Topic => "o",
    }
}

fn parse_node_kind_code(code: &str) -> Option<NodeKind> {
    match code {
        "c" => Some(NodeKind::Concept),
        "f" => Some(NodeKind::Fact),
        "t" => Some(NodeKind::Turn),
        "e" => Some(NodeKind::Entity),
        "o" => Some(NodeKind::Topic),
        _ => None,
    }
}

fn edge_kind_code(kind: EdgeKind) -> &'static str {
    match kind {
        EdgeKind::RelatedTo => "r",
        EdgeKind::Mentions => "m",
        EdgeKind::FollowedBy => "fb",
        EdgeKind::DerivedFrom => "df",
        EdgeKind::Supports => "s",
        EdgeKind::PartOf => "po",
        EdgeKind::LocatedIn => "li",
        EdgeKind::Carries => "ca",
        EdgeKind::AlliedWith => "aw",
        EdgeKind::HostileTo => "ht",
        EdgeKind::QuestFor => "qf",
        EdgeKind::Knows => "kn",
        EdgeKind::IsA => "ia",
        EdgeKind::Prefers => "pr",
        EdgeKind::Contradicts => "ct",
    }
}

fn parse_edge_kind_code(code: &str) -> Option<EdgeKind> {
    match code {
        "r" => Some(EdgeKind::RelatedTo),
        "m" => Some(EdgeKind::Mentions),
        "fb" => Some(EdgeKind::FollowedBy),
        "df" => Some(EdgeKind::DerivedFrom),
        "s" => Some(EdgeKind::Supports),
        "po" => Some(EdgeKind::PartOf),
        "li" => Some(EdgeKind::LocatedIn),
        "ca" => Some(EdgeKind::Carries),
        "aw" => Some(EdgeKind::AlliedWith),
        "ht" => Some(EdgeKind::HostileTo),
        "qf" => Some(EdgeKind::QuestFor),
        "kn" => Some(EdgeKind::Knows),
        "ia" => Some(EdgeKind::IsA),
        "pr" => Some(EdgeKind::Prefers),
        "ct" => Some(EdgeKind::Contradicts),
        _ => None,
    }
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

    #[test]
    fn stage3_edge_kinds_round_trip_and_persist() {
        for kind in [
            EdgeKind::LocatedIn,
            EdgeKind::Carries,
            EdgeKind::AlliedWith,
            EdgeKind::HostileTo,
            EdgeKind::QuestFor,
            EdgeKind::Knows,
            EdgeKind::IsA,
            EdgeKind::Prefers,
            EdgeKind::Contradicts,
        ] {
            assert_eq!(EdgeKind::parse(kind.as_str()), Some(kind));
            assert_eq!(EdgeKind::parse(&kind.to_string().to_uppercase()), Some(kind));
        }

        let mut g = KnowledgeGraph::new();
        let t1 = g.record_turn("user", "I meet Mira at the Starlight Market. Mira trusts me.", None);
        let _ = g.record_turn("user", "I accept the quest to recover the Cipher Key.", Some(t1));

        let path = unique_temp_path("stage3/graph.db");
        g.save_to_file(&path).expect("save should succeed");
        let loaded = KnowledgeGraph::load_from_file(&path).expect("load should succeed");
        if let Some(dir) = path.parent().and_then(|p| p.parent()) {
            let _ = fs::remove_dir_all(dir);
        }

        assert_eq!(loaded.npc_disposition("Mira").map(|(s, _)| s), Some("allied"));
        assert!(loaded.edges().iter().any(|e| e.kind == EdgeKind::LocatedIn));
        assert!(loaded.edges().iter().any(|e| e.kind == EdgeKind::Knows));
        assert!(loaded.edges().iter().any(|e| e.kind == EdgeKind::QuestFor));
        assert!(!loaded.active_quests().is_empty());
    }

    #[test]
    fn contradiction_detection_resolves_by_recency() {
        let mut g = KnowledgeGraph::new();
        let t1 = g.record_turn("user", "Mira trusts me.", None);
        assert_eq!(g.npc_disposition("Mira").map(|(s, _)| s), Some("allied"));

        let _t2 = g.record_turn("user", "Mira hates me.", Some(t1));
        assert_eq!(g.npc_disposition("Mira").map(|(s, _)| s), Some("hostile"));
        assert!(!g.contradictions().is_empty());
        assert!(g.edges().iter().any(|e| e.kind == EdgeKind::Contradicts));

        // Dropping a carried item supersedes the prior Carries edge.
        let t3 = g.record_turn("user", "I pick up the brass lantern.", None);
        assert!(g.edges().iter().any(|e| e.kind == EdgeKind::Carries));
        let _t4 = g.record_turn("user", "I drop the brass lantern.", Some(t3));
        assert!(!g.edges().iter().any(|e| e.kind == EdgeKind::Carries));
    }

    #[test]
    fn consolidate_duplicates_and_prune_preserve_pinned_and_quests() {
        let mut g = KnowledgeGraph::new();
        let f1 = g.record_fact("The player visited the Lantern and Anchor Tavern.", vec!["location".into()]);
        let _f2 = g.record_fact("User visited the Lantern and Anchor Tavern", vec!["location".into()]);
        let pinned_id = g.record_fact("Secret vault passcode is amethyst.", vec!["canon".into()]);
        g.pin_node(pinned_id);
        let quest_id = g.record_fact("Find the three bronze cipher fragments.", vec!["quest".into(), "active-quest".into()]);
        let stale_id = g.add_node(NodeKind::Concept, "ephemeral", "ephemeral", 0.2, vec![]);

        let cons = g.consolidate_duplicates(0.75);
        assert!(cons.merged_facts >= 1, "expected duplicate visit facts merged");
        assert!(g.get_node(f1).is_some() || g.stats().fact_count == 3);

        g.apply_decay(0.2, 0.1);
        let pruned = g.prune_stale(0.5);
        assert!(pruned.removed_nodes >= 1);
        assert!(g.get_node(stale_id).is_none());
        assert!(g.get_node(pinned_id).is_some(), "pinned canon must survive pruning");
        assert!(g.get_node(quest_id).is_some(), "active quest must survive pruning");
    }

    #[test]
    fn communities_and_dot_export_work() {
        let mut g = KnowledgeGraph::new();
        g.record_fact("Mara Voss runs the Lantern and Anchor Tavern.", vec!["tavern".into()]);
        g.record_fact("The Lantern and Anchor Tavern serves spiced ale.", vec!["tavern".into()]);
        g.record_turn("user", "I meet Mara Voss at the Lantern and Anchor Tavern. Mara Voss trusts me.", None);

        let comms = g.communities(2);
        assert!(!comms.is_empty());
        assert!(g.format_communities().contains("nodes"));

        let dot = g.export_dot(false, false);
        assert!(dot.starts_with("digraph WorldGraph {"));
        assert!(dot.contains("->"));
        assert!(dot.contains("allied_with"));
        assert!(dot.trim_end().ends_with('}'));

        let path = unique_temp_path("map/world.dot");
        g.export_dot_to_file(&path).expect("DOT export should succeed");
        let saved = fs::read_to_string(&path).expect("read DOT file");
        assert!(saved.contains("digraph WorldGraph"));
        if let Some(dir) = path.parent().and_then(|p| p.parent()) {
            let _ = fs::remove_dir_all(dir);
        }
    }

    #[test]
    fn spreading_activation_tracks_paths_and_explains() {
        let mut g = KnowledgeGraph::new();
        let player = g.add_node(NodeKind::Entity, "player", "player", 1.0, vec![]);
        let mara = g.add_node(NodeKind::Entity, "Mara Voss", "Mara Voss", 1.0, vec![]);
        let tavern = g.add_node(
            NodeKind::Entity,
            "Lantern Tavern",
            "Lantern Tavern",
            1.0,
            vec![],
        );

        g.add_edge(player, mara, EdgeKind::Knows, 1.5);
        g.add_edge(mara, tavern, EdgeKind::LocatedIn, 1.5);

        let activated = g.spreading_activation(&[player], 2, 0.7, 10);
        let tav_hit = activated
            .iter()
            .find(|a| a.node_id == tavern)
            .expect("tavern should activate in 2 hops");
        assert_eq!(tav_hit.hops, 2);
        assert_eq!(tav_hit.path, vec![player, mara, tavern]);

        let explained = g.explain_path(&tav_hit.path);
        assert!(explained.contains("player"));
        assert!(explained.contains("--knows-->"));
        assert!(explained.contains("Mara Voss"));
        assert!(explained.contains("--located_in-->"));
        assert!(explained.contains("Lantern Tavern"));
    }

    #[test]
    fn compact_v2_checksum_and_v1_fallback() {
        let mut g = KnowledgeGraph::new();
        let hero = g.add_node(NodeKind::Entity, "hero", "hero", 1.5, vec!["pc".into()]);
        let blade = g.add_node(
            NodeKind::Entity,
            "iron blade",
            "iron blade",
            1.2,
            vec!["gear".into()],
        );
        let note = g.add_node(
            NodeKind::Fact,
            "quest note",
            "Meet the captain at dawn.",
            1.8,
            vec!["quest".into(), "pinned".into()],
        );
        g.add_edge(hero, blade, EdgeKind::Carries, 1.4);
        g.add_edge(hero, note, EdgeKind::QuestFor, 1.6);

        let path = unique_temp_path("compact/memory_v2.db");
        g.save_to_file(&path).expect("save compact v2");
        let saved = fs::read_to_string(&path).expect("read saved v2");
        assert!(saved.starts_with("GRAPH_CHAT_MEMORY\t2\tCOMPACT\n"));
        assert!(saved.contains("\nCHECKSUM\t"));

        let loaded = KnowledgeGraph::load_from_file(&path).expect("load compact v2");
        assert_eq!(loaded.stats().node_count, 3);
        assert_eq!(loaded.stats().edge_count, 2);
        let hero_node = loaded.get_node(hero).expect("hero node");
        assert_eq!(hero_node.label, "hero");
        assert_eq!(hero_node.content, "hero");

        // Tampering should fail checksum verification.
        let tampered = saved.replace("Meet the captain at dawn.", "Meet the captain at dusk.");
        fs::write(&path, tampered).expect("write tampered");
        let err = KnowledgeGraph::load_from_file(&path).expect_err("tampered checksum must fail");
        assert!(err.to_string().to_lowercase().contains("checksum"));

        // Backward-compatible v1 loading.
        let v1_path = unique_temp_path("legacy/memory_v1.db");
        let v1_data = "\
GRAPH_CHAT_MEMORY\t1
META\t3
N\t1\tEntity\tLyra\tLyra\t1.500000\t2\t5\t1\tpc
N\t2\tFact\tcamp\tCamp by the river.\t1.100000\t1\t8\t1\tuser-memory
E\t1\t2\tMentions\t1.200000\t3
";
        fs::create_dir_all(v1_path.parent().unwrap()).expect("create legacy dir");
        fs::write(&v1_path, v1_data).expect("write v1 graph");
        let legacy = KnowledgeGraph::load_from_file(&v1_path).expect("load legacy v1");
        assert_eq!(legacy.stats().node_count, 2);
        assert_eq!(legacy.stats().edge_count, 1);
        assert_eq!(legacy.get_node(1).unwrap().label, "Lyra");
        assert_eq!(legacy.get_node(2).unwrap().content, "Camp by the river.");

        for p in [&path, &v1_path] {
            if let Some(dir) = p.parent().and_then(|d| d.parent()) {
                let _ = fs::remove_dir_all(dir);
            }
        }
    }
}

