//! Pure-Rust dense word embeddings trained on local lore via smoothed PPMI
//! co-occurrence matrices compressed with deterministic truncated SVD.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::tokenizer::content_tokens;

/// Default dimensionality of dense local word embeddings.
pub const DEFAULT_EMBEDDING_DIM: usize = 48;

const WINDOW_RADIUS: usize = 4;
const DOC_CONTEXT_WEIGHT: f64 = 0.45;
const TAG_CONTEXT_WEIGHT: f64 = 0.85;
const POWER_ITERS: usize = 10;

/// Dense L2-normalized local word embedding table.
#[derive(Debug, Clone, Default)]
pub struct WordEmbeddings {
    dim: usize,
    vectors: HashMap<String, Vec<f32>>,
}

impl WordEmbeddings {
    pub fn new(dim: usize) -> Self {
        Self {
            dim,
            vectors: HashMap::new(),
        }
    }

    /// Trains dense semantic word vectors from local documents.
    /// Each entry is `(content_tokens, tags_tokens)`.
    pub fn train_from_docs(docs: &[(Vec<String>, Vec<String>)], target_dim: usize) -> Self {
        if docs.is_empty() || target_dim == 0 {
            return Self::new(target_dim);
        }

        // Collect sorted vocabulary for deterministic indexing.
        let mut vocab_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (tokens, tags) in docs {
            for t in tokens {
                *vocab_counts.entry(t.clone()).or_insert(0) += 1;
            }
            for t in tags {
                let lc = t.to_lowercase();
                if lc.chars().count() >= 2 {
                    *vocab_counts.entry(lc).or_insert(0) += 1;
                }
            }
        }

        let vocab: Vec<String> = vocab_counts.into_keys().collect();
        let n = vocab.len();
        if n == 0 {
            return Self::new(target_dim);
        }

        let word_to_idx: HashMap<&str, usize> = vocab
            .iter()
            .enumerate()
            .map(|(i, w)| (w.as_str(), i))
            .collect();

        // Build sparse symmetric weighted co-occurrence counts combining:
        // 1) local sliding window within each document,
        // 2) document-level shared context (links tavern <-> innkeeper, etc.),
        // 3) tag-to-content / tag-to-tag links.
        let mut cooc: Vec<HashMap<usize, f64>> = vec![HashMap::new(); n];
        let mut row_sums = vec![0.0_f64; n];
        let mut total_mass = 0.0_f64;

        let mut add_pair = |a: usize, b: usize, weight: f64| {
            if a == b || weight <= 0.0 {
                return;
            }
            *cooc[a].entry(b).or_insert(0.0) += weight;
            *cooc[b].entry(a).or_insert(0.0) += weight;
            row_sums[a] += weight;
            row_sums[b] += weight;
            total_mass += 2.0 * weight;
        };

        for (tokens, tags) in docs {
            let tok_ids: Vec<usize> = tokens
                .iter()
                .filter_map(|t| word_to_idx.get(t.as_str()).copied())
                .collect();

            // 1) Local distance-weighted window co-occurrence.
            for i in 0..tok_ids.len() {
                let end = (i + WINDOW_RADIUS + 1).min(tok_ids.len());
                for j in (i + 1)..end {
                    let dist = (j - i) as f64;
                    add_pair(tok_ids[i], tok_ids[j], 1.0 / dist);
                }
            }

            // Deduplicated doc + tag sets.
            let mut doc_set: HashSet<usize> = tok_ids.iter().copied().collect();
            let mut tag_ids = Vec::new();
            for tag in tags {
                let lc = tag.to_lowercase();
                if let Some(&id) = word_to_idx.get(lc.as_str()) {
                    doc_set.insert(id);
                    tag_ids.push(id);
                }
            }
            let unique_doc: Vec<usize> = {
                let mut v: Vec<usize> = doc_set.into_iter().collect();
                v.sort_unstable();
                v
            };

            // 2) Document-level context scaled mildly so long docs don't dominate.
            if unique_doc.len() > 1 {
                let scale = DOC_CONTEXT_WEIGHT / (unique_doc.len() as f64).sqrt();
                for i in 0..unique_doc.len() {
                    for j in (i + 1)..unique_doc.len() {
                        add_pair(unique_doc[i], unique_doc[j], scale);
                    }
                }
            }

            // 3) Explicit tag co-occurrence connects lore concepts tightly.
            tag_ids.sort_unstable();
            tag_ids.dedup();
            for i in 0..tag_ids.len() {
                for j in (i + 1)..tag_ids.len() {
                    add_pair(tag_ids[i], tag_ids[j], TAG_CONTEXT_WEIGHT);
                }
                for &tid in &unique_doc {
                    if tid != tag_ids[i] {
                        add_pair(tag_ids[i], tid, TAG_CONTEXT_WEIGHT * 0.5);
                    }
                }
            }
        }

        if total_mass <= 0.0 {
            return Self::new(target_dim);
        }

        // Convert counts into shifted Positive Pointwise Mutual Information (PPMI).
        let mut ppmi: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for i in 0..n {
            if row_sums[i] <= 0.0 {
                continue;
            }
            let mut entries: Vec<(usize, f64)> = cooc[i]
                .iter()
                .filter_map(|(&j, &c)| {
                    if row_sums[j] <= 0.0 || c <= 0.0 {
                        return None;
                    }
                    let pmi = ((c * total_mass) / (row_sums[i] * row_sums[j])).ln();
                    if pmi > 0.0 {
                        Some((j, pmi))
                    } else {
                        None
                    }
                })
                .collect();
            entries.sort_unstable_by_key(|&(j, _)| j);
            ppmi[i] = entries;
        }

        // Determine actual rank k <= min(target_dim, n).
        let k = target_dim.min(n);

        // Deterministic orthonormal basis initialized with xorshift64 and refined
        // via symmetric subspace iteration (truncated SVD of symmetric PPMI matrix).
        let mut basis = vec![vec![0.0_f64; n]; k];
        let mut rng_state = 0xD1B5_4A32_D192_ED03_u64;
        for row in &mut basis {
            for val in row.iter_mut() {
                *val = rand_signed(&mut rng_state);
            }
        }
        gram_schmidt(&mut basis);

        let mut next_basis = vec![vec![0.0_f64; n]; k];
        for _ in 0..POWER_ITERS {
            for (r, v) in basis.iter().enumerate() {
                let out = &mut next_basis[r];
                for i in 0..n {
                    let mut sum = 0.0_f64;
                    for &(j, w) in &ppmi[i] {
                        sum += w * v[j];
                    }
                    out[i] = sum;
                }
            }
            gram_schmidt(&mut next_basis);
            std::mem::swap(&mut basis, &mut next_basis);
        }

        // Estimate singular values and build sqrt(sigma)-weighted row embeddings:
        // E[i, r] = u_r[i] * sqrt(max(|lambda_r|, 0))
        let mut sigmas = vec![0.0_f64; k];
        for (r, v) in basis.iter().enumerate() {
            let mut dot = 0.0_f64;
            for i in 0..n {
                let mut av = 0.0_f64;
                for &(j, w) in &ppmi[i] {
                    av += w * v[j];
                }
                dot += v[i] * av;
            }
            sigmas[r] = dot.abs().sqrt();
        }

        let mut vectors = HashMap::with_capacity(n);
        for (i, word) in vocab.into_iter().enumerate() {
            let mut vec_f64 = vec![0.0_f64; k];
            for r in 0..k {
                vec_f64[r] = basis[r][i] * sigmas[r];
            }
            let norm = vec_f64.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-12 {
                let normalized: Vec<f32> = vec_f64.into_iter().map(|x| (x / norm) as f32).collect();
                vectors.insert(word, normalized);
            }
        }

        Self { dim: k, vectors }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn vocab_size(&self) -> usize {
        self.vectors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vectors.is_empty() || self.dim == 0
    }

    pub fn vector(&self, term: &str) -> Option<&[f32]> {
        self.vectors.get(&term.to_lowercase()).map(Vec::as_slice)
    }

    pub fn insert_vector(&mut self, term: String, mut vec: Vec<f32>) {
        if self.dim == 0 {
            self.dim = vec.len();
        }
        if vec.len() != self.dim || self.dim == 0 {
            return;
        }
        normalize_f32(&mut vec);
        self.vectors.insert(term.to_lowercase(), vec);
    }

    pub fn iter_sorted(&self) -> Vec<(&str, &[f32])> {
        let mut items: Vec<(&str, &[f32])> = self
            .vectors
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_slice()))
            .collect();
        items.sort_by_key(|&(k, _)| k);
        items
    }

    /// Computes an L2-normalized centroid embedding for a slice of tokens.
    pub fn embed_tokens(&self, tokens: &[String]) -> Option<Vec<f32>> {
        if self.is_empty() || tokens.is_empty() {
            return None;
        }
        let mut acc = vec![0.0_f32; self.dim];
        let mut count = 0usize;
        for tok in tokens {
            if let Some(vec) = self.vector(tok) {
                for (a, &v) in acc.iter_mut().zip(vec.iter()) {
                    *a += v;
                }
                count += 1;
            }
        }
        if count == 0 {
            return None;
        }
        normalize_f32(&mut acc)?;
        Some(acc)
    }

    /// Computes an L2-normalized centroid embedding for text using content tokens.
    pub fn embed_text(&self, text: &str) -> Option<Vec<f32>> {
        let toks = content_tokens(text);
        self.embed_tokens(&toks)
    }

    /// Cosine similarity between two individual terms in `[-1.0, 1.0]`.
    pub fn cosine_word(&self, a: &str, b: &str) -> f64 {
        match (self.vector(a), self.vector(b)) {
            (Some(va), Some(vb)) => Self::cosine_vec(va, vb),
            _ => 0.0,
        }
    }

    /// Cosine similarity between two texts via averaged content-token embeddings.
    pub fn cosine_text(&self, a: &str, b: &str) -> f64 {
        match (self.embed_text(a), self.embed_text(b)) {
            (Some(va), Some(vb)) => Self::cosine_vec(&va, &vb),
            _ => 0.0,
        }
    }

    /// Cosine similarity between two dense float slices.
    pub fn cosine_vec(a: &[f32], b: &[f32]) -> f64 {
        if a.is_empty() || a.len() != b.len() {
            return 0.0;
        }
        let mut dot = 0.0_f64;
        let mut na = 0.0_f64;
        let mut nb = 0.0_f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y as f64;
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let denom = na.sqrt() * nb.sqrt();
        if denom <= 1e-12 {
            0.0
        } else {
            (dot / denom).clamp(-1.0, 1.0)
        }
    }

    /// Returns the `top_k` nearest neighbor terms to `term` by cosine similarity.
    pub fn nearest(&self, term: &str, top_k: usize) -> Vec<(String, f64)> {
        if top_k == 0 {
            return Vec::new();
        }
        let query = term.to_lowercase();
        let Some(qv) = self.vectors.get(&query) else {
            return Vec::new();
        };

        let mut scored: Vec<(String, f64)> = self
            .vectors
            .iter()
            .filter(|(w, _)| w.as_str() != query)
            .map(|(w, v)| (w.clone(), Self::cosine_vec(qv, v)))
            .collect();

        scored.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        scored.truncate(top_k);
        scored
    }
}

fn rand_signed(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn gram_schmidt(basis: &mut [Vec<f64>]) {
    let k = basis.len();
    for r in 0..k {
        for prev in 0..r {
            let dot: f64 = basis[r]
                .iter()
                .zip(basis[prev].iter())
                .map(|(a, b)| a * b)
                .sum();
            let prev_vals = basis[prev].clone();
            for (a, p) in basis[r].iter_mut().zip(prev_vals.iter()) {
                *a -= dot * p;
            }
        }
        let norm = basis[r].iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for a in &mut basis[r] {
                *a /= norm;
            }
        } else {
            for a in &mut basis[r] {
                *a = 0.0;
            }
        }
    }
}

fn normalize_f32(v: &mut [f32]) -> Option<()> {
    let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if norm <= 1e-12 {
        return None;
    }
    let inv = (1.0 / norm) as f32;
    for x in v.iter_mut() {
        *x *= inv;
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::default_corpus;

    fn corpus_docs() -> Vec<(Vec<String>, Vec<String>)> {
        default_corpus()
            .into_iter()
            .map(|e| {
                let toks = content_tokens(e.text);
                let mut tags: Vec<String> = e.tags.iter().map(|t| (*t).to_string()).collect();
                tags.push(e.topic.to_string());
                (toks, tags)
            })
            .collect()
    }

    #[test]
    fn embeddings_are_deterministic_and_normalized() {
        let docs = corpus_docs();
        let a = WordEmbeddings::train_from_docs(&docs, DEFAULT_EMBEDDING_DIM);
        let b = WordEmbeddings::train_from_docs(&docs, DEFAULT_EMBEDDING_DIM);

        assert_eq!(a.dim(), DEFAULT_EMBEDDING_DIM);
        assert_eq!(a.vocab_size(), b.vocab_size());
        assert!(a.vocab_size() > 100);

        let va = a.vector("tavern").expect("tavern vector should exist");
        let vb = b.vector("tavern").expect("tavern vector should exist");
        assert_eq!(va, vb);

        let norm = va.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4);
    }

    #[test]
    fn tavern_is_closer_to_innkeeper_than_starport() {
        let docs = corpus_docs();
        let emb = WordEmbeddings::train_from_docs(&docs, DEFAULT_EMBEDDING_DIM);

        let sim_innkeeper = emb.cosine_word("tavern", "innkeeper");
        let sim_starport = emb.cosine_word("tavern", "starport");
        let sim_relay = emb.cosine_word("tavern", "orbital");

        assert!(
            sim_innkeeper > sim_starport,
            "expected sim(tavern, innkeeper)={sim_innkeeper:.3} > sim(tavern, starport)={sim_starport:.3}"
        );
        assert!(
            sim_innkeeper > sim_relay,
            "expected sim(tavern, innkeeper)={sim_innkeeper:.3} > sim(tavern, orbital)={sim_relay:.3}"
        );
    }

    #[test]
    fn nearest_and_text_similarity_work() {
        let docs = corpus_docs();
        let emb = WordEmbeddings::train_from_docs(&docs, DEFAULT_EMBEDDING_DIM);

        let neighbors = emb.nearest("orbital", 8);
        assert!(!neighbors.is_empty());
        assert!(neighbors.iter().all(|(w, _)| w != "orbital"));

        let same_domain = emb.cosine_text("lantern anchor tavern ale", "mara innkeeper tavern rooms");
        let diff_domain = emb.cosine_text("lantern anchor tavern ale", "orbital relay shuttle docking");
        assert!(
            same_domain > diff_domain,
            "expected same_domain={same_domain:.3} > diff_domain={diff_domain:.3}"
        );
    }

    #[test]
    fn handles_empty_and_unknown_inputs() {
        let emb = WordEmbeddings::train_from_docs(&[], 16);
        assert!(emb.is_empty());
        assert_eq!(emb.cosine_word("tavern", "innkeeper"), 0.0);
        assert!(emb.nearest("tavern", 5).is_empty());
        assert!(emb.embed_text("unknown words").is_none());
    }
}
