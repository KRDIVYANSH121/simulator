use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use crate::corpus::{LoreEntry, PretrainedEntry};
use crate::embeddings::{WordEmbeddings, DEFAULT_EMBEDDING_DIM};
use crate::tokenizer::{
    content_tokens, extract_terms_and_bigrams, tokenize, tokenize_preserving_sentences,
    BpeTokenizer,
};

const CHECKPOINT_HEADER_V1: &str = "GRAPH_CHAT_MODEL\t1";
const CHECKPOINT_HEADER_V2: &str = "GRAPH_CHAT_MODEL\t2";
const CHECKPOINT_HEADER_V3: &str = "GRAPH_CHAT_MODEL\t3\tCOMPACT";
const DEFAULT_BPE_MERGES: usize = 160;

/// A document stored in the local pretrained retrieval model.
#[derive(Debug, Clone)]
pub struct PretrainedDoc {
    pub topic: String,
    pub tags: Vec<String>,
    pub text: String,
    pub tokens: Vec<String>,
}

/// Pure-Rust offline statistical model combining hybrid BM25 + dense embedding
/// retrieval, a deterministic BPE subword tokenizer, and a trigram-to-bigram
/// backoff language generator.
#[derive(Debug, Clone, Default)]
pub struct LocalModel {
    docs: Vec<PretrainedDoc>,
    doc_freq: HashMap<String, usize>,
    idf: HashMap<String, f64>,
    bigrams: HashMap<String, HashMap<String, u64>>,
    trigrams: HashMap<String, HashMap<String, u64>>,
    vocab: HashSet<String>,
    bpe: BpeTokenizer,
    embeddings: WordEmbeddings,
    checkpoint_version: u32,
    trained_docs: usize,
    avg_doc_len: f64,
}

impl LocalModel {
    pub fn new() -> Self {
        Self {
            checkpoint_version: 3,
            ..Self::default()
        }
    }

    pub fn docs(&self) -> &[PretrainedDoc] {
        &self.docs
    }

    pub fn bpe(&self) -> &BpeTokenizer {
        &self.bpe
    }

    pub fn embeddings(&self) -> &WordEmbeddings {
        &self.embeddings
    }

    pub fn checkpoint_version(&self) -> u32 {
        self.checkpoint_version
    }

    pub fn train_from_entries(&mut self, entries: &[PretrainedEntry]) {
        for entry in entries {
            let tags: Vec<String> = entry.tags.iter().map(|t| (*t).to_string()).collect();
            self.add_doc(entry.topic, tags, entry.text);
        }
        self.finalize_idf();
        self.rebuild_semantic_indexes();
    }

    /// Batch-trains on structured Markdown/text lore pack entries and rebuilds
    /// IDF, BPE subword merges, and dense local embeddings once.
    pub fn train_from_lore_entries(&mut self, entries: &[LoreEntry]) {
        for entry in entries {
            let tags = if entry.tags.is_empty() {
                vec![entry.topic.to_lowercase()]
            } else {
                entry.tags.clone()
            };
            self.add_doc(&entry.topic, tags, &entry.text);
        }
        self.finalize_idf();
        self.rebuild_semantic_indexes();
    }

    pub fn train_from_text(&mut self, topic: &str, text: &str) {
        let text_clean = text.trim();
        if text_clean.is_empty() {
            return;
        }
        let topic_clean = if topic.trim().is_empty() {
            "custom"
        } else {
            topic.trim()
        };
        let tags = vec![topic_clean.to_lowercase()];
        self.add_doc(topic_clean, tags, text_clean);
        self.finalize_idf();
        self.rebuild_semantic_indexes();
    }

    /// Rebuilds the deterministic BPE subword tokenizer and dense PPMI-SVD
    /// word embeddings from all documents currently stored in the model.
    pub fn rebuild_semantic_indexes(&mut self) {
        if self.docs.is_empty() {
            self.bpe = BpeTokenizer::new();
            self.embeddings = WordEmbeddings::new(DEFAULT_EMBEDDING_DIM);
            return;
        }

        let bpe_texts: Vec<String> = self
            .docs
            .iter()
            .map(|d| format!("{} {}", d.topic, d.text))
            .collect();
        self.bpe = BpeTokenizer::train(&bpe_texts, DEFAULT_BPE_MERGES);

        let emb_docs: Vec<(Vec<String>, Vec<String>)> = self
            .docs
            .iter()
            .map(|d| {
                let mut tags = d.tags.clone();
                for t in content_tokens(&d.topic) {
                    if !tags.contains(&t) {
                        tags.push(t);
                    }
                }
                (d.tokens.clone(), tags)
            })
            .collect();
        self.embeddings = WordEmbeddings::train_from_docs(&emb_docs, DEFAULT_EMBEDDING_DIM);
        self.checkpoint_version = 3;
    }

    fn add_doc(&mut self, topic: &str, tags: Vec<String>, text: &str) {
        let text_clean = text.trim();
        if text_clean.is_empty() {
            return;
        }

        let tokens = content_tokens(text_clean);
        let mut unique_doc_terms: HashSet<String> = HashSet::new();
        for tok in &tokens {
            if unique_doc_terms.insert(tok.clone()) {
                *self.doc_freq.entry(tok.clone()).or_insert(0) += 1;
            }
        }

        for sent in tokenize_preserving_sentences(text_clean) {
            for tok in &sent {
                self.vocab.insert(tok.clone());
            }
            for w in sent.windows(2) {
                let entry = self.bigrams.entry(w[0].clone()).or_default();
                *entry.entry(w[1].clone()).or_insert(0) += 1;
            }
            for w in sent.windows(3) {
                let key = format!("{} {}", w[0], w[1]);
                let entry = self.trigrams.entry(key).or_default();
                *entry.entry(w[2].clone()).or_insert(0) += 1;
            }
        }

        for tok in &tokens {
            self.vocab.insert(tok.clone());
        }

        self.docs.push(PretrainedDoc {
            topic: topic.to_string(),
            tags,
            text: text_clean.to_string(),
            tokens,
        });
        self.trained_docs = self.docs.len();
    }

    /// Computes smoothed BM25/TF-IDF inverse document frequency: `ln((N + 1) / (df + 1)) + 1`.
    pub fn finalize_idf(&mut self) {
        let n = self.docs.len() as f64;
        self.idf.clear();
        for (term, &df) in &self.doc_freq {
            let val = ((n + 1.0) / (df as f64 + 1.0)).ln() + 1.0;
            self.idf.insert(term.clone(), val);
        }

        if self.docs.is_empty() {
            self.avg_doc_len = 1.0;
        } else {
            let total_len: usize = self.docs.iter().map(|d| d.tokens.len()).sum();
            self.avg_doc_len = (total_len as f64 / n).max(1.0);
        }
        self.trained_docs = self.docs.len();
    }

    /// Scores documents against `query` using hybrid BM25-inspired TF-IDF,
    /// dense local embedding cosine similarity, topic/tag boosts, bigram overlap,
    /// and light BPE subword overlap. Returns up to `top_k` results sorted descending.
    pub fn score_query(&self, query: &str, top_k: usize) -> Vec<(f64, &PretrainedDoc)> {
        if top_k == 0 || self.docs.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }

        let mut q_terms = content_tokens(query);
        if q_terms.is_empty() {
            q_terms = tokenize(query);
        }
        if q_terms.is_empty() {
            return Vec::new();
        }

        let unique_q_terms: Vec<String> = {
            let mut seen = HashSet::new();
            q_terms
                .into_iter()
                .filter(|t| seen.insert(t.clone()))
                .collect()
        };
        let q_term_set: HashSet<&str> = unique_q_terms.iter().map(|s| s.as_str()).collect();
        let q_raw_set: HashSet<String> = tokenize(query).into_iter().collect();
        let q_bigrams: HashSet<String> = extract_terms_and_bigrams(query)
            .into_iter()
            .filter(|t| t.contains('_'))
            .collect();
        let q_emb = self.embeddings.embed_tokens(&unique_q_terms);
        let q_bpe_stems: HashSet<String> = if !self.bpe.is_empty() {
            unique_q_terms
                .iter()
                .flat_map(|t| self.bpe.encode_word(t))
                .filter(|s| {
                    s.trim_end_matches(crate::tokenizer::BPE_END_OF_WORD)
                        .chars()
                        .count()
                        >= 4
                })
                .collect()
        } else {
            HashSet::new()
        };

        let n = self.docs.len() as f64;
        let default_idf = (n + 1.0).ln() + 1.0;
        let k1 = 1.2_f64;
        let b = 0.75_f64;
        let avgdl = self.avg_doc_len.max(1.0);

        let mut scored: Vec<(f64, usize, &PretrainedDoc)> = Vec::new();

        for (idx, doc) in self.docs.iter().enumerate() {
            let mut tf_map: HashMap<&str, usize> = HashMap::new();
            for tok in &doc.tokens {
                *tf_map.entry(tok.as_str()).or_insert(0) += 1;
            }
            let dl = doc.tokens.len() as f64;

            let mut lexical_score = 0.0_f64;
            for q in &unique_q_terms {
                if let Some(&tf_raw) = tf_map.get(q.as_str()) {
                    let tf = tf_raw as f64;
                    let idf = self.idf.get(q).copied().unwrap_or(default_idf);
                    let denom = tf + k1 * (1.0 - b + b * (dl / avgdl));
                    lexical_score += idf * (tf * (k1 + 1.0)) / denom.max(1e-9);
                }
            }

            // Topic boost
            let topic_tokens = tokenize(&doc.topic);
            let mut topic_matches = 0usize;
            for tt in &topic_tokens {
                if q_term_set.contains(tt.as_str())
                    || (topic_tokens.len() == 1 && q_raw_set.contains(tt))
                {
                    topic_matches += 1;
                }
            }
            if topic_matches > 0 {
                lexical_score += (topic_matches.min(2) as f64) * 1.1;
            }

            // Tag boost
            let mut tag_boost = 0.0_f64;
            for tag in &doc.tags {
                let tag_lower = tag.to_lowercase();
                if q_term_set.contains(tag_lower.as_str()) || q_raw_set.contains(&tag_lower) {
                    tag_boost += 0.8;
                } else {
                    let tag_toks = tokenize(&tag_lower);
                    if !tag_toks.is_empty() && tag_toks.iter().all(|tt| q_raw_set.contains(tt)) {
                        tag_boost += 0.9;
                    }
                }
            }
            lexical_score += tag_boost.min(2.4);

            // Bigram overlap boost
            if !q_bigrams.is_empty() {
                let doc_bigrams: HashSet<String> = extract_terms_and_bigrams(&doc.text)
                    .into_iter()
                    .filter(|t| t.contains('_'))
                    .collect();
                let mut bg_matches = 0usize;
                for bg in &q_bigrams {
                    if doc_bigrams.contains(bg) {
                        bg_matches += 1;
                    }
                }
                if bg_matches > 0 {
                    lexical_score += (bg_matches.min(4) as f64) * 0.75;
                }
            }

            // Dense local embedding cosine similarity boost (for semantic recall).
            // Require stronger cosine similarity and a non-trivial corpus when there is
            // zero lexical overlap so unrelated documents do not pollute small corpora.
            let mut emb_score = 0.0_f64;
            if let Some(ref qv) = q_emb {
                let mut doc_emb_tokens = doc.tokens.clone();
                doc_emb_tokens.extend(doc.tags.iter().cloned());
                if let Some(dv) = self.embeddings.embed_tokens(&doc_emb_tokens) {
                    let sim = WordEmbeddings::cosine_vec(qv, &dv);
                    if lexical_score > 0.0 && sim > 0.25 {
                        emb_score = (sim - 0.25) * 2.4;
                    } else if lexical_score == 0.0 && self.docs.len() >= 4 && sim > 0.5 {
                        emb_score = (sim - 0.5) * 2.4;
                    }
                }
            }

            // Gentle BPE subword overlap boost (helps inflected forms like lanterns/lantern).
            let mut bpe_score = 0.0_f64;
            if lexical_score == 0.0 && !q_bpe_stems.is_empty() {
                let mut matched_stems = 0usize;
                let doc_bpe_stems: HashSet<String> = doc
                    .tokens
                    .iter()
                    .flat_map(|t| self.bpe.encode_word(t))
                    .filter(|s| {
                        s.trim_end_matches(crate::tokenizer::BPE_END_OF_WORD)
                            .chars()
                            .count()
                            >= 4
                    })
                    .collect();
                for stem in &q_bpe_stems {
                    if doc_bpe_stems.contains(stem) {
                        matched_stems += 1;
                    }
                }
                if matched_stems > 0 {
                    let ratio = matched_stems as f64 / q_bpe_stems.len() as f64;
                    if ratio >= 0.55 {
                        bpe_score = ratio * 0.9;
                    }
                }
            }

            let score = lexical_score + emb_score + bpe_score;
            if score > 0.0 {
                scored.push((score, idx, doc));
            }
        }

        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.1.cmp(&b.1))
        });

        scored
            .into_iter()
            .take(top_k)
            .map(|(s, _, d)| (s, d))
            .collect()
    }

    /// Generates a local deterministic continuation using trigram-to-bigram backoff
    /// with seeded `xorshift64` sampling.
    pub fn generate_continuation(&self, seed: &str, max_tokens: usize, seed_rng: u64) -> String {
        if max_tokens == 0 {
            return String::new();
        }

        let mut out = tokenize(seed);
        if self.bigrams.is_empty() {
            return out.join(" ");
        }

        let mut state = if seed_rng == 0 {
            0x9E37_79B9_7F4A_7C15_u64
        } else {
            seed_rng
        };

        if out.is_empty() {
            let mut keys: Vec<&String> = self.bigrams.keys().collect();
            keys.sort();
            let idx = (xorshift64(&mut state) as usize) % keys.len();
            out.push(keys[idx].clone());
        }

        let mut generated = 0usize;
        while generated < max_tokens {
            let mut next_tok: Option<String> = None;

            if out.len() >= 2 {
                let tri_key = format!("{} {}", out[out.len() - 2], out[out.len() - 1]);
                if let Some(cands) = self.trigrams.get(&tri_key) {
                    next_tok = sample_weighted(cands, &mut state);
                }
            }

            if next_tok.is_none() {
                if let Some(last) = out.last() {
                    if let Some(cands) = self.bigrams.get(last) {
                        next_tok = sample_weighted(cands, &mut state);
                    }
                }
            }

            match next_tok {
                Some(tok) => {
                    // Stop if we start repeating a trivial immediate loop after producing some output.
                    if generated >= 2
                        && out.len() >= 2
                        && out[out.len() - 1] == tok
                        && out[out.len() - 2] == tok
                    {
                        break;
                    }
                    out.push(tok);
                    generated += 1;
                }
                None => break,
            }
        }

        out.join(" ")
    }

    /// Saves the model state in compact checksummed v3 format (`GRAPH_CHAT_MODEL\t3\tCOMPACT`
    /// with trailing FNV-1a 64-bit `CHECKSUM`), shrinking disk size while preserving full
    /// docs, tags, DF/vocab, n-grams, BPE merges, and dense embeddings.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut payload = String::with_capacity(65536);
        payload.push_str(CHECKPOINT_HEADER_V3);
        payload.push('\n');

        for doc in &self.docs {
            let tags_enc: Vec<String> = doc
                .tags
                .iter()
                .map(|t| escape_field(t).replace(',', "\\c"))
                .collect();
            payload.push_str(&format!(
                "D\t{}\t{}\t{}\n",
                escape_field(&doc.topic),
                escape_field(&doc.text),
                tags_enc.join(",")
            ));
        }

        let mut df_keys: Vec<&String> = self.doc_freq.keys().collect();
        df_keys.sort();
        for term in df_keys {
            payload.push_str(&format!("F\t{}\t{}\n", escape_field(term), self.doc_freq[term]));
        }

        let mut vocab_keys: Vec<&String> = self.vocab.iter().collect();
        vocab_keys.sort();
        for chunk in vocab_keys.chunks(32) {
            let encoded: Vec<String> = chunk
                .iter()
                .map(|t| escape_field(t).replace(',', "\\c"))
                .collect();
            payload.push_str("V\t");
            payload.push_str(&encoded.join(","));
            payload.push('\n');
        }

        let mut bg_keys: Vec<&String> = self.bigrams.keys().collect();
        bg_keys.sort();
        for w1 in bg_keys {
            let inner = &self.bigrams[w1];
            let mut next_keys: Vec<&String> = inner.keys().collect();
            next_keys.sort();
            for w2 in next_keys {
                let c = inner[w2];
                if c == 1 {
                    payload.push_str(&format!("B\t{}\t{}\n", escape_field(w1), escape_field(w2)));
                } else {
                    payload.push_str(&format!(
                        "B\t{}\t{}\t{}\n",
                        escape_field(w1),
                        escape_field(w2),
                        c
                    ));
                }
            }
        }

        let mut tg_keys: Vec<&String> = self.trigrams.keys().collect();
        tg_keys.sort();
        for ctx in tg_keys {
            let (w1, w2) = ctx.split_once(' ').unwrap_or((ctx.as_str(), ""));
            let inner = &self.trigrams[ctx];
            let mut next_keys: Vec<&String> = inner.keys().collect();
            next_keys.sort();
            for w3 in next_keys {
                let c = inner[w3];
                if c == 1 {
                    payload.push_str(&format!(
                        "T\t{}\t{}\t{}\n",
                        escape_field(w1),
                        escape_field(w2),
                        escape_field(w3)
                    ));
                } else {
                    payload.push_str(&format!(
                        "T\t{}\t{}\t{}\t{}\n",
                        escape_field(w1),
                        escape_field(w2),
                        escape_field(w3),
                        c
                    ));
                }
            }
        }

        for (a, b) in self.bpe.merges() {
            payload.push_str(&format!("M\t{}\t{}\n", escape_field(a), escape_field(b)));
        }
        let bpe_vocab = self.bpe.vocab_sorted();
        for chunk in bpe_vocab.chunks(32) {
            let encoded: Vec<String> = chunk
                .iter()
                .map(|t| escape_field(t).replace(',', "\\c"))
                .collect();
            payload.push_str("BV\t");
            payload.push_str(&encoded.join(","));
            payload.push('\n');
        }

        if !self.embeddings.is_empty() {
            payload.push_str(&format!("ED\t{}\n", self.embeddings.dim()));
            for (term, vec) in self.embeddings.iter_sorted() {
                let encoded: Vec<String> = vec.iter().map(|&v| format_compact_f32(v)).collect();
                payload.push_str(&format!("E\t{}\t{}\n", escape_field(term), encoded.join(",")));
            }
        }

        let checksum = fnv1a64(payload.as_bytes());
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        w.write_all(payload.as_bytes())?;
        writeln!(w, "CHECKSUM\t{:016x}", checksum)?;
        w.flush()
    }

    /// Loads a model checkpoint created by [`LocalModel::save_to_file`].
    /// Supports v3 compact checksummed checkpoints, v2 checkpoints, and legacy Stage 1 v1
    /// checkpoints (automatically rebuilding BPE merges and dense embeddings for v1 files).
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let raw = fs::read_to_string(path)?;
        let (body, expected_checksum) = split_and_extract_checksum(&raw)?;
        if let Some(expected) = expected_checksum {
            let actual = fnv1a64(body.as_bytes());
            if actual != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "model checkpoint checksum mismatch (expected {:016x}, got {:016x})",
                        expected, actual
                    ),
                ));
            }
        }

        let mut lines = body.lines();
        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty model checkpoint"))?;
        let file_version = if header == CHECKPOINT_HEADER_V3 {
            if expected_checksum.is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "missing CHECKSUM footer in v3 model checkpoint",
                ));
            }
            3
        } else if header == CHECKPOINT_HEADER_V2 {
            2
        } else if header == CHECKPOINT_HEADER_V1 {
            1
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected model checkpoint header: {}", header),
            ));
        };

        let mut model = LocalModel::new();
        model.checkpoint_version = file_version;

        let mut bpe_merges: Vec<(String, String)> = Vec::new();
        let mut bpe_vocab: Vec<String> = Vec::new();
        let mut emb_dim: usize = 0;
        let mut saw_bpe = false;
        let mut saw_emb = false;

        for (line_idx, line) in lines.enumerate() {
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let line_no = line_idx + 2;
            match parts[0] {
                "DOC" if parts.len() == 3 => {
                    let topic = unescape_field(parts[1])?;
                    let text = unescape_field(parts[2])?;
                    let tokens = content_tokens(&text);
                    model.docs.push(PretrainedDoc {
                        topic,
                        tags: Vec::new(),
                        text,
                        tokens,
                    });
                }
                "D" if parts.len() == 4 => {
                    let topic = unescape_field(parts[1])?;
                    let text = unescape_field(parts[2])?;
                    let tags = if parts[3].is_empty() {
                        Vec::new()
                    } else {
                        parts[3]
                            .split(',')
                            .map(|t| unescape_field(&t.replace("\\c", ",")))
                            .collect::<io::Result<Vec<_>>>()?
                    };
                    let tokens = content_tokens(&text);
                    model.docs.push(PretrainedDoc {
                        topic,
                        tags,
                        text,
                        tokens,
                    });
                }
                "TAG" if parts.len() == 2 => {
                    let tag = unescape_field(parts[1])?;
                    if let Some(last) = model.docs.last_mut() {
                        last.tags.push(tag);
                    } else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("TAG before DOC at line {}", line_no),
                        ));
                    }
                }
                "DF" | "F" if parts.len() == 3 => {
                    let term = unescape_field(parts[1])?;
                    let count: usize = parts[2].parse().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid DF count at line {}", line_no),
                        )
                    })?;
                    model.doc_freq.insert(term, count);
                }
                "VOCAB" if parts.len() == 2 => {
                    model.vocab.insert(unescape_field(parts[1])?);
                }
                "V" if parts.len() == 2 => {
                    for piece in parts[1].split(',') {
                        if !piece.is_empty() {
                            model.vocab.insert(unescape_field(&piece.replace("\\c", ","))?);
                        }
                    }
                }
                "BG" if parts.len() == 4 => {
                    let w1 = unescape_field(parts[1])?;
                    let w2 = unescape_field(parts[2])?;
                    let count: u64 = parts[3].parse().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid BG count at line {}", line_no),
                        )
                    })?;
                    model.bigrams.entry(w1).or_default().insert(w2, count);
                }
                "B" if parts.len() == 3 || parts.len() == 4 => {
                    let w1 = unescape_field(parts[1])?;
                    let w2 = unescape_field(parts[2])?;
                    let count: u64 = if parts.len() == 4 {
                        parts[3].parse().map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("invalid B count at line {}", line_no),
                            )
                        })?
                    } else {
                        1
                    };
                    model.bigrams.entry(w1).or_default().insert(w2, count);
                }
                "TG" if parts.len() == 5 => {
                    let w1 = unescape_field(parts[1])?;
                    let w2 = unescape_field(parts[2])?;
                    let w3 = unescape_field(parts[3])?;
                    let count: u64 = parts[4].parse().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid TG count at line {}", line_no),
                        )
                    })?;
                    let key = format!("{} {}", w1, w2);
                    model.trigrams.entry(key).or_default().insert(w3, count);
                }
                "T" if parts.len() == 4 || parts.len() == 5 => {
                    let w1 = unescape_field(parts[1])?;
                    let w2 = unescape_field(parts[2])?;
                    let w3 = unescape_field(parts[3])?;
                    let count: u64 = if parts.len() == 5 {
                        parts[4].parse().map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("invalid T count at line {}", line_no),
                            )
                        })?
                    } else {
                        1
                    };
                    let key = format!("{} {}", w1, w2);
                    model.trigrams.entry(key).or_default().insert(w3, count);
                }
                "BPE_MERGE" | "M" if file_version >= 2 && parts.len() == 3 => {
                    saw_bpe = true;
                    bpe_merges.push((unescape_field(parts[1])?, unescape_field(parts[2])?));
                }
                "BPE_VOCAB" if file_version >= 2 && parts.len() == 2 => {
                    saw_bpe = true;
                    bpe_vocab.push(unescape_field(parts[1])?);
                }
                "BV" if file_version >= 2 && parts.len() == 2 => {
                    saw_bpe = true;
                    for piece in parts[1].split(',') {
                        if !piece.is_empty() {
                            bpe_vocab.push(unescape_field(&piece.replace("\\c", ","))?);
                        }
                    }
                }
                "EMB_DIM" | "ED" if file_version >= 2 && parts.len() == 2 => {
                    emb_dim = parts[1].parse().map_err(|_| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid EMB_DIM at line {}", line_no),
                        )
                    })?;
                    model.embeddings = WordEmbeddings::new(emb_dim);
                }
                "EMB" | "E" if file_version >= 2 && parts.len() == 3 => {
                    saw_emb = true;
                    let term = unescape_field(parts[1])?;
                    let mut vals = Vec::new();
                    for piece in parts[2].split(',') {
                        let v: f32 = piece.parse().map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("invalid embedding float at line {}", line_no),
                            )
                        })?;
                        vals.push(v);
                    }
                    if emb_dim > 0 && vals.len() != emb_dim {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("embedding dimension mismatch at line {}", line_no),
                        ));
                    }
                    model.embeddings.insert_vector(term, vals);
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("malformed model checkpoint record at line {}", line_no),
                    ));
                }
            }
        }

        model.trained_docs = model.docs.len();
        model.finalize_idf();

        if saw_bpe {
            model.bpe = BpeTokenizer::from_merges(bpe_merges, bpe_vocab);
        }
        if file_version == 1
            || (!saw_bpe && !model.docs.is_empty())
            || (!saw_emb && !model.docs.is_empty())
        {
            let saved_ver = model.checkpoint_version;
            if !saw_bpe && !model.docs.is_empty() {
                let bpe_texts: Vec<String> = model
                    .docs
                    .iter()
                    .map(|d| format!("{} {}", d.topic, d.text))
                    .collect();
                model.bpe = BpeTokenizer::train(&bpe_texts, DEFAULT_BPE_MERGES);
            }
            if !saw_emb && !model.docs.is_empty() {
                let emb_docs: Vec<(Vec<String>, Vec<String>)> = model
                    .docs
                    .iter()
                    .map(|d| {
                        let mut tags = d.tags.clone();
                        for t in content_tokens(&d.topic) {
                            if !tags.contains(&t) {
                                tags.push(t);
                            }
                        }
                        (d.tokens.clone(), tags)
                    })
                    .collect();
                model.embeddings = WordEmbeddings::train_from_docs(&emb_docs, DEFAULT_EMBEDDING_DIM);
            }
            model.checkpoint_version = saved_ver;
        }

        Ok(model)
    }

    pub fn summary(&self) -> String {
        let bigram_edges: usize = self.bigrams.values().map(|m| m.len()).sum();
        let trigram_edges: usize = self.trigrams.values().map(|m| m.len()).sum();
        format!(
            "LocalModel v{}: {} docs | {} vocab | {} BPE merges | {}d emb ({} terms) | {} bigrams | {} trigrams",
            self.checkpoint_version,
            self.trained_docs,
            self.vocab.len(),
            self.bpe.merges().len(),
            self.embeddings.dim(),
            self.embeddings.vocab_size(),
            bigram_edges,
            trigram_edges
        )
    }
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn sample_weighted(candidates: &HashMap<String, u64>, state: &mut u64) -> Option<String> {
    if candidates.is_empty() {
        return None;
    }

    let mut ranked: Vec<(&String, u64)> = candidates.iter().map(|(k, &v)| (k, v)).collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked.truncate(8);

    let total: u64 = ranked.iter().map(|(_, c)| *c).sum();
    if total == 0 {
        return None;
    }

    let mut pick = xorshift64(state) % total;
    for (word, count) in ranked {
        if pick < count {
            return Some(word.clone());
        }
        pick -= count;
    }
    None
}

fn escape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn unescape_field(s: &str) -> io::Result<String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid escape sequence \\{}", other),
                    ));
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "trailing backslash in checkpoint field",
                    ));
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

pub(crate) fn split_and_extract_checksum(raw: &str) -> io::Result<(&str, Option<u64>)> {
    let trimmed_end = raw.trim_end_matches(&['\n', '\r'][..]);
    if let Some(pos) = trimmed_end.rfind("\nCHECKSUM\t") {
        let body = &raw[..pos + 1];
        let hex_str = trimmed_end[pos + "\nCHECKSUM\t".len()..].trim();
        let checksum = u64::from_str_radix(hex_str, 16).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid CHECKSUM hex value: {hex_str}"),
            )
        })?;
        Ok((body, Some(checksum)))
    } else {
        Ok((raw, None))
    }
}

fn format_compact_f32(v: f32) -> String {
    let mut s = format!("{v:.3}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" || s.is_empty() {
        "0".to_string()
    } else if let Some(rest) = s.strip_prefix("0.") {
        format!(".{rest}")
    } else if let Some(rest) = s.strip_prefix("-0.") {
        format!("-.{rest}")
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::corpus::default_corpus;

    #[test]
    fn trains_and_scores_relevant_docs() {
        let mut model = LocalModel::new();
        model.train_from_entries(&default_corpus());

        assert!(model.docs().len() >= 40);
        let hits = model.score_query("mara voss lantern and anchor tavern", 3);
        assert!(!hits.is_empty());
        assert!(hits[0].1.text.to_lowercase().contains("tavern"));
    }

    #[test]
    fn incremental_text_training_updates_idf_and_retrieval() {
        let mut model = LocalModel::new();
        model.train_from_text("lore", "The Glass Citadel rests atop a dormant volcano rim.");
        model.train_from_text("npc", "Captain Mireille commands the harbor lighthouse watch.");

        let hits = model.score_query("dormant volcano citadel", 2);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].1.topic, "lore");
        assert!(model.summary().contains("2 docs"));
    }

    #[test]
    fn deterministic_continuation_generation() {
        let mut model = LocalModel::new();
        model.train_from_entries(&default_corpus());

        let a = model.generate_continuation("the lantern", 10, 42);
        let b = model.generate_continuation("the lantern", 10, 42);
        assert_eq!(a, b);
        assert!(a.starts_with("the lantern"));
        assert!(a.split_whitespace().count() > 2);
    }

    #[test]
    fn save_and_load_roundtrip_is_lossless() {
        let mut model = LocalModel::new();
        model.train_from_text(
            "edge\tcases",
            "Line one\\with slash\nLine two\twith tab and punctuation!",
        );
        model.train_from_text("rust", "Ownership guarantees memory safety without a GC.");

        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_model_test_{}.ckpt",
            std::process::id()
        ));
        model.save_to_file(&path).expect("save should succeed");
        let loaded = LocalModel::load_from_file(&path).expect("load should succeed");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.docs().len(), model.docs().len());
        assert_eq!(loaded.docs()[0].topic, "edge\tcases");
        assert_eq!(
            loaded.docs()[0].text,
            "Line one\\with slash\nLine two\twith tab and punctuation!"
        );
        assert_eq!(loaded.summary(), model.summary());
        assert_eq!(
            loaded.generate_continuation("ownership guarantees", 6, 7),
            model.generate_continuation("ownership guarantees", 6, 7)
        );
        assert_eq!(loaded.checkpoint_version(), 3);
        assert_eq!(loaded.bpe().merges(), model.bpe().merges());
        assert_eq!(loaded.embeddings().vocab_size(), model.embeddings().vocab_size());
    }

    #[test]
    fn compact_v3_checksum_detects_corruption() {
        let mut model = LocalModel::new();
        model.train_from_text("lore", "The silver beacon burns atop Frostwatch Tower.");

        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_model_corrupt_{}.ckpt",
            std::process::id()
        ));
        model.save_to_file(&path).expect("save should succeed");
        let raw = fs::read_to_string(&path).expect("read checkpoint");
        assert!(raw.starts_with(CHECKPOINT_HEADER_V3));
        assert!(raw.contains("\nCHECKSUM\t"));

        let tampered = raw.replace("silver", "bronze");
        fs::write(&path, tampered).expect("write tampered");
        let res = LocalModel::load_from_file(&path);
        let _ = fs::remove_file(&path);
        assert!(res.is_err(), "tampered checkpoint must fail checksum verification");
    }

    #[test]
    fn loads_legacy_v1_checkpoint_and_rebuilds_semantic_indexes() {
        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_model_v1_{}.ckpt",
            std::process::id()
        ));
        let v1_content = "\
GRAPH_CHAT_MODEL\t1
DOC\tlocation\tThe Lantern and Anchor Tavern glows with warm hearthlight.
TAG\ttavern
TAG\tlantern
DOC\tnpc\tMara Voss is the innkeeper at the Lantern and Anchor Tavern.
TAG\tinnkeeper
TAG\ttavern
DF\ttavern\t2
DF\tlantern\t2
DF\tinnkeeper\t1
VOCAB\ttavern
VOCAB\tlantern
VOCAB\tinnkeeper
BG\tthe\tlantern\t2
";
        fs::write(&path, v1_content).expect("write v1 checkpoint");
        let loaded = LocalModel::load_from_file(&path).expect("v1 fallback load should succeed");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded.checkpoint_version(), 1);
        assert_eq!(loaded.docs().len(), 2);
        assert!(!loaded.embeddings().is_empty());
        assert!(loaded.embeddings().cosine_word("tavern", "innkeeper") > 0.0);
        assert!(!loaded.score_query("mara tavern", 2).is_empty());
        assert!(loaded.score_query("zqxjkwv florb", 2).is_empty());
    }

    #[test]
    fn hybrid_scoring_uses_embeddings_and_bpe_without_matching_nonsense() {
        let mut model = LocalModel::new();
        model.train_from_entries(&default_corpus());

        assert_eq!(model.checkpoint_version(), 3);
        assert!(!model.bpe().merges().is_empty());
        assert!(model.embeddings().vocab_size() > 100);

        let hits = model.score_query("hearthlight innkeeper tavern", 3);
        assert!(!hits.is_empty());
        assert!(
            hits[0].1.text.to_lowercase().contains("tavern"),
            "expected tavern doc, got: {}",
            hits[0].1.text
        );
        assert!(model.score_query("zqxjkwv florb", 3).is_empty());
    }
}
