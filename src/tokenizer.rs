//! Pure-Rust text tokenization, n-gram extraction, and similarity metrics.

use std::collections::{HashMap, HashSet};

/// Sorted list of common English stopwords for binary-search lookup.
/// Keep this list strictly sorted in ASCII ascending order.
const STOPWORDS: &[&str] = &[
    "about", "above", "after", "again", "against", "all", "also", "am", "an", "and", "any", "are",
    "arent", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can", "cannot", "cant", "could", "couldnt", "did", "didnt", "do", "does",
    "doesnt", "doing", "don", "dont", "down", "during", "each", "eg", "etc", "few", "for", "from",
    "further", "had", "hadnt", "has", "hasnt", "have", "havent", "having", "he", "her", "here",
    "hers", "herself", "him", "himself", "his", "how", "ie", "if", "in", "into", "is", "isnt",
    "it", "its", "itself", "just", "let", "me", "might", "more", "most", "must", "mustnt", "my",
    "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "our", "ours",
    "ourselves", "out", "over", "own", "per", "please", "same", "shall", "she", "should",
    "shouldnt", "so", "some", "such", "tell", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "us", "very", "via", "was", "wasnt", "we", "were", "werent", "what",
    "when", "where", "which", "while", "who", "whom", "whose", "why", "will", "with", "wont",
    "would", "wouldnt", "you", "your", "yours", "yourself", "yourselves",
];

fn is_stopword(token: &str) -> bool {
    STOPWORDS.binary_search(&token).is_ok()
}

fn push_expanded_word(raw: &str, out: &mut Vec<String>) {
    if raw.is_empty() {
        return;
    }

    match raw {
        "i'm" => {
            out.push("i".to_string());
            out.push("am".to_string());
        }
        "it's" => {
            out.push("it".to_string());
            out.push("is".to_string());
        }
        "that's" => {
            out.push("that".to_string());
            out.push("is".to_string());
        }
        "what's" => {
            out.push("what".to_string());
            out.push("is".to_string());
        }
        "who's" => {
            out.push("who".to_string());
            out.push("is".to_string());
        }
        "where's" => {
            out.push("where".to_string());
            out.push("is".to_string());
        }
        "there's" => {
            out.push("there".to_string());
            out.push("is".to_string());
        }
        "here's" => {
            out.push("here".to_string());
            out.push("is".to_string());
        }
        "he's" => {
            out.push("he".to_string());
            out.push("is".to_string());
        }
        "she's" => {
            out.push("she".to_string());
            out.push("is".to_string());
        }
        "let's" => {
            out.push("let".to_string());
            out.push("us".to_string());
        }
        "don't" => {
            out.push("do".to_string());
            out.push("not".to_string());
        }
        "doesn't" => {
            out.push("does".to_string());
            out.push("not".to_string());
        }
        "didn't" => {
            out.push("did".to_string());
            out.push("not".to_string());
        }
        "can't" => {
            out.push("can".to_string());
            out.push("not".to_string());
        }
        "won't" => {
            out.push("will".to_string());
            out.push("not".to_string());
        }
        "isn't" => {
            out.push("is".to_string());
            out.push("not".to_string());
        }
        "aren't" => {
            out.push("are".to_string());
            out.push("not".to_string());
        }
        "wasn't" => {
            out.push("was".to_string());
            out.push("not".to_string());
        }
        "weren't" => {
            out.push("were".to_string());
            out.push("not".to_string());
        }
        "haven't" => {
            out.push("have".to_string());
            out.push("not".to_string());
        }
        "hasn't" => {
            out.push("has".to_string());
            out.push("not".to_string());
        }
        "hadn't" => {
            out.push("had".to_string());
            out.push("not".to_string());
        }
        "wouldn't" => {
            out.push("would".to_string());
            out.push("not".to_string());
        }
        "couldn't" => {
            out.push("could".to_string());
            out.push("not".to_string());
        }
        "shouldn't" => {
            out.push("should".to_string());
            out.push("not".to_string());
        }
        "you're" => {
            out.push("you".to_string());
            out.push("are".to_string());
        }
        "we're" => {
            out.push("we".to_string());
            out.push("are".to_string());
        }
        "they're" => {
            out.push("they".to_string());
            out.push("are".to_string());
        }
        "i've" => {
            out.push("i".to_string());
            out.push("have".to_string());
        }
        "you've" => {
            out.push("you".to_string());
            out.push("have".to_string());
        }
        "we've" => {
            out.push("we".to_string());
            out.push("have".to_string());
        }
        "they've" => {
            out.push("they".to_string());
            out.push("have".to_string());
        }
        "i'll" => {
            out.push("i".to_string());
            out.push("will".to_string());
        }
        "you'll" => {
            out.push("you".to_string());
            out.push("will".to_string());
        }
        "we'll" => {
            out.push("we".to_string());
            out.push("will".to_string());
        }
        "they'll" => {
            out.push("they".to_string());
            out.push("will".to_string());
        }
        "i'd" => {
            out.push("i".to_string());
            out.push("would".to_string());
        }
        "you'd" => {
            out.push("you".to_string());
            out.push("would".to_string());
        }
        "we'd" => {
            out.push("we".to_string());
            out.push("would".to_string());
        }
        "they'd" => {
            out.push("they".to_string());
            out.push("would".to_string());
        }
        _ => {
            let trimmed = raw.strip_suffix("'s").unwrap_or(raw);
            let cleaned: String = trimmed.chars().filter(|c| c.is_alphanumeric()).collect();
            if !cleaned.is_empty() {
                out.push(cleaned);
            }
        }
    }
}

/// Converts input text into lowercase alphanumeric tokens, handling common
/// English contractions, possessives, and punctuation cleanly.
pub fn tokenize(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut buf = String::new();
    let mut chars = text.chars().peekable();

    while let Some(ch) = chars.next() {
        let normalized = if ch == '\u{2019}' || ch == '\u{2018}' {
            '\''
        } else {
            ch
        };

        if normalized.is_alphanumeric() {
            for lc in normalized.to_lowercase() {
                buf.push(lc);
            }
        } else if normalized == '\''
            && !buf.is_empty()
            && chars.peek().map_or(false, |next| next.is_alphanumeric())
        {
            // Keep internal apostrophe temporarily so contractions and possessives
            // can be expanded or stripped cleanly when the word ends.
            buf.push('\'');
        } else if !buf.is_empty() {
            push_expanded_word(&buf, &mut tokens);
            buf.clear();
        }
    }

    if !buf.is_empty() {
        push_expanded_word(&buf, &mut tokens);
    }

    tokens
}

/// Splits text on sentence boundaries (`.`, `!`, `?`, `\n`) and tokenizes each
/// non-empty sentence.
pub fn tokenize_preserving_sentences(text: &str) -> Vec<Vec<String>> {
    let mut sentences = Vec::new();
    for segment in text.split(['.', '!', '?', '\n']) {
        let toks = tokenize(segment);
        if !toks.is_empty() {
            sentences.push(toks);
        }
    }
    sentences
}

fn filter_content_tokens(tokens: Vec<String>) -> Vec<String> {
    tokens
        .into_iter()
        .filter(|tok| tok.chars().count() >= 2 && !is_stopword(tok))
        .collect()
}

/// Returns lowercase alphanumeric content tokens, removing common English
/// stopwords and single-character tokens.
pub fn content_tokens(text: &str) -> Vec<String> {
    filter_content_tokens(tokenize(text))
}

/// Extracts content tokens followed by adjacent `w1_w2` bigrams (within each
/// sentence) for multi-word concept extraction.
pub fn extract_terms_and_bigrams(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut bigrams = Vec::new();

    for sentence in tokenize_preserving_sentences(text) {
        let filtered = filter_content_tokens(sentence);
        for pair in filtered.windows(2) {
            bigrams.push(format!("{}_{}", pair[0], pair[1]));
        }
        terms.extend(filtered);
    }

    terms.extend(bigrams);
    terms
}

/// Computes Jaccard similarity over the unique token sets of `a` and `b`.
/// Returns `0.0` if both slices are empty.
pub fn jaccard_similarity(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }

    let set_a: HashSet<&str> = a.iter().map(String::as_str).collect();
    let set_b: HashSet<&str> = b.iter().map(String::as_str).collect();

    let union = set_a.union(&set_b).count();
    if union == 0 {
        return 0.0;
    }

    let intersection = set_a.intersection(&set_b).count();
    intersection as f64 / union as f64
}

/// Computes cosine similarity between term-frequency vectors of `a` and `b`.
/// Returns `0.0` if either slice is empty.
pub fn cosine_tf_similarity(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }

    let mut tf_a: HashMap<&str, f64> = HashMap::new();
    for tok in a {
        *tf_a.entry(tok.as_str()).or_insert(0.0) += 1.0;
    }

    let mut tf_b: HashMap<&str, f64> = HashMap::new();
    for tok in b {
        *tf_b.entry(tok.as_str()).or_insert(0.0) += 1.0;
    }

    let norm_a: f64 = tf_a.values().map(|v| v * v).sum::<f64>().sqrt();
    let norm_b: f64 = tf_b.values().map(|v| v * v).sum::<f64>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    let (smaller, larger) = if tf_a.len() <= tf_b.len() {
        (&tf_a, &tf_b)
    } else {
        (&tf_b, &tf_a)
    };

    let dot: f64 = smaller
        .iter()
        .filter_map(|(k, va)| larger.get(k).map(|vb| va * vb))
        .sum();

    (dot / (norm_a * norm_b)).clamp(0.0, 1.0)
}

/// End-of-word boundary marker used by [`BpeTokenizer`].
pub const BPE_END_OF_WORD: &str = "</w>";

/// Deterministic pure-Rust Byte Pair Encoding (BPE) subword tokenizer.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BpeTokenizer {
    merges: Vec<(String, String)>,
    merge_ranks: HashMap<(String, String), usize>,
    vocab: HashSet<String>,
}

impl BpeTokenizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reconstructs a BPE tokenizer from ordered merge rules and vocabulary entries.
    pub fn from_merges(merges: Vec<(String, String)>, vocab: Vec<String>) -> Self {
        let mut merge_ranks = HashMap::with_capacity(merges.len());
        let mut vocab_set: HashSet<String> = vocab.into_iter().collect();
        for (rank, (a, b)) in merges.iter().enumerate() {
            merge_ranks.insert((a.clone(), b.clone()), rank);
            vocab_set.insert(format!("{a}{b}"));
        }
        Self {
            merges,
            merge_ranks,
            vocab: vocab_set,
        }
    }

    /// Trains a deterministic BPE merge table on `texts`, learning up to `num_merges`
    /// most frequent adjacent symbol pairs (tie-breaking lexicographically).
    pub fn train<S: AsRef<str>>(texts: &[S], num_merges: usize) -> Self {
        let mut word_counts: std::collections::BTreeMap<String, usize> =
            std::collections::BTreeMap::new();
        for text in texts {
            for word in tokenize(text.as_ref()) {
                *word_counts.entry(word).or_insert(0) += 1;
            }
        }

        if word_counts.is_empty() {
            return Self::new();
        }

        let mut vocab: HashSet<String> = HashSet::new();
        vocab.insert(BPE_END_OF_WORD.to_string());

        let mut words: Vec<(Vec<String>, usize)> = word_counts
            .into_iter()
            .map(|(word, count)| {
                let mut syms: Vec<String> = word.chars().map(|c| c.to_string()).collect();
                for s in &syms {
                    vocab.insert(s.clone());
                }
                syms.push(BPE_END_OF_WORD.to_string());
                (syms, count)
            })
            .collect();

        let mut merges: Vec<(String, String)> = Vec::new();
        let mut merge_ranks: HashMap<(String, String), usize> = HashMap::new();

        for _ in 0..num_merges {
            let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
            for (syms, count) in &words {
                if syms.len() < 2 {
                    continue;
                }
                for pair in syms.windows(2) {
                    *pair_counts
                        .entry((pair[0].clone(), pair[1].clone()))
                        .or_insert(0) += *count;
                }
            }

            let best = pair_counts
                .into_iter()
                .filter(|(_, count)| *count >= 2)
                .min_by(|(p1, c1), (p2, c2)| c2.cmp(c1).then_with(|| p1.cmp(p2)));

            let Some(((left, right), _)) = best else {
                break;
            };

            let merged = format!("{left}{right}");
            for (syms, _) in &mut words {
                apply_pair_merge(syms, &left, &right, &merged);
            }

            let rank = merges.len();
            merge_ranks.insert((left.clone(), right.clone()), rank);
            merges.push((left, right));
            vocab.insert(merged);
        }

        Self {
            merges,
            merge_ranks,
            vocab,
        }
    }

    pub fn merges(&self) -> &[(String, String)] {
        &self.merges
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty() && self.merges.is_empty()
    }

    pub fn vocab_sorted(&self) -> Vec<String> {
        let mut out: Vec<String> = self.vocab.iter().cloned().collect();
        out.sort();
        out
    }

    /// Encodes a single word into BPE subword pieces ending with `</w>`.
    pub fn encode_word(&self, word: &str) -> Vec<String> {
        let lower = word.to_lowercase();
        let cleaned: String = lower.chars().filter(|c| c.is_alphanumeric()).collect();
        if cleaned.is_empty() {
            return Vec::new();
        }

        let mut syms: Vec<String> = cleaned.chars().map(|c| c.to_string()).collect();
        syms.push(BPE_END_OF_WORD.to_string());

        if self.merge_ranks.is_empty() {
            return syms;
        }

        loop {
            if syms.len() < 2 {
                break;
            }
            let mut best_rank: Option<(usize, usize)> = None;
            for (idx, pair) in syms.windows(2).enumerate() {
                if let Some(&rank) = self.merge_ranks.get(&(pair[0].clone(), pair[1].clone())) {
                    match best_rank {
                        None => best_rank = Some((rank, idx)),
                        Some((prev_rank, _)) if rank < prev_rank => best_rank = Some((rank, idx)),
                        _ => {}
                    }
                }
            }
            let Some((_, pos)) = best_rank else {
                break;
            };
            let left = syms[pos].clone();
            let right = syms[pos + 1].clone();
            let merged = format!("{left}{right}");
            apply_pair_merge(&mut syms, &left, &right, &merged);
        }

        syms
    }

    /// Encodes text into a flat sequence of BPE subword tokens.
    pub fn encode(&self, text: &str) -> Vec<String> {
        let mut out = Vec::new();
        for word in tokenize(text) {
            out.extend(self.encode_word(&word));
        }
        out
    }

    /// Decodes a sequence of BPE subword tokens back into space-separated words.
    pub fn decode(&self, tokens: &[String]) -> String {
        let mut words = Vec::new();
        let mut current = String::new();
        for tok in tokens {
            if let Some(stem) = tok.strip_suffix(BPE_END_OF_WORD) {
                current.push_str(stem);
                if !current.is_empty() {
                    words.push(std::mem::take(&mut current));
                }
            } else {
                current.push_str(tok);
            }
        }
        if !current.is_empty() {
            words.push(current);
        }
        words.join(" ")
    }
}

fn apply_pair_merge(syms: &mut Vec<String>, left: &str, right: &str, merged: &str) {
    if syms.len() < 2 {
        return;
    }
    let mut out = Vec::with_capacity(syms.len());
    let mut i = 0;
    while i < syms.len() {
        if i + 1 < syms.len() && syms[i] == left && syms[i + 1] == right {
            out.push(merged.to_string());
            i += 2;
        } else {
            out.push(syms[i].clone());
            i += 1;
        }
    }
    *syms = out;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stopwords_list_is_strictly_sorted() {
        for pair in STOPWORDS.windows(2) {
            assert!(
                pair[0] < pair[1],
                "STOPWORDS out of order: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn tokenize_handles_punctuation_and_contractions() {
        assert_eq!(
            tokenize("Hello, world! I'm using Rust's ownership."),
            vec!["hello", "world", "i", "am", "using", "rust", "ownership"]
        );
        assert_eq!(
            tokenize("Don't worry — it’s fast & safe!"),
            vec!["do", "not", "worry", "it", "is", "fast", "safe"]
        );
        assert_eq!(tokenize("Big-O: O(n log n)"), vec!["big", "o", "o", "n", "log", "n"]);
        assert!(tokenize("   ... --- !!!  ").is_empty());
    }

    #[test]
    fn tokenize_preserving_sentences_splits_cleanly() {
        let sentences = tokenize_preserving_sentences("First line.\nSecond? Third!  \n...");
        assert_eq!(
            sentences,
            vec![
                vec!["first", "line"],
                vec!["second"],
                vec!["third"],
            ]
        );
    }

    #[test]
    fn content_tokens_filters_stopwords_and_short_tokens() {
        let tokens = content_tokens("I am a fan of the Rust programming language.");
        assert_eq!(tokens, vec!["fan", "rust", "programming", "language"]);
    }

    #[test]
    fn extract_terms_and_bigrams_respects_sentence_boundaries() {
        let terms = extract_terms_and_bigrams("Spreading activation works. Graph memory helps.");
        assert!(terms.contains(&"spreading".to_string()));
        assert!(terms.contains(&"activation".to_string()));
        assert!(terms.contains(&"spreading_activation".to_string()));
        assert!(terms.contains(&"graph_memory".to_string()));
        assert!(!terms.contains(&"works_graph".to_string()));
    }

    #[test]
    fn jaccard_similarity_cases() {
        let empty: Vec<String> = vec![];
        assert_eq!(jaccard_similarity(&empty, &empty), 0.0);

        let a = vec!["rust".to_string(), "graph".to_string(), "rust".to_string()];
        let b = vec!["graph".to_string(), "memory".to_string()];
        let sim = jaccard_similarity(&a, &b);
        assert!((sim - (1.0 / 3.0)).abs() < 1e-9);

        assert!((jaccard_similarity(&a, &a) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn cosine_tf_similarity_cases() {
        let empty: Vec<String> = vec![];
        let a = vec!["rust".to_string(), "rust".to_string(), "memory".to_string()];
        let b = vec!["rust".to_string(), "memory".to_string()];
        assert_eq!(cosine_tf_similarity(&empty, &a), 0.0);
        assert!((cosine_tf_similarity(&a, &a) - 1.0).abs() < 1e-9);

        let expected = 3.0 / ((5.0_f64).sqrt() * (2.0_f64).sqrt());
        assert!((cosine_tf_similarity(&a, &b) - expected).abs() < 1e-9);

        let c = vec!["space".to_string(), "mars".to_string()];
        assert_eq!(cosine_tf_similarity(&a, &c), 0.0);
    }

    #[test]
    fn bpe_training_is_deterministic_and_round_trips() {
        let corpus = [
            "The lantern glows in the tavern beside the harbor lanterns.",
            "Tavern keepers trim the lantern wick before the night watch.",
            "Travelers leave lanterns near the old tavern hearth.",
        ];
        let a = BpeTokenizer::train(&corpus, 24);
        let b = BpeTokenizer::train(&corpus, 24);

        assert_eq!(a.merges(), b.merges());
        assert_eq!(a.vocab_sorted(), b.vocab_sorted());
        assert!(!a.merges().is_empty());

        let sample = "Travelers light lanterns in the tavern!";
        let encoded = a.encode(sample);
        assert!(encoded.len() < sample.chars().count());
        assert_eq!(a.decode(&encoded), tokenize(sample).join(" "));

        // Unseen word still falls back to characters and round-trips cleanly.
        let oov = a.encode("Zephyrblade");
        assert_eq!(a.decode(&oov), "zephyrblade");

        // Reconstructing from saved merges produces identical encodings.
        let restored = BpeTokenizer::from_merges(a.merges().to_vec(), a.vocab_sorted());
        assert_eq!(restored.encode(sample), encoded);
    }
}
