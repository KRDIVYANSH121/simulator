//! Tiny pure-Rust 2-layer MLP reranker trained locally via SGD on player
//! `/good` and `/bad` feedback over retrieval features.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const RANKER_HEADER: &str = "GRAPH_CHAT_RANKER\t1";

/// Number of input features fed to [`MlpReranker`]:
/// `[bm25_norm, embedding_cosine, graph_activation, hop_closeness, recency_norm, reinforcement_norm]`.
pub const FEATURE_COUNT: usize = 6;
pub const HIDDEN_COUNT: usize = 8;

/// A tiny 6 -> 8 (ReLU) -> 1 (Sigmoid) MLP reranker persisted locally.
#[derive(Debug, Clone)]
pub struct MlpReranker {
    w1: [[f64; FEATURE_COUNT]; HIDDEN_COUNT],
    b1: [f64; HIDDEN_COUNT],
    w2: [f64; HIDDEN_COUNT],
    b2: f64,
    pub examples_seen: u64,
    pub positive_count: u64,
    pub negative_count: u64,
    pub last_loss: f64,
}

impl Default for MlpReranker {
    fn default() -> Self {
        Self::new()
    }
}

impl MlpReranker {
    /// Creates a deterministically initialized reranker with gentle positive priors
    /// on BM25, embedding similarity, and graph activation.
    pub fn new() -> Self {
        let mut rng = 0xA5A5_1234_5678_9ABC_u64;
        let mut w1 = [[0.0_f64; FEATURE_COUNT]; HIDDEN_COUNT];
        let mut b1 = [0.05_f64; HIDDEN_COUNT];
        let mut w2 = [0.0_f64; HIDDEN_COUNT];

        for h in 0..HIDDEN_COUNT {
            for f in 0..FEATURE_COUNT {
                let jitter = rand_unit(&mut rng) * 0.15;
                // Gentle semantic prior so untrained reranker respects retrieval signals.
                let prior = match f {
                    0 => 0.35, // bm25
                    1 => 0.25, // embedding cosine
                    2 => 0.35, // graph activation
                    3 => 0.15, // hop closeness
                    4 => 0.10, // recency / user-memory
                    _ => 0.10, // reinforcement / dual-source
                };
                w1[h][f] = prior + jitter;
            }
            b1[h] = 0.02 + rand_unit(&mut rng) * 0.05;
            w2[h] = 0.18 + rand_unit(&mut rng) * 0.08;
        }

        Self {
            w1,
            b1,
            w2,
            b2: -0.4,
            examples_seen: 0,
            positive_count: 0,
            negative_count: 0,
            last_loss: 0.0,
        }
    }

    fn forward_hidden(&self, features: &[f64; FEATURE_COUNT]) -> ([f64; HIDDEN_COUNT], f64) {
        let mut hidden = [0.0_f64; HIDDEN_COUNT];
        for h in 0..HIDDEN_COUNT {
            let mut sum = self.b1[h];
            for f in 0..FEATURE_COUNT {
                sum += self.w1[h][f] * features[f].clamp(0.0, 1.0);
            }
            hidden[h] = if sum > 0.0 { sum } else { 0.0 }; // ReLU
        }
        let mut logit = self.b2;
        for h in 0..HIDDEN_COUNT {
            logit += self.w2[h] * hidden[h];
        }
        (hidden, sigmoid(logit))
    }

    /// Predicts relevance probability in `(0.0, 1.0)`.
    pub fn predict(&self, features: &[f64; FEATURE_COUNT]) -> f64 {
        self.forward_hidden(features).1
    }

    /// Performs one SGD update step using binary cross-entropy loss.
    pub fn train_step(&mut self, features: &[f64; FEATURE_COUNT], label: f64, lr: f64) -> f64 {
        let y = label.clamp(0.0, 1.0);
        let safe_lr = lr.clamp(1e-4, 1.0);
        let (hidden, pred) = self.forward_hidden(features);

        let p_clamped = pred.clamp(1e-7, 1.0 - 1e-7);
        let loss = -(y * p_clamped.ln() + (1.0 - y) * (1.0 - p_clamped).ln());

        // Derivative of BCE w.r.t. logit is simply (pred - y).
        let d_logit = pred - y;
        let mut d_hidden = [0.0_f64; HIDDEN_COUNT];
        for h in 0..HIDDEN_COUNT {
            d_hidden[h] = d_logit * self.w2[h];
            self.w2[h] -= safe_lr * d_logit * hidden[h];
        }
        self.b2 -= safe_lr * d_logit;

        for h in 0..HIDDEN_COUNT {
            if hidden[h] > 0.0 {
                for f in 0..FEATURE_COUNT {
                    self.w1[h][f] -= safe_lr * d_hidden[h] * features[f].clamp(0.0, 1.0);
                }
                self.b1[h] -= safe_lr * d_hidden[h];
            }
        }

        self.last_loss = loss;
        loss
    }

    /// Records player `/good` (`positive = true`) or `/bad` (`positive = false`) feedback.
    pub fn record_feedback(&mut self, features: &[f64; FEATURE_COUNT], positive: bool) -> f64 {
        let label = if positive { 1.0 } else { 0.0 };
        let loss = self.train_step(features, label, 0.12);
        self.examples_seen += 1;
        if positive {
            self.positive_count += 1;
        } else {
            self.negative_count += 1;
        }
        loss
    }

    pub fn stats_summary(&self) -> String {
        format!(
            "MLP Reranker ({} -> {} ReLU -> 1 Sigmoid): {} feedback samples ({} good, {} bad) | last BCE loss: {:.4}",
            FEATURE_COUNT,
            HIDDEN_COUNT,
            self.examples_seen,
            self.positive_count,
            self.negative_count,
            self.last_loss
        )
    }

    /// Saves reranker weights and counters to a plain-text checkpoint.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        writeln!(w, "{RANKER_HEADER}")?;
        writeln!(
            w,
            "META\t{}\t{}\t{}\t{:.8}",
            self.examples_seen, self.positive_count, self.negative_count, self.last_loss
        )?;
        for h in 0..HIDDEN_COUNT {
            let row: Vec<String> = self.w1[h].iter().map(|v| format!("{v:.8}")).collect();
            writeln!(w, "W1\t{}\t{}", h, row.join(","))?;
        }
        let b1_row: Vec<String> = self.b1.iter().map(|v| format!("{v:.8}")).collect();
        writeln!(w, "B1\t{}", b1_row.join(","))?;
        let w2_row: Vec<String> = self.w2.iter().map(|v| format!("{v:.8}")).collect();
        writeln!(w, "W2\t{}", w2_row.join(","))?;
        writeln!(w, "B2\t{:.8}", self.b2)?;
        w.flush()
    }

    /// Loads reranker weights previously saved with [`MlpReranker::save_to_file`].
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty ranker file"))??;
        if header != RANKER_HEADER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected ranker header: {header}"),
            ));
        }

        let mut ranker = Self::new();
        for (idx, line_res) in lines.enumerate() {
            let line = line_res?;
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let line_no = idx + 2;
            match parts[0] {
                "META" if parts.len() == 5 => {
                    ranker.examples_seen = parts[1].parse().map_err(|_| bad(line_no, "META"))?;
                    ranker.positive_count = parts[2].parse().map_err(|_| bad(line_no, "META"))?;
                    ranker.negative_count = parts[3].parse().map_err(|_| bad(line_no, "META"))?;
                    ranker.last_loss = parts[4].parse().map_err(|_| bad(line_no, "META"))?;
                }
                "W1" if parts.len() == 3 => {
                    let h: usize = parts[1].parse().map_err(|_| bad(line_no, "W1 row"))?;
                    if h >= HIDDEN_COUNT {
                        return Err(bad(line_no, "W1 index out of bounds"));
                    }
                    let vals = parse_vec(parts[2], FEATURE_COUNT, line_no)?;
                    ranker.w1[h].copy_from_slice(&vals);
                }
                "B1" if parts.len() == 2 => {
                    let vals = parse_vec(parts[1], HIDDEN_COUNT, line_no)?;
                    ranker.b1.copy_from_slice(&vals);
                }
                "W2" if parts.len() == 2 => {
                    let vals = parse_vec(parts[1], HIDDEN_COUNT, line_no)?;
                    ranker.w2.copy_from_slice(&vals);
                }
                "B2" if parts.len() == 2 => {
                    ranker.b2 = parts[1].parse().map_err(|_| bad(line_no, "B2"))?;
                }
                _ => return Err(bad(line_no, "malformed ranker record")),
            }
        }
        Ok(ranker)
    }
}

fn sigmoid(x: f64) -> f64 {
    let clamped = x.clamp(-30.0, 30.0);
    1.0 / (1.0 + (-clamped).exp())
}

fn rand_unit(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

fn parse_vec(s: &str, expected: usize, line_no: usize) -> io::Result<Vec<f64>> {
    let vals: Result<Vec<f64>, _> = s.split(',').map(|p| p.parse::<f64>()).collect();
    let vals = vals.map_err(|_| bad(line_no, "invalid float list"))?;
    if vals.len() != expected {
        return Err(bad(line_no, "float list length mismatch"));
    }
    Ok(vals)
}

fn bad(line_no: usize, msg: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("ranker file line {line_no}: {msg}"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feedback_training_separates_good_and_bad_features() {
        let mut r = MlpReranker::new();
        let good = [0.9, 0.8, 0.9, 1.0, 0.8, 1.0];
        let bad_f = [0.1, 0.0, 0.1, 0.2, 0.0, 0.0];

        let initial_gap = r.predict(&good) - r.predict(&bad_f);
        for _ in 0..25 {
            r.record_feedback(&good, true);
            r.record_feedback(&bad_f, false);
        }
        let trained_gap = r.predict(&good) - r.predict(&bad_f);
        assert!(trained_gap > initial_gap, "expected gap to grow: {trained_gap} > {initial_gap}");
        assert!(r.predict(&good) > 0.75);
        assert!(r.predict(&bad_f) < 0.35);
        assert_eq!(r.examples_seen, 50);
    }

    #[test]
    fn save_and_load_roundtrip_is_lossless() {
        let mut r = MlpReranker::new();
        let feat = [0.6, 0.4, 0.7, 0.8, 0.5, 0.3];
        r.record_feedback(&feat, true);
        let pred_before = r.predict(&feat);

        let path = std::env::temp_dir().join(format!("graph_chat_rs_ranker_{}.model", std::process::id()));
        r.save_to_file(&path).expect("save ranker");
        let loaded = MlpReranker::load_from_file(&path).expect("load ranker");
        let _ = fs::remove_file(&path);

        assert!((loaded.predict(&feat) - pred_before).abs() < 1e-6);
        assert_eq!(loaded.examples_seen, 1);
        assert_eq!(loaded.positive_count, 1);
        assert!(loaded.stats_summary().contains("MLP Reranker"));
    }
}
