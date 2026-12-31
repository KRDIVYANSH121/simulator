//! Pure-Rust causal Transformer language model (`MiniGpt`) trained from scratch
//! with analytical backpropagation, AdamW, cosine LR decay, and FNV-1a checksummed
//! binary checkpoints (`models/gm_mini_gpt.bin`). Zero external crates or APIs.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::Path;

const MAGIC: &[u8; 8] = b"GCHATLM1";

/// Hyperparameters defining a `MiniGpt` causal Transformer architecture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub ctx_len: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub d_ff: usize,
}

impl TransformerConfig {
    pub fn default_rp(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            ctx_len: 64,
            d_model: 64,
            n_heads: 4,
            n_layers: 3,
            d_ff: 128,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }
}

/// Training hyperparameters and reporting options.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub learning_rate: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub seed: u64,
    pub log_every: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            steps: 3000,
            batch_size: 4,
            learning_rate: 4.5e-3,
            min_lr: 4e-4,
            warmup_steps: 100,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 2026_1231,
            log_every: 200,
        }
    }
}

/// Summary metrics produced after training [`MiniGpt`].
#[derive(Debug, Clone)]
pub struct TrainReport {
    pub steps_completed: usize,
    pub param_count: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub val_loss: f32,
    pub perplexity: f32,
    pub history: Vec<(usize, f32)>,
}

/// Learnable weights of a single pre-norm causal Transformer block.
#[derive(Debug, Clone)]
pub struct Block {
    pub ln1_g: Vec<f32>, // [d_model]
    pub wq: Vec<f32>,    // [d_model, d_model]
    pub wk: Vec<f32>,    // [d_model, d_model]
    pub wv: Vec<f32>,    // [d_model, d_model]
    pub wo: Vec<f32>,    // [d_model, d_model]
    pub ln2_g: Vec<f32>, // [d_model]
    pub w1: Vec<f32>,    // [d_model, d_ff]
    pub w2: Vec<f32>,    // [d_ff, d_model]
}

impl Block {
    fn new(cfg: &TransformerConfig, rng: &mut XorShift64) -> Self {
        let d = cfg.d_model;
        let ff = cfg.d_ff;
        let attn_scale = (2.0 / (d + d) as f32).sqrt();
        let ff1_scale = (2.0 / (d + ff) as f32).sqrt();
        let ff2_scale = (1.0 / (ff * cfg.n_layers.max(1)) as f32).sqrt();
        Self {
            ln1_g: vec![1.0; d],
            wq: init_matrix(d * d, attn_scale, rng),
            wk: init_matrix(d * d, attn_scale, rng),
            wv: init_matrix(d * d, attn_scale, rng),
            wo: init_matrix(d * d, attn_scale * 0.5, rng),
            ln2_g: vec![1.0; d],
            w1: init_matrix(d * ff, ff1_scale, rng),
            w2: init_matrix(ff * d, ff2_scale, rng),
        }
    }

    fn param_count(&self) -> usize {
        self.ln1_g.len()
            + self.wq.len()
            + self.wk.len()
            + self.wv.len()
            + self.wo.len()
            + self.ln2_g.len()
            + self.w1.len()
            + self.w2.len()
    }
}

/// Scratch cache saved during a forward pass for exact analytical backpropagation.
struct BlockCache {
    x_in: Vec<f32>,
    ln1_out: Vec<f32>,
    ln1_rrms: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_probs: Vec<f32>, // [n_heads, seq, seq]
    attn_ctx: Vec<f32>,
    x_mid: Vec<f32>,
    ln2_out: Vec<f32>,
    ln2_rrms: Vec<f32>,
    ff_pre: Vec<f32>,
    ff_act: Vec<f32>,
}

struct ForwardCache {
    seq: usize,
    tokens: Vec<usize>,
    blocks: Vec<BlockCache>,
    x_final: Vec<f32>,
    ln_f_out: Vec<f32>,
    ln_f_rrms: Vec<f32>,
    logits: Vec<f32>, // [seq, vocab]
}

struct Grads {
    tok_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    ln_f_g: Vec<f32>,
    blocks: Vec<Block>,
}

impl Grads {
    fn zeros(cfg: &TransformerConfig) -> Self {
        let d = cfg.d_model;
        let ff = cfg.d_ff;
        Self {
            tok_emb: vec![0.0; cfg.vocab_size * d],
            pos_emb: vec![0.0; cfg.ctx_len * d],
            ln_f_g: vec![0.0; d],
            blocks: (0..cfg.n_layers)
                .map(|_| Block {
                    ln1_g: vec![0.0; d],
                    wq: vec![0.0; d * d],
                    wk: vec![0.0; d * d],
                    wv: vec![0.0; d * d],
                    wo: vec![0.0; d * d],
                    ln2_g: vec![0.0; d],
                    w1: vec![0.0; d * ff],
                    w2: vec![0.0; ff * d],
                })
                .collect(),
        }
    }

    fn clear(&mut self) {
        self.tok_emb.fill(0.0);
        self.pos_emb.fill(0.0);
        self.ln_f_g.fill(0.0);
        for b in &mut self.blocks {
            b.ln1_g.fill(0.0);
            b.wq.fill(0.0);
            b.wk.fill(0.0);
            b.wv.fill(0.0);
            b.wo.fill(0.0);
            b.ln2_g.fill(0.0);
            b.w1.fill(0.0);
            b.w2.fill(0.0);
        }
    }

    fn scale(&mut self, s: f32) {
        for v in self.iter_mut_slices() {
            for x in v.iter_mut() {
                *x *= s;
            }
        }
    }

    fn global_norm(&self) -> f32 {
        let mut sum = 0.0f64;
        for s in self.iter_slices() {
            for &x in s {
                sum += (x as f64) * (x as f64);
            }
        }
        sum.sqrt() as f32
    }

    fn iter_slices(&self) -> Vec<&[f32]> {
        let mut out = vec![
            self.tok_emb.as_slice(),
            self.pos_emb.as_slice(),
            self.ln_f_g.as_slice(),
        ];
        for b in &self.blocks {
            out.push(&b.ln1_g);
            out.push(&b.wq);
            out.push(&b.wk);
            out.push(&b.wv);
            out.push(&b.wo);
            out.push(&b.ln2_g);
            out.push(&b.w1);
            out.push(&b.w2);
        }
        out
    }

    fn iter_mut_slices(&mut self) -> Vec<&mut [f32]> {
        let mut out = vec![
            self.tok_emb.as_mut_slice(),
            self.pos_emb.as_mut_slice(),
            self.ln_f_g.as_mut_slice(),
        ];
        for b in &mut self.blocks {
            out.push(&mut b.ln1_g);
            out.push(&mut b.wq);
            out.push(&mut b.wk);
            out.push(&mut b.wv);
            out.push(&mut b.wo);
            out.push(&mut b.ln2_g);
            out.push(&mut b.w1);
            out.push(&mut b.w2);
        }
        out
    }
}

/// Pure-Rust weight-tied causal Transformer language model (`MiniGpt`).
#[derive(Debug, Clone)]
pub struct MiniGpt {
    pub cfg: TransformerConfig,
    pub vocab: Vec<char>,
    pub tok_emb: Vec<f32>, // [vocab_size, d_model] (tied with LM head)
    pub pos_emb: Vec<f32>, // [ctx_len, d_model]
    pub blocks: Vec<Block>,
    pub ln_f_g: Vec<f32>,  // [d_model]
    pub train_steps: usize,
    pub last_loss: f32,
    pub val_loss: f32,
}

impl MiniGpt {
    /// Builds a fresh randomly initialized `MiniGpt` using a character vocabulary
    /// derived deterministically from `corpus`.
    pub fn from_corpus(corpus: &str, mut cfg: TransformerConfig, seed: u64) -> Self {
        let mut chars: BTreeSet<char> = BTreeSet::new();
        // Always include basic printable ASCII + newline so generation handles new text smoothly.
        chars.insert('\n');
        for b in 32u8..=126u8 {
            chars.insert(b as char);
        }
        for c in corpus.chars() {
            if c == '\n' || (!c.is_control() && c.is_ascii()) {
                chars.insert(c);
            }
        }
        let vocab: Vec<char> = chars.into_iter().collect();
        cfg.vocab_size = vocab.len();
        Self::new(cfg, vocab, seed)
    }

    pub fn new(cfg: TransformerConfig, vocab: Vec<char>, seed: u64) -> Self {
        assert_eq!(cfg.vocab_size, vocab.len());
        assert_eq!(cfg.d_model % cfg.n_heads, 0);
        let mut rng = XorShift64::new(seed);
        let emb_scale = 0.08;
        let tok_emb = init_matrix(cfg.vocab_size * cfg.d_model, emb_scale, &mut rng);
        let pos_emb = init_matrix(cfg.ctx_len * cfg.d_model, emb_scale, &mut rng);
        let blocks = (0..cfg.n_layers)
            .map(|_| Block::new(&cfg, &mut rng))
            .collect();
        let ln_f_g = vec![1.0; cfg.d_model];
        Self {
            cfg,
            vocab,
            tok_emb,
            pos_emb,
            blocks,
            ln_f_g,
            train_steps: 0,
            last_loss: 0.0,
            val_loss: 0.0,
        }
    }

    /// Total number of trainable scalar parameters.
    pub fn param_count(&self) -> usize {
        self.tok_emb.len()
            + self.pos_emb.len()
            + self.ln_f_g.len()
            + self.blocks.iter().map(Block::param_count).sum::<usize>()
    }

    /// Human-readable one-line summary.
    pub fn summary(&self) -> String {
        format!(
            "MiniGpt Transformer ({}L/{}H/d{}/ctx{}, V={}, {} params, steps={}, loss={:.3}, val={:.3}, ppl={:.1})",
            self.cfg.n_layers,
            self.cfg.n_heads,
            self.cfg.d_model,
            self.cfg.ctx_len,
            self.cfg.vocab_size,
            self.param_count(),
            self.train_steps,
            self.last_loss,
            self.val_loss,
            self.val_loss.max(0.0).exp().min(9999.0)
        )
    }

    /// Encodes text into vocabulary token IDs (normalizing smart punctuation to ASCII).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut ids = Vec::with_capacity(text.len());
        let space_id = self.char_to_id(' ').unwrap_or(0);
        for raw_c in text.chars() {
            let c = match raw_c {
                '“' | '”' => '"',
                '‘' | '’' => '\'',
                '—' | '–' => '-',
                '\r' | '\t' => ' ',
                other => other,
            };
            if let Some(id) = self.char_to_id(c) {
                ids.push(id);
            } else if c.is_whitespace() {
                ids.push(space_id);
            }
        }
        ids
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::with_capacity(ids.len());
        for &id in ids {
            if let Some(&c) = self.vocab.get(id) {
                out.push(c);
            }
        }
        out
    }

    fn char_to_id(&self, c: char) -> Option<usize> {
        self.vocab.binary_search(&c).ok()
    }

    fn forward_with_cache(&self, tokens: &[usize]) -> ForwardCache {
        let seq = tokens.len();
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let nh = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Token + positional embeddings
        let mut x = vec![0.0; seq * d];
        for (t, &tok) in tokens.iter().enumerate() {
            let te = &self.tok_emb[tok * d..(tok + 1) * d];
            let pe = &self.pos_emb[t * d..(t + 1) * d];
            let dst = &mut x[t * d..(t + 1) * d];
            for i in 0..d {
                dst[i] = te[i] + pe[i];
            }
        }

        // 2. Transformer blocks
        let mut block_caches = Vec::with_capacity(self.cfg.n_layers);
        for blk in &self.blocks {
            let x_in = x.clone();
            let (ln1_out, ln1_rrms) = rmsnorm_forward(&x_in, &blk.ln1_g, seq, d);

            let q = matmul(&ln1_out, &blk.wq, seq, d, d);
            let k = matmul(&ln1_out, &blk.wk, seq, d, d);
            let v_proj = matmul(&ln1_out, &blk.wv, seq, d, d);

            // Multi-head causal self-attention
            let mut attn_probs = vec![0.0; nh * seq * seq];
            let mut attn_ctx = vec![0.0; seq * d];
            let mut scores = vec![0.0; seq];

            for h in 0..nh {
                let ho = h * hd;
                for i in 0..seq {
                    let mut max_s = f32::NEG_INFINITY;
                    for j in 0..=i {
                        let mut dot = 0.0f32;
                        let qi = i * d + ho;
                        let kj = j * d + ho;
                        for k_i in 0..hd {
                            dot += q[qi + k_i] * k[kj + k_i];
                        }
                        let s = dot * scale;
                        scores[j] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut denom = 0.0f32;
                    let prob_row = (h * seq + i) * seq;
                    for j in 0..=i {
                        let e = (scores[j] - max_s).exp();
                        attn_probs[prob_row + j] = e;
                        denom += e;
                    }
                    let inv = 1.0 / denom;
                    for j in 0..=i {
                        attn_probs[prob_row + j] *= inv;
                    }
                    let out_i = i * d + ho;
                    for j in 0..=i {
                        let p = attn_probs[prob_row + j];
                        let vj = j * d + ho;
                        for k_i in 0..hd {
                            attn_ctx[out_i + k_i] += p * v_proj[vj + k_i];
                        }
                    }
                }
            }

            let attn_out = matmul(&attn_ctx, &blk.wo, seq, d, d);
            let mut x_mid = vec![0.0; seq * d];
            for i in 0..seq * d {
                x_mid[i] = x_in[i] + attn_out[i];
            }

            // Pre-norm FFN with SiLU
            let (ln2_out, ln2_rrms) = rmsnorm_forward(&x_mid, &blk.ln2_g, seq, d);
            let ff_pre = matmul(&ln2_out, &blk.w1, seq, d, ff);
            let mut ff_act = vec![0.0; seq * ff];
            for i in 0..ff_pre.len() {
                ff_act[i] = silu(ff_pre[i]);
            }
            let ff_out = matmul(&ff_act, &blk.w2, seq, ff, d);
            for i in 0..seq * d {
                x[i] = x_mid[i] + ff_out[i];
            }

            block_caches.push(BlockCache {
                x_in,
                ln1_out,
                ln1_rrms,
                q,
                k,
                v: v_proj,
                attn_probs,
                attn_ctx,
                x_mid,
                ln2_out,
                ln2_rrms,
                ff_pre,
                ff_act,
            });
        }

        let x_final = x;
        let (ln_f_out, ln_f_rrms) = rmsnorm_forward(&x_final, &self.ln_f_g, seq, d);

        // Weight-tied LM head: logits = ln_f_out @ tok_emb^T
        let mut logits = vec![0.0; seq * v];
        for t in 0..seq {
            let xr = &ln_f_out[t * d..(t + 1) * d];
            let lr = &mut logits[t * v..(t + 1) * v];
            for tok_id in 0..v {
                let er = &self.tok_emb[tok_id * d..(tok_id + 1) * d];
                let mut dot = 0.0f32;
                for i in 0..d {
                    dot += xr[i] * er[i];
                }
                lr[tok_id] = dot;
            }
        }

        ForwardCache {
            seq,
            tokens: tokens.to_vec(),
            blocks: block_caches,
            x_final,
            ln_f_out,
            ln_f_rrms,
            logits,
        }
    }

    fn loss_and_backward(&self, tokens: &[usize], targets: &[usize], grads: &mut Grads) -> f32 {
        let cache = self.forward_with_cache(tokens);
        let seq = cache.seq;
        let d = self.cfg.d_model;
        let v = self.cfg.vocab_size;
        let nh = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let scale = 1.0 / (hd as f32).sqrt();

        // Cross-entropy loss & dlogits
        let mut total_loss = 0.0f32;
        let mut dlogits = vec![0.0f32; seq * v];
        let inv_seq = 1.0 / seq as f32;
        for t in 0..seq {
            let row = &cache.logits[t * v..(t + 1) * v];
            let mut max_l = f32::NEG_INFINITY;
            for &val in row {
                if val > max_l {
                    max_l = val;
                }
            }
            let mut sum_e = 0.0f32;
            let drows = &mut dlogits[t * v..(t + 1) * v];
            for i in 0..v {
                let e = (row[i] - max_l).exp();
                drows[i] = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e;
            for i in 0..v {
                drows[i] *= inv_s;
            }
            let tgt = targets[t];
            let p = drows[tgt].max(1e-12);
            total_loss += -p.ln();
            drows[tgt] -= 1.0;
            for i in 0..v {
                drows[i] *= inv_seq;
            }
        }

        // Backward through weight-tied LM head
        let mut d_ln_f = vec![0.0f32; seq * d];
        for t in 0..seq {
            let dl = &dlogits[t * v..(t + 1) * v];
            let xr = &cache.ln_f_out[t * d..(t + 1) * d];
            let dxr = &mut d_ln_f[t * d..(t + 1) * d];
            for tok_id in 0..v {
                let g = dl[tok_id];
                let er = &self.tok_emb[tok_id * d..(tok_id + 1) * d];
                let ger = &mut grads.tok_emb[tok_id * d..(tok_id + 1) * d];
                for i in 0..d {
                    dxr[i] += g * er[i];
                    ger[i] += g * xr[i];
                }
            }
        }

        // Backward through final RMSNorm
        let mut dx = rmsnorm_backward(
            &cache.x_final,
            &self.ln_f_g,
            &cache.ln_f_rrms,
            &d_ln_f,
            &mut grads.ln_f_g,
            seq,
            d,
        );

        // Backward through Transformer blocks in reverse order
        for l in (0..self.cfg.n_layers).rev() {
            let blk = &self.blocks[l];
            let bc = &cache.blocks[l];
            let gb = &mut grads.blocks[l];

            // FFN backward: ff_out = ff_act @ w2
            let d_ff_act = matmul_at_bt(&dx, &blk.w2, seq, d, ff);
            matmul_at_a_add(&bc.ff_act, &dx, &mut gb.w2, seq, ff, d);

            let mut d_ff_pre = vec![0.0f32; seq * ff];
            for i in 0..seq * ff {
                d_ff_pre[i] = d_ff_act[i] * silu_grad(bc.ff_pre[i]);
            }
            let d_ln2 = matmul_at_bt(&d_ff_pre, &blk.w1, seq, ff, d);
            matmul_at_a_add(&bc.ln2_out, &d_ff_pre, &mut gb.w1, seq, d, ff);

            let d_x_mid_ln2 = rmsnorm_backward(
                &bc.x_mid,
                &blk.ln2_g,
                &bc.ln2_rrms,
                &d_ln2,
                &mut gb.ln2_g,
                seq,
                d,
            );
            let mut d_x_mid = dx;
            for i in 0..seq * d {
                d_x_mid[i] += d_x_mid_ln2[i];
            }

            // Attention output projection backward
            let d_attn_ctx = matmul_at_bt(&d_x_mid, &blk.wo, seq, d, d);
            matmul_at_a_add(&bc.attn_ctx, &d_x_mid, &mut gb.wo, seq, d, d);

            let mut dq = vec![0.0f32; seq * d];
            let mut dk = vec![0.0f32; seq * d];
            let mut dv = vec![0.0f32; seq * d];

            for h in 0..nh {
                let ho = h * hd;
                for i in 0..seq {
                    let prob_row = (h * seq + i) * seq;
                    let mut dprobs = vec![0.0f32; i + 1];
                    let dout_i = i * d + ho;
                    for j in 0..=i {
                        let p = bc.attn_probs[prob_row + j];
                        let vj = j * d + ho;
                        let mut dp = 0.0f32;
                        for k_i in 0..hd {
                            let go = d_attn_ctx[dout_i + k_i];
                            dp += go * bc.v[vj + k_i];
                            dv[vj + k_i] += p * go;
                        }
                        dprobs[j] = dp;
                    }
                    // Softmax backward
                    let mut dot_pd = 0.0f32;
                    for j in 0..=i {
                        dot_pd += bc.attn_probs[prob_row + j] * dprobs[j];
                    }
                    let qi = i * d + ho;
                    for j in 0..=i {
                        let ds = bc.attn_probs[prob_row + j] * (dprobs[j] - dot_pd) * scale;
                        let kj = j * d + ho;
                        for k_i in 0..hd {
                            dq[qi + k_i] += ds * bc.k[kj + k_i];
                            dk[kj + k_i] += ds * bc.q[qi + k_i];
                        }
                    }
                }
            }

            let d_ln1_q = matmul_at_bt(&dq, &blk.wq, seq, d, d);
            matmul_at_a_add(&bc.ln1_out, &dq, &mut gb.wq, seq, d, d);
            let d_ln1_k = matmul_at_bt(&dk, &blk.wk, seq, d, d);
            matmul_at_a_add(&bc.ln1_out, &dk, &mut gb.wk, seq, d, d);
            let d_ln1_v = matmul_at_bt(&dv, &blk.wv, seq, d, d);
            matmul_at_a_add(&bc.ln1_out, &dv, &mut gb.wv, seq, d, d);

            let mut d_ln1 = vec![0.0f32; seq * d];
            for i in 0..seq * d {
                d_ln1[i] = d_ln1_q[i] + d_ln1_k[i] + d_ln1_v[i];
            }

            let d_x_in_ln1 = rmsnorm_backward(
                &bc.x_in,
                &blk.ln1_g,
                &bc.ln1_rrms,
                &d_ln1,
                &mut gb.ln1_g,
                seq,
                d,
            );
            dx = d_x_mid;
            for i in 0..seq * d {
                dx[i] += d_x_in_ln1[i];
            }
        }

        // Backward into token + positional embeddings
        for (t, &tok) in cache.tokens.iter().enumerate() {
            let src = &dx[t * d..(t + 1) * d];
            let gte = &mut grads.tok_emb[tok * d..(tok + 1) * d];
            let gpe = &mut grads.pos_emb[t * d..(t + 1) * d];
            for i in 0..d {
                gte[i] += src[i];
                gpe[i] += src[i];
            }
        }

        total_loss * inv_seq
    }

    /// Evaluates average cross-entropy loss on a sequence slice without modifying weights.
    pub fn eval_loss(&self, data: &[usize], samples: usize, seed: u64) -> f32 {
        let ctx = self.cfg.ctx_len;
        if data.len() <= ctx + 1 || samples == 0 {
            return 0.0;
        }
        let max_start = data.len() - ctx - 1;
        let mut rng = XorShift64::new(seed);
        let mut total = 0.0f32;
        for _ in 0..samples {
            let start = (rng.next_u64() as usize) % (max_start + 1);
            let cache = self.forward_with_cache(&data[start..start + ctx]);
            let targets = &data[start + 1..start + ctx + 1];
            let v = self.cfg.vocab_size;
            let mut sample_loss = 0.0f32;
            for t in 0..ctx {
                let row = &cache.logits[t * v..(t + 1) * v];
                let mut max_l = f32::NEG_INFINITY;
                for &val in row {
                    if val > max_l {
                        max_l = val;
                    }
                }
                let mut sum_e = 0.0f32;
                for &val in row {
                    sum_e += (val - max_l).exp();
                }
                let log_p = row[targets[t]] - max_l - sum_e.ln();
                sample_loss -= log_p;
            }
            total += sample_loss / ctx as f32;
        }
        total / samples as f32
    }

    /// Trains `self` with AdamW, gradient clipping, and cosine learning-rate schedule.
    pub fn train(&mut self, corpus: &str, tcfg: &TrainConfig) -> TrainReport {
        let ids = self.encode(corpus);
        let ctx = self.cfg.ctx_len;
        if ids.len() <= ctx + 2 {
            return TrainReport {
                steps_completed: 0,
                param_count: self.param_count(),
                initial_loss: 0.0,
                final_loss: 0.0,
                val_loss: 0.0,
                perplexity: 1.0,
                history: Vec::new(),
            };
        }

        // Hold out 10% tail for validation loss (when large enough).
        let split = if ids.len() > ctx * 8 {
            ids.len() * 9 / 10
        } else {
            ids.len()
        };
        let train_ids = &ids[..split];
        let val_ids = if split < ids.len() && ids.len() - split > ctx + 1 {
            &ids[split..]
        } else {
            train_ids
        };

        let n_params = self.param_count();
        let mut m = vec![0.0f32; n_params];
        let mut v_opt = vec![0.0f32; n_params];
        let mut grads = Grads::zeros(&self.cfg);
        let mut rng = XorShift64::new(tcfg.seed);

        let max_start = train_ids.len() - ctx - 1;
        let mut initial_loss = 0.0f32;
        let mut ema_loss = 0.0f32;
        let mut history = Vec::new();
        let beta1 = 0.9f32;
        let beta2 = 0.999f32;
        let eps = 1e-8f32;

        for step in 1..=tcfg.steps {
            grads.clear();
            let mut batch_loss = 0.0f32;
            for _ in 0..tcfg.batch_size {
                let start = (rng.next_u64() as usize) % (max_start + 1);
                let x = &train_ids[start..start + ctx];
                let y = &train_ids[start + 1..start + ctx + 1];
                batch_loss += self.loss_and_backward(x, y, &mut grads);
            }
            batch_loss /= tcfg.batch_size as f32;
            grads.scale(1.0 / tcfg.batch_size as f32);

            if step == 1 {
                initial_loss = batch_loss;
                ema_loss = batch_loss;
            } else {
                ema_loss = ema_loss * 0.92 + batch_loss * 0.08;
            }

            let norm = grads.global_norm();
            if norm > tcfg.grad_clip && norm.is_finite() {
                grads.scale(tcfg.grad_clip / norm);
            }

            let lr = cosine_lr(step, tcfg);
            let b1c = 1.0 - beta1.powi(step as i32);
            let b2c = 1.0 - beta2.powi(step as i32);

            // AdamW update across all parameter tensors
            let d_model = self.cfg.d_model;
            let g_slices = grads.iter_slices();
            let mut offset = 0usize;
            {
                let mut p_slices = self.param_slices_mut();
                for (ps, gs) in p_slices.iter_mut().zip(g_slices.iter()) {
                    let decay_active = ps.len() > d_model; // skip 1D RMSNorm gamma
                    for i in 0..ps.len() {
                        let g = gs[i];
                        if !g.is_finite() {
                            continue;
                        }
                        let idx = offset + i;
                        m[idx] = beta1 * m[idx] + (1.0 - beta1) * g;
                        v_opt[idx] = beta2 * v_opt[idx] + (1.0 - beta2) * g * g;
                        let m_hat = m[idx] / b1c;
                        let v_hat = v_opt[idx] / b2c;
                        let wd = if decay_active {
                            tcfg.weight_decay * ps[i]
                        } else {
                            0.0
                        };
                        ps[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + wd);
                    }
                    offset += ps.len();
                }
            }

            if tcfg.log_every > 0 && (step == 1 || step % tcfg.log_every == 0 || step == tcfg.steps) {
                history.push((step, ema_loss));
                println!(
                    "  step {:>4}/{} | lr={:.5} | loss={:.4} | ema={:.4}",
                    step, tcfg.steps, lr, batch_loss, ema_loss
                );
            }
        }

        let val_loss = self.eval_loss(val_ids, 20, tcfg.seed ^ 0x55aa);
        self.train_steps += tcfg.steps;
        self.last_loss = ema_loss;
        self.val_loss = val_loss;

        TrainReport {
            steps_completed: tcfg.steps,
            param_count: n_params,
            initial_loss,
            final_loss: ema_loss,
            val_loss,
            perplexity: val_loss.max(0.0).exp().min(9999.0),
            history,
        }
    }

    /// Generates text autoregressively from `prompt` using temperature + top-k sampling.
    pub fn generate(
        &self,
        prompt: &str,
        max_new_chars: usize,
        temperature: f32,
        top_k: usize,
        seed: u64,
    ) -> String {
        let mut ctx_ids = self.encode(prompt);
        if ctx_ids.is_empty() {
            if let Some(id) = self.char_to_id('T') {
                ctx_ids.push(id);
            } else {
                ctx_ids.push(0);
            }
        }
        let mut rng = XorShift64::new(seed.max(1));
        let mut generated = Vec::with_capacity(max_new_chars);
        let temp = temperature.max(0.05);
        let v = self.cfg.vocab_size;
        let k = top_k.clamp(1, v);

        for _ in 0..max_new_chars {
            let start = ctx_ids.len().saturating_sub(self.cfg.ctx_len);
            let window = &ctx_ids[start..];
            let cache = self.forward_with_cache(window);
            let row = &cache.logits[(cache.seq - 1) * v..cache.seq * v];

            // Collect top-k candidates
            let mut scored: Vec<(usize, f32)> = row
                .iter()
                .enumerate()
                .map(|(i, &val)| (i, val / temp))
                .collect();
            scored.sort_by(|a, b| b.1.total_cmp(&a.1));
            scored.truncate(k);

            let max_s = scored[0].1;
            let mut probs: Vec<f32> = scored.iter().map(|(_, s)| (s - max_s).exp()).collect();
            let sum_p: f32 = probs.iter().sum();
            let mut draw = rng.next_f32() * sum_p;
            let mut chosen = scored[0].0;
            for (i, p) in probs.iter_mut().enumerate() {
                draw -= *p;
                if draw <= 0.0 {
                    chosen = scored[i].0;
                    break;
                }
            }

            ctx_ids.push(chosen);
            generated.push(chosen);

            // Stop cleanly on blank line (end of GM turn).
            if generated.len() >= 20 {
                let tail = self.decode(&generated[generated.len() - 2..]);
                if tail == "\n\n" {
                    generated.truncate(generated.len() - 2);
                    break;
                }
            }
        }
        self.decode(&generated).trim().to_string()
    }

    /// Saves the model as a compact little-endian binary file with an FNV-1a checksum.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut buf: Vec<u8> = Vec::with_capacity(self.param_count() * 4 + 256);
        buf.extend_from_slice(MAGIC);
        for val in [
            self.cfg.vocab_size,
            self.cfg.ctx_len,
            self.cfg.d_model,
            self.cfg.n_heads,
            self.cfg.n_layers,
            self.cfg.d_ff,
            self.train_steps,
        ] {
            buf.extend_from_slice(&(val as u32).to_le_bytes());
        }
        buf.extend_from_slice(&self.last_loss.to_le_bytes());
        buf.extend_from_slice(&self.val_loss.to_le_bytes());

        let vocab_bytes: String = self.vocab.iter().collect();
        let vb = vocab_bytes.as_bytes();
        buf.extend_from_slice(&(vb.len() as u32).to_le_bytes());
        buf.extend_from_slice(vb);

        for s in self.param_slices() {
            for &x in s {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }

        let checksum = fnv1a_bytes(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());

        let mut f = File::create(path)?;
        f.write_all(&buf)?;
        f.flush()
    }

    /// Loads a checksummed binary checkpoint saved by [`MiniGpt::save_to_file`].
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let mut buf = Vec::new();
        File::open(path)?.read_to_end(&mut buf)?;
        if buf.len() < 8 + 7 * 4 + 8 + 4 + 8 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "lm checkpoint too short"));
        }
        let body_len = buf.len() - 8;
        let expected_sum = u64::from_le_bytes(buf[body_len..].try_into().unwrap());
        let actual_sum = fnv1a_bytes(&buf[..body_len]);
        if actual_sum != expected_sum {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "lm checkpoint checksum mismatch"));
        }
        if &buf[..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid lm checkpoint magic"));
        }

        let mut cur = 8usize;
        let read_u32 = |pos: &mut usize| -> io::Result<usize> {
            if *pos + 4 > body_len {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated header"));
            }
            let v = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().unwrap()) as usize;
            *pos += 4;
            Ok(v)
        };
        let vocab_size = read_u32(&mut cur)?;
        let ctx_len = read_u32(&mut cur)?;
        let d_model = read_u32(&mut cur)?;
        let n_heads = read_u32(&mut cur)?;
        let n_layers = read_u32(&mut cur)?;
        let d_ff = read_u32(&mut cur)?;
        let train_steps = read_u32(&mut cur)?;

        if cur + 8 > body_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated losses"));
        }
        let last_loss = f32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap());
        cur += 4;
        let val_loss = f32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap());
        cur += 4;
        let vb_len = read_u32(&mut cur)?;
        if cur + vb_len > body_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated vocab"));
        }
        let vocab_str = std::str::from_utf8(&buf[cur..cur + vb_len])
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid vocab utf8"))?;
        let vocab: Vec<char> = vocab_str.chars().collect();
        cur += vb_len;

        if vocab.len() != vocab_size || n_heads == 0 || d_model % n_heads != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid lm config"));
        }

        let cfg = TransformerConfig {
            vocab_size,
            ctx_len,
            d_model,
            n_heads,
            n_layers,
            d_ff,
        };
        let mut model = Self::new(cfg, vocab, 1);
        model.train_steps = train_steps;
        model.last_loss = last_loss;
        model.val_loss = val_loss;

        for slice in model.param_slices_mut() {
            for val in slice.iter_mut() {
                if cur + 4 > body_len {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "truncated weights"));
                }
                *val = f32::from_le_bytes(buf[cur..cur + 4].try_into().unwrap());
                cur += 4;
            }
        }
        if cur != body_len {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "trailing bytes in lm checkpoint"));
        }
        Ok(model)
    }

    fn param_slices(&self) -> Vec<&[f32]> {
        let mut out = vec![
            self.tok_emb.as_slice(),
            self.pos_emb.as_slice(),
            self.ln_f_g.as_slice(),
        ];
        for b in &self.blocks {
            out.push(&b.ln1_g);
            out.push(&b.wq);
            out.push(&b.wk);
            out.push(&b.wv);
            out.push(&b.wo);
            out.push(&b.ln2_g);
            out.push(&b.w1);
            out.push(&b.w2);
        }
        out
    }

    fn param_slices_mut(&mut self) -> Vec<&mut [f32]> {
        let mut out = vec![
            self.tok_emb.as_mut_slice(),
            self.pos_emb.as_mut_slice(),
            self.ln_f_g.as_mut_slice(),
        ];
        for b in &mut self.blocks {
            out.push(&mut b.ln1_g);
            out.push(&mut b.wq);
            out.push(&mut b.wk);
            out.push(&mut b.wv);
            out.push(&mut b.wo);
            out.push(&mut b.ln2_g);
            out.push(&mut b.w1);
            out.push(&mut b.w2);
        }
        out
    }
}

fn cosine_lr(step: usize, cfg: &TrainConfig) -> f32 {
    if cfg.warmup_steps > 0 && step <= cfg.warmup_steps {
        return cfg.learning_rate * (step as f32 / cfg.warmup_steps as f32);
    }
    let decay_steps = cfg.steps.saturating_sub(cfg.warmup_steps).max(1) as f32;
    let progress = ((step - cfg.warmup_steps) as f32 / decay_steps).clamp(0.0, 1.0);
    let cos = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
    cfg.min_lr + (cfg.learning_rate - cfg.min_lr) * cos
}

fn rmsnorm_forward(x: &[f32], g: &[f32], seq: usize, d: usize) -> (Vec<f32>, Vec<f32>) {
    let mut out = vec![0.0f32; seq * d];
    let mut rrms = vec![0.0f32; seq];
    let eps = 1e-5f32;
    for t in 0..seq {
        let xr = &x[t * d..(t + 1) * d];
        let mut ms = 0.0f32;
        for &val in xr {
            ms += val * val;
        }
        let r = 1.0 / (ms / d as f32 + eps).sqrt();
        rrms[t] = r;
        let or = &mut out[t * d..(t + 1) * d];
        for i in 0..d {
            or[i] = xr[i] * r * g[i];
        }
    }
    (out, rrms)
}

fn rmsnorm_backward(
    x: &[f32],
    g: &[f32],
    rrms: &[f32],
    dout: &[f32],
    dg: &mut [f32],
    seq: usize,
    d: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0f32; seq * d];
    let inv_d = 1.0 / d as f32;
    for t in 0..seq {
        let xr = &x[t * d..(t + 1) * d];
        let dr = &dout[t * d..(t + 1) * d];
        let dxr = &mut dx[t * d..(t + 1) * d];
        let r = rrms[t];
        let mut dot = 0.0f32;
        for i in 0..d {
            let x_hat = xr[i] * r;
            dg[i] += dr[i] * x_hat;
            dot += dr[i] * g[i] * x_hat;
        }
        let coeff = dot * inv_d;
        for i in 0..d {
            let x_hat = xr[i] * r;
            dxr[i] = r * (dr[i] * g[i] - x_hat * coeff);
        }
    }
    dx
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn silu_grad(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s + x * s * (1.0 - s)
}

fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
    c
}

/// Computes `dA = dC @ B^T` where `dC: [m, n]`, `B: [k, n]`.
fn matmul_at_bt(dc: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut da = vec![0.0f32; m * k];
    for i in 0..m {
        let d_row = &dc[i * n..(i + 1) * n];
        let da_row = &mut da[i * k..(i + 1) * k];
        for p in 0..k {
            let b_row = &b[p * n..(p + 1) * n];
            let mut sum = 0.0f32;
            for j in 0..n {
                sum += d_row[j] * b_row[j];
            }
            da_row[p] = sum;
        }
    }
    da
}

/// Accumulates `dB += A^T @ dC` where `A: [m, k]`, `dC: [m, n]`.
fn matmul_at_a_add(a: &[f32], dc: &[f32], db: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let d_row = &dc[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            let db_row = &mut db[p * n..(p + 1) * n];
            for j in 0..n {
                db_row[j] += av * d_row[j];
            }
        }
    }
}

fn init_matrix(len: usize, scale: f32, rng: &mut XorShift64) -> Vec<f32> {
    (0..len)
        .map(|_| {
            // Simple centered pseudo-normal via sum of 3 uniforms
            let u = (rng.next_f32() + rng.next_f32() + rng.next_f32()) - 1.5;
            u * scale * 2.0
        })
        .collect()
}

fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3u64);
    }
    h
}

#[derive(Debug, Clone)]
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9e37_79b9_7f4a_7c15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analytical_gradients_match_finite_differences() {
        let vocab: Vec<char> = "abcdef \n".chars().collect();
        let cfg = TransformerConfig {
            vocab_size: vocab.len(),
            ctx_len: 4,
            d_model: 8,
            n_heads: 2,
            n_layers: 1,
            d_ff: 12,
        };
        let mut model = MiniGpt::new(cfg.clone(), vocab, 7);
        let x = vec![0, 1, 2, 3];
        let y = vec![1, 2, 3, 4];

        let mut grads = Grads::zeros(&cfg);
        let _loss = model.loss_and_backward(&x, &y, &mut grads);

        let eps = 1e-3f32;
        // Spot-check tok_emb, wq, wo, w1, w2, ln1_g, ln_f_g
        let checks: Vec<(&str, usize, usize, f32)> = vec![
            ("tok_emb", 0, 1, grads.tok_emb[1]),
            ("pos_emb", 1, 2, grads.pos_emb[2]),
            ("ln_f_g", 2, 3, grads.ln_f_g[3]),
            ("wq", 3, 5, grads.blocks[0].wq[5]),
            ("w1", 4, 7, grads.blocks[0].w1[7]),
            ("w2", 5, 4, grads.blocks[0].w2[4]),
            ("ln1_g", 6, 2, grads.blocks[0].ln1_g[2]),
        ];

        for (name, which, idx, ana) in checks {
            let mut g_dummy = Grads::zeros(&cfg);
            let orig = match which {
                0 => { let v = model.tok_emb[idx]; model.tok_emb[idx] = v + eps; v }
                1 => { let v = model.pos_emb[idx]; model.pos_emb[idx] = v + eps; v }
                2 => { let v = model.ln_f_g[idx]; model.ln_f_g[idx] = v + eps; v }
                3 => { let v = model.blocks[0].wq[idx]; model.blocks[0].wq[idx] = v + eps; v }
                4 => { let v = model.blocks[0].w1[idx]; model.blocks[0].w1[idx] = v + eps; v }
                5 => { let v = model.blocks[0].w2[idx]; model.blocks[0].w2[idx] = v + eps; v }
                _ => { let v = model.blocks[0].ln1_g[idx]; model.blocks[0].ln1_g[idx] = v + eps; v }
            };
            let lp = model.loss_and_backward(&x, &y, &mut g_dummy);
            match which {
                0 => model.tok_emb[idx] = orig - eps,
                1 => model.pos_emb[idx] = orig - eps,
                2 => model.ln_f_g[idx] = orig - eps,
                3 => model.blocks[0].wq[idx] = orig - eps,
                4 => model.blocks[0].w1[idx] = orig - eps,
                5 => model.blocks[0].w2[idx] = orig - eps,
                _ => model.blocks[0].ln1_g[idx] = orig - eps,
            }
            let lm = model.loss_and_backward(&x, &y, &mut g_dummy);
            match which {
                0 => model.tok_emb[idx] = orig,
                1 => model.pos_emb[idx] = orig,
                2 => model.ln_f_g[idx] = orig,
                3 => model.blocks[0].wq[idx] = orig,
                4 => model.blocks[0].w1[idx] = orig,
                5 => model.blocks[0].w2[idx] = orig,
                _ => model.blocks[0].ln1_g[idx] = orig,
            }
            let num = (lp - lm) / (2.0 * eps);
            let diff = (ana - num).abs();
            let tol = 5e-3f32.max(num.abs() * 0.05);
            assert!(
                diff <= tol,
                "gradient mismatch for {name}[{idx}]: analytical={ana:.6}, numerical={num:.6}, diff={diff:.6}"
            );
        }
    }

    #[test]
    fn training_lowers_loss_and_checkpoint_roundtrips_with_checksum() {
        let corpus = "Player: I enter the tavern.\nGM: Warm hearthlight welcomes you.\n".repeat(4);
        let cfg = TransformerConfig {
            vocab_size: 0,
            ctx_len: 16,
            d_model: 16,
            n_heads: 2,
            n_layers: 1,
            d_ff: 32,
        };
        let mut model = MiniGpt::from_corpus(&corpus, cfg, 42);
        let report = model.train(
            &corpus,
            &TrainConfig {
                steps: 60,
                batch_size: 2,
                learning_rate: 1.5e-2,
                min_lr: 3e-3,
                warmup_steps: 5,
                weight_decay: 0.0,
                grad_clip: 1.0,
                seed: 9,
                log_every: 0,
            },
        );
        assert!(
            report.final_loss < report.initial_loss,
            "expected loss to drop: {} -> {}",
            report.initial_loss,
            report.final_loss
        );

        let sample = model.generate("Player: I enter", 24, 0.7, 5, 123);
        assert!(!sample.is_empty());

        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_lm_test_{}.bin",
            std::process::id()
        ));
        model.save_to_file(&path).expect("save lm");
        let loaded = MiniGpt::load_from_file(&path).expect("load lm");
        assert_eq!(loaded.param_count(), model.param_count());
        assert_eq!(loaded.train_steps, model.train_steps);

        // Tampering fails checksum validation.
        let mut bytes = fs::read(&path).unwrap();
        let last = bytes.len() / 2;
        bytes[last] ^= 0xff;
        fs::write(&path, bytes).unwrap();
        assert!(MiniGpt::load_from_file(&path).is_err());
        let _ = fs::remove_file(&path);
    }
}
