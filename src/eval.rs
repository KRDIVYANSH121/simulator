//! Offline deterministic roleplay & graph-recall benchmark suite (`--eval`).

use std::time::Instant;

use crate::chat::ChatbotEngine;
use crate::memory::EdgeKind;

/// Aggregated metrics produced by [`run_eval`].
#[derive(Debug, Clone)]
pub struct EvalReport {
    pub query_count: usize,
    pub recall_at_1: f64,
    pub recall_at_3: f64,
    pub recall_at_5: f64,
    pub mrr: f64,
    pub memory_passed: usize,
    pub memory_total: usize,
    pub contradiction_passed: usize,
    pub contradiction_total: usize,
    pub coref_passed: usize,
    pub coref_total: usize,
    pub abstention_passed: usize,
    pub abstention_total: usize,
    pub elapsed_ms: f64,
}

impl EvalReport {
    pub fn format(&self) -> String {
        format!(
            "\
=== graph-chat-rs Offline RP Benchmark ===
Lore Retrieval ({} queries):
  Recall@1: {:5.1}%
  Recall@3: {:5.1}%
  Recall@5: {:5.1}%
  MRR:      {:5.3}
RP Continuity & Safety Checks:
  Character / Inventory Memory: {}/{} ({:.1}%)
  NPC Disposition & Conflicts:  {}/{} ({:.1}%)
  Coreference Resolution:       {}/{} ({:.1}%)
  Honest Abstention (OOV):      {}/{} ({:.1}%)
Elapsed: {:.1} ms",
            self.query_count,
            self.recall_at_1 * 100.0,
            self.recall_at_3 * 100.0,
            self.recall_at_5 * 100.0,
            self.mrr,
            self.memory_passed,
            self.memory_total,
            pct(self.memory_passed, self.memory_total),
            self.contradiction_passed,
            self.contradiction_total,
            pct(self.contradiction_passed, self.contradiction_total),
            self.coref_passed,
            self.coref_total,
            pct(self.coref_passed, self.coref_total),
            self.abstention_passed,
            self.abstention_total,
            pct(self.abstention_passed, self.abstention_total),
            self.elapsed_ms
        )
    }
}

fn pct(pass: usize, total: usize) -> f64 {
    if total == 0 {
        100.0
    } else {
        (pass as f64 / total as f64) * 100.0
    }
}

/// Runs the repeatable offline roleplay & retrieval benchmark suite.
pub fn run_eval() -> EvalReport {
    let start = Instant::now();
    let engine = ChatbotEngine::from_builtin();

    // 1. Lore retrieval benchmark (Recall@1/3/5 + MRR)
    let lore_cases: &[(&str, &str)] = &[
        ("Lantern and Anchor Tavern hearthlight", "lantern and anchor"),
        ("Mara Voss ledger missing caravans", "mara voss"),
        ("Briarwood Forest silver mist cairns", "briarwood forest"),
        ("Iron Citadel basalt cliffs vanguard", "iron citadel"),
        ("Sunken Ruins of Vael bronze bell", "sunken ruins of vael"),
        ("Starlight Market dusk silk cloaks", "starlight market"),
        ("Obsidian Spire northern ridge static", "obsidian spire"),
        ("Cinder Harbor smugglers midnight tide", "cinder harbor"),
        ("Quiet Archive salt-stained ledgers", "quiet archive"),
        ("Orbital Relay Seven docking bay", "orbital relay seven"),
        ("Brass Compass buried star-rune needle", "brass compass"),
        ("Cipher Key bronze disc lunar teeth", "cipher key"),
    ];

    let mut r1 = 0usize;
    let mut r3 = 0usize;
    let mut r5 = 0usize;
    let mut rr_sum = 0.0_f64;

    for &(query, needle) in lore_cases {
        let hits = engine.model.score_query(query, 5);
        let rank_opt = hits
            .iter()
            .position(|(_, doc)| doc.text.to_lowercase().contains(needle))
            .map(|i| i + 1);
        if let Some(rank) = rank_opt {
            if rank <= 1 {
                r1 += 1;
            }
            if rank <= 3 {
                r3 += 1;
            }
            if rank <= 5 {
                r5 += 1;
            }
            rr_sum += 1.0 / rank as f64;
        }
    }

    let n = lore_cases.len() as f64;

    // 2. Character & inventory memory checks
    let mut mem_pass = 0usize;
    let mem_total = 4usize;
    {
        let mut e = ChatbotEngine::from_builtin();
        e.respond("My name is Lira and I am a ranger");
        e.respond("I enter the Lantern and Anchor Tavern");
        e.respond("I pick up a brass lantern");
        e.respond("I pick up a silver ring");
        e.respond("I drop the silver ring");

        let who = e.respond("Who am I?").reply.to_lowercase();
        if who.contains("lira") && who.contains("ranger") {
            mem_pass += 1;
        }
        let inv = e.respond("What is in my inventory?").reply.to_lowercase();
        if inv.contains("brass lantern") && !inv.contains("silver ring") {
            mem_pass += 1;
        }
        let where_now = e.respond("Where am I?").reply.to_lowercase();
        if where_now.contains("lantern and anchor") {
            mem_pass += 1;
        }
        e.teach_fact("The emerald signet opens the harbor cellar.");
        let taught = e.respond("What opens the harbor cellar?").reply.to_lowercase();
        if taught.contains("emerald signet") {
            mem_pass += 1;
        }
    }

    // 3. NPC disposition & canon contradiction checks
    let mut contra_pass = 0usize;
    let contra_total = 3usize;
    {
        let mut e = ChatbotEngine::from_builtin();
        e.respond("I meet Mara Voss at the Lantern and Anchor Tavern.");
        e.respond("Mara Voss trusts me.");
        if e.graph.npc_disposition("Mara Voss").map(|(s, _)| s) == Some("allied") {
            contra_pass += 1;
        }
        let hostile_resp = e.respond("Mara Voss hates me.");
        if e.graph.npc_disposition("Mara Voss").map(|(s, _)| s) == Some("hostile") {
            contra_pass += 1;
        }
        if hostile_resp.reply.contains("Canon update:")
            && e.graph.edges().iter().any(|ed| ed.kind == EdgeKind::Contradicts)
        {
            contra_pass += 1;
        }
    }

    // 4. Coreference resolution checks
    let mut coref_pass = 0usize;
    let coref_total = 2usize;
    {
        let mut e = ChatbotEngine::from_builtin();
        e.respond("I talk to Mara Voss");
        let (res1, _) = e.resolve_coreferences("I ask her about rumors");
        if res1.contains("Mara Voss") {
            coref_pass += 1;
        }
        e.respond("I pick up the Brass Compass");
        let (res2, _) = e.resolve_coreferences("I examine it closely");
        if res2.to_lowercase().contains("brass compass") {
            coref_pass += 1;
        }
    }

    // 5. Honest abstention (OOV nonsense) checks
    let mut abs_pass = 0usize;
    let abs_total = 2usize;
    {
        let mut e = ChatbotEngine::from_builtin();
        let r1_abs = e.respond("What do you know about zqxjkwv florb?");
        if r1_abs.confidence < 0.2 {
            abs_pass += 1;
        }
        let r2_abs = e.respond("blorptang quxiborn?");
        if r2_abs.confidence < 0.2 && r2_abs.mode == "fallback" {
            abs_pass += 1;
        }
    }

    EvalReport {
        query_count: lore_cases.len(),
        recall_at_1: r1 as f64 / n,
        recall_at_3: r3 as f64 / n,
        recall_at_5: r5 as f64 / n,
        mrr: rr_sum / n,
        memory_passed: mem_pass,
        memory_total: mem_total,
        contradiction_passed: contra_pass,
        contradiction_total: contra_total,
        coref_passed: coref_pass,
        coref_total: coref_total,
        abstention_passed: abs_pass,
        abstention_total: abs_total,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_suite_runs_fast_with_strong_metrics() {
        let report = run_eval();
        assert!(report.recall_at_1 >= 0.8, "R@1 too low: {}", report.recall_at_1);
        assert!(report.recall_at_5 >= 0.95, "R@5 too low: {}", report.recall_at_5);
        assert!(report.mrr >= 0.85, "MRR too low: {}", report.mrr);
        assert_eq!(report.memory_passed, report.memory_total);
        assert_eq!(report.contradiction_passed, report.contradiction_total);
        assert_eq!(report.coref_passed, report.coref_total);
        assert_eq!(report.abstention_passed, report.abstention_total);
        assert!(report.format().contains("Recall@1:"));
    }
}
