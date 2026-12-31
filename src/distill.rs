//! Sarvam AI teacher-to-student distillation layer (pure Rust `std` + system `curl`).
//!
//! Calls Sarvam's `/v2/chat/completions` API when `SARVAM_API_KEY` is configured,
//! appends every `(prompt, reply)` exchange to local JSONL + plain-text training
//! corpora (`training/sarvam_distill.jsonl` and `training/sarvam_distill.txt`),
//! and feeds those datasets directly into [`crate::transformer::MiniGpt`] and the
//! local Graph-RAG memory so the simulator can operate independently offline.
//!
//! The API key is read strictly from `SARVAM_API_KEY` and passed to `curl` over
//! stdin (`-K -`) so it never appears on command lines, logs, or saved files.

use std::collections::HashSet;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_SARVAM_ENDPOINT: &str = "https://api.sarvam.ai/v2/chat/completions";
pub const DEFAULT_SARVAM_MODEL: &str = "sarvam-105b-conversations";
pub const DEFAULT_DISTILL_JSONL_PATH: &str = "training/sarvam_distill.jsonl";
pub const DEFAULT_DISTILL_TXT_PATH: &str = "training/sarvam_distill.txt";
pub const SARVAM_ENV_VAR: &str = "SARVAM_API_KEY";

/// Controls when the optional Sarvam teacher API is consulted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TeacherMode {
    /// Never call Sarvam; run 100% offline on local Graph-RAG + `MiniGpt`.
    Off,
    /// Only call Sarvam via explicit `/teacher` or `--sarvam` requests (default).
    #[default]
    OnDemand,
    /// Try local Graph-RAG first; ask Sarvam when local confidence is low and distill the reply.
    Fallback,
    /// Use Sarvam as the live GM while available, logging & teaching every turn for offline independence.
    Auto,
}

impl TeacherMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            TeacherMode::Off => "off",
            TeacherMode::OnDemand => "on-demand",
            TeacherMode::Fallback => "fallback",
            TeacherMode::Auto => "auto",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" | "offline" | "none" | "disabled" => Some(TeacherMode::Off),
            "on-demand" | "ondemand" | "manual" | "on" => Some(TeacherMode::OnDemand),
            "fallback" | "low-conf" | "hybrid" => Some(TeacherMode::Fallback),
            "auto" | "teacher" | "distill" => Some(TeacherMode::Auto),
            _ => None,
        }
    }
}

/// A single teacher-generated roleplay exchange saved for offline distillation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistillExample {
    pub timestamp_unix: u64,
    pub scene: String,
    pub model: String,
    pub prompt: String,
    pub reply: String,
    pub context_summary: String,
}

/// Summary statistics for the local distillation dataset.
#[derive(Debug, Clone, Default)]
pub struct DistillStats {
    pub example_count: usize,
    pub unique_prompts: usize,
    pub jsonl_bytes: u64,
    pub txt_bytes: u64,
    pub models_seen: Vec<String>,
}

impl DistillStats {
    pub fn format_summary(&self, jsonl_path: &Path, txt_path: &Path) -> String {
        let models = if self.models_seen.is_empty() {
            "none yet".to_string()
        } else {
            self.models_seen.join(", ")
        };
        format!(
            "Distillation dataset: {} examples ({} unique prompts) | JSONL: {} ({} B) | Corpus: {} ({} B) | models: {} | SARVAM_API_KEY: {}",
            self.example_count,
            self.unique_prompts,
            jsonl_path.display(),
            self.jsonl_bytes,
            txt_path.display(),
            self.txt_bytes,
            models,
            if has_sarvam_key() { "configured" } else { "not set (offline mode)" }
        )
    }
}

/// Returns true when a non-empty `SARVAM_API_KEY` environment variable is present.
pub fn has_sarvam_key() -> bool {
    env::var(SARVAM_ENV_VAR)
        .ok()
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
}

/// Returns the configured Sarvam model (`SARVAM_MODEL` env var or default).
pub fn default_sarvam_model() -> String {
    env::var("SARVAM_MODEL")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_SARVAM_MODEL.to_string())
}

/// Builds a JSON request body for Sarvam `/v2/chat/completions`.
pub fn build_chat_request_json(
    model: &str,
    system_prompt: &str,
    user_prompt: &str,
    max_tokens: usize,
    temperature: f32,
) -> String {
    let temp = temperature.clamp(0.0, 1.5);
    format!(
        "{{\"model\":\"{}\",\"messages\":[{{\"role\":\"system\",\"content\":\"{}\"}},{{\"role\":\"user\",\"content\":\"{}\"}}],\"max_tokens\":{},\"temperature\":{:.2}}}",
        json_escape(model),
        json_escape(system_prompt),
        json_escape(user_prompt),
        max_tokens.clamp(64, 1024),
        temp
    )
}

/// Calls Sarvam AI's `/v2/chat/completions` endpoint using system `curl`.
///
/// Passes the subscription key via `curl -K -` stdin so the secret is never
/// exposed in process arguments.
pub fn call_sarvam(
    user_prompt: &str,
    system_prompt: &str,
    model: &str,
    max_tokens: usize,
    temperature: f32,
) -> Result<String, String> {
    let api_key = env::var(SARVAM_ENV_VAR)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
        .ok_or_else(|| {
            "SARVAM_API_KEY is not set. Add it to your environment to query Sarvam AI, or use the offline local model (/lm or normal chat).".to_string()
        })?;

    if api_key.contains('\n') || api_key.contains('\r') || api_key.contains('"') {
        return Err("SARVAM_API_KEY contains invalid header characters".to_string());
    }

    let endpoint = env::var("SARVAM_ENDPOINT")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_SARVAM_ENDPOINT.to_string());
    if !endpoint.starts_with("https://api.sarvam.ai/") {
        return Err(format!(
            "blocked unexpected SARVAM_ENDPOINT \"{endpoint}\" (must start with https://api.sarvam.ai/)"
        ));
    }

    let body = build_chat_request_json(model, system_prompt, user_prompt, max_tokens, temperature);
    let curl_config = format!(
        "url = \"{endpoint}\"\nheader = \"Content-Type: application/json\"\nheader = \"Authorization: Bearer {api_key}\"\n"
    );

    let mut child = Command::new("curl")
        .args([
            "-sS",
            "--fail-with-body",
            "--connect-timeout",
            "8",
            "--max-time",
            "30",
            "-X",
            "POST",
            "-K",
            "-",
            "--data-binary",
            &body,
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to invoke curl for Sarvam API: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(curl_config.as_bytes())
            .map_err(|e| format!("failed to write curl auth config: {e}"))?;
    }

    let output = child
        .wait_with_output()
        .map_err(|e| format!("failed waiting for curl: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    if !output.status.success() {
        if let Some(err_msg) = extract_error_message(&stdout) {
            return Err(format!("Sarvam API error: {err_msg}"));
        }
        let detail = if !stderr.trim().is_empty() {
            stderr.trim()
        } else {
            stdout.trim()
        };
        let clipped: String = detail.chars().take(240).collect();
        return Err(format!("Sarvam API request failed: {clipped}"));
    }

    extract_sarvam_reply(&stdout)
}

/// Extracts `choices[0].message.content` from a Sarvam OpenAI-compatible JSON response.
pub fn extract_sarvam_reply(json: &str) -> Result<String, String> {
    if let Some(err_msg) = extract_error_message(json) {
        return Err(format!("Sarvam API error: {err_msg}"));
    }
    let choices_pos = json
        .find("\"choices\"")
        .ok_or_else(|| "Sarvam response missing \"choices\" field".to_string())?;
    let after_choices = &json[choices_pos..];
    let msg_pos = after_choices
        .find("\"message\"")
        .map(|p| &after_choices[p..])
        .unwrap_or(after_choices);
    let content = find_json_string_field(msg_pos, "content")
        .ok_or_else(|| "Sarvam response missing choices[0].message.content".to_string())?;
    let trimmed = content.trim().to_string();
    if trimmed.is_empty() {
        return Err("Sarvam returned an empty reply".to_string());
    }
    Ok(trimmed)
}

fn extract_error_message(json: &str) -> Option<String> {
    let err_pos = json.find("\"error\"")?;
    let slice = &json[err_pos..];
    find_json_string_field(slice, "message")
        .or_else(|| find_json_string_field(slice, "code"))
}

/// Appends a teacher-student example to both the JSONL archive and the `Player:/GM:` corpus.
/// Skips exact duplicate `(prompt, reply)` pairs. Returns `Ok(true)` if newly appended.
pub fn record_distill_example(
    jsonl_path: &Path,
    txt_path: &Path,
    example: &DistillExample,
) -> io::Result<bool> {
    let prompt_clean = collapse_single_line(&example.prompt);
    let reply_clean = collapse_single_line(&example.reply);
    if prompt_clean.is_empty() || reply_clean.is_empty() {
        return Ok(false);
    }

    ensure_parent_dir(jsonl_path)?;
    ensure_parent_dir(txt_path)?;

    let jsonl_line = format!(
        "{{\"ts\":{},\"scene\":\"{}\",\"model\":\"{}\",\"prompt\":\"{}\",\"reply\":\"{}\",\"context\":\"{}\"}}",
        example.timestamp_unix,
        json_escape(&example.scene),
        json_escape(&example.model),
        json_escape(&prompt_clean),
        json_escape(&reply_clean),
        json_escape(&collapse_single_line(&example.context_summary)),
    );

    if let Ok(existing) = fs::read_to_string(jsonl_path) {
        let p_key = format!("\"prompt\":\"{}\"", json_escape(&prompt_clean));
        let r_key = format!("\"reply\":\"{}\"", json_escape(&reply_clean));
        if existing
            .lines()
            .any(|line| line.contains(&p_key) && line.contains(&r_key))
        {
            return Ok(false);
        }
    }

    let mut jf = OpenOptions::new()
        .create(true)
        .append(true)
        .open(jsonl_path)?;
    writeln!(jf, "{jsonl_line}")?;
    jf.flush()?;

    let mut tf = OpenOptions::new()
        .create(true)
        .append(true)
        .open(txt_path)?;
    writeln!(tf, "Player: {prompt_clean}\nGM: {reply_clean}\n")?;
    tf.flush()?;

    Ok(true)
}

/// Reads the accumulated plain-text `Player: ... / GM: ...` distillation corpus if present.
pub fn load_distill_corpus(txt_path: &Path) -> String {
    fs::read_to_string(txt_path).unwrap_or_default()
}

/// Computes summary stats for the accumulated distillation dataset.
pub fn distill_stats(jsonl_path: &Path, txt_path: &Path) -> DistillStats {
    let mut stats = DistillStats {
        jsonl_bytes: fs::metadata(jsonl_path).map(|m| m.len()).unwrap_or(0),
        txt_bytes: fs::metadata(txt_path).map(|m| m.len()).unwrap_or(0),
        ..DistillStats::default()
    };
    let Ok(raw) = fs::read_to_string(jsonl_path) else {
        return stats;
    };
    let mut prompts = HashSet::new();
    let mut models = HashSet::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        stats.example_count += 1;
        if let Some(p) = find_json_string_field(t, "prompt") {
            prompts.insert(p.to_lowercase());
        }
        if let Some(m) = find_json_string_field(t, "model") {
            if !m.is_empty() {
                models.insert(m);
            }
        }
    }
    stats.unique_prompts = prompts.len();
    let mut model_list: Vec<String> = models.into_iter().collect();
    model_list.sort();
    stats.models_seen = model_list;
    stats
}

pub fn unix_timestamp_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn ensure_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

fn collapse_single_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Escapes a Rust `&str` as a JSON string value (without surrounding quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            other => out.push(other),
        }
    }
    out
}

/// Finds `"field": "value"` in a JSON object slice and unescapes the string value.
pub fn find_json_string_field(json: &str, field: &str) -> Option<String> {
    let needle = format!("\"{field}\"");
    let mut search_from = 0usize;
    while let Some(rel) = json[search_from..].find(&needle) {
        let after_key = search_from + rel + needle.len();
        let rest = json[after_key..].trim_start();
        if let Some(after_colon) = rest.strip_prefix(':') {
            let val = after_colon.trim_start();
            if val.starts_with('"') {
                return parse_json_string(&val[1..]);
            }
            if val.starts_with("null") {
                return None;
            }
        }
        search_from = after_key;
    }
    None
}

fn parse_json_string(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000c}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_pair(tag: &str) -> (PathBuf, PathBuf) {
        let base = env::temp_dir().join(format!(
            "graph_chat_rs_distill_{}_{}",
            tag,
            std::process::id()
        ));
        (base.with_extension("jsonl"), base.with_extension("txt"))
    }

    #[test]
    fn request_json_escapes_special_chars() {
        let body = build_chat_request_json(
            "sarvam-105b-conversations",
            "Line 1\n\"quoted\"",
            "I say \\hello\\ to the guard.",
            256,
            0.7,
        );
        assert!(body.contains("\"model\":\"sarvam-105b-conversations\""));
        assert!(body.contains("Line 1\\n\\\"quoted\\\""));
        assert!(body.contains("\\\\hello\\\\"));
        assert!(body.contains("\"max_tokens\":256"));
    }

    #[test]
    fn extract_sarvam_reply_handles_escapes_and_errors() {
        let ok_json = r#"{"id":"1","choices":[{"index":0,"message":{"role":"assistant","content":"Rain taps the glass.\n\"Welcome,\" she says."}}]}"#;
        let reply = extract_sarvam_reply(ok_json).expect("valid reply");
        assert_eq!(reply, "Rain taps the glass.\n\"Welcome,\" she says.");

        let err_json = r#"{"error":{"message":"invalid subscription key","code":"invalid_api_key"}}"#;
        let err = extract_sarvam_reply(err_json).unwrap_err();
        assert!(err.contains("invalid subscription key"));
    }

    #[test]
    fn record_distill_example_appends_dedups_and_counts() {
        let (jsonl, txt) = temp_pair("dedup");
        let _ = fs::remove_file(&jsonl);
        let _ = fs::remove_file(&txt);

        let ex = DistillExample {
            timestamp_unix: 100,
            scene: "social".to_string(),
            model: "sarvam-105b-conversations".to_string(),
            prompt: "I greet the tavern keeper.".to_string(),
            reply: "She smiles warmly and slides a pewter mug across the oak bar.".to_string(),
            context_summary: "scene=social".to_string(),
        };
        assert!(record_distill_example(&jsonl, &txt, &ex).unwrap());
        // Exact duplicate is ignored.
        assert!(!record_distill_example(&jsonl, &txt, &ex).unwrap());

        let ex2 = DistillExample {
            timestamp_unix: 101,
            prompt: "I ask about the harbor fog.".to_string(),
            reply: "\"Smugglers love this weather,\" she whispers.".to_string(),
            ..ex.clone()
        };
        assert!(record_distill_example(&jsonl, &txt, &ex2).unwrap());

        let stats = distill_stats(&jsonl, &txt);
        assert_eq!(stats.example_count, 2);
        assert_eq!(stats.unique_prompts, 2);
        assert_eq!(stats.models_seen, vec!["sarvam-105b-conversations"]);
        let corpus = load_distill_corpus(&txt);
        assert!(corpus.contains("Player: I greet the tavern keeper.\nGM: She smiles warmly"));
        assert!(corpus.contains("Player: I ask about the harbor fog."));

        let _ = fs::remove_file(&jsonl);
        let _ = fs::remove_file(&txt);
    }

    #[test]
    fn teacher_mode_roundtrips_labels() {
        assert_eq!(TeacherMode::parse("off"), Some(TeacherMode::Off));
        assert_eq!(TeacherMode::parse("on-demand"), Some(TeacherMode::OnDemand));
        assert_eq!(TeacherMode::parse("fallback"), Some(TeacherMode::Fallback));
        assert_eq!(TeacherMode::parse("auto"), Some(TeacherMode::Auto));
        assert_eq!(TeacherMode::parse("unknown"), None);
    }
}
