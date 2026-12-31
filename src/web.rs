//! Localhost-only `std::net::TcpListener` server for the Gemini-inspired
//! Roleplay Studio UI and interactive world-graph explorer.
//! Zero external crates and zero external JS/CSS/CDN assets.

use std::collections::HashSet;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Duration;

use crate::chat::ChatbotEngine;
use crate::memory::NodeKind;
use crate::rules::SceneState;
use crate::slots;
use crate::webfetch::WebMode;

/// Default port for `--serve`.
pub const DEFAULT_SERVE_PORT: u16 = 7878;

const MAX_REQUEST_BYTES: usize = 2_097_152;

/// Persistent campaign file paths used by [`serve_interactive`].
#[derive(Debug, Clone)]
pub struct WebConfig {
    pub base_data_dir: PathBuf,
    pub active_slot: Option<String>,
    pub model_path: PathBuf,
    pub graph_path: PathBuf,
    pub char_path: PathBuf,
    pub ranker_path: PathBuf,
    pub novel_path: PathBuf,
}

impl WebConfig {
    fn save_engine(&self, engine: &ChatbotEngine) -> Result<(), String> {
        engine
            .save_all(&self.model_path, &self.graph_path, &self.char_path)
            .map_err(|e| format!("failed to save campaign state: {e}"))?;
        engine
            .save_stage4(&self.ranker_path)
            .map_err(|e| format!("failed to save ranker: {e}"))?;
        engine
            .save_novel(&self.novel_path)
            .map_err(|e| format!("failed to save novel index: {e}"))
    }

    fn slot_paths(
        &self,
        raw_slot: &str,
    ) -> Result<(String, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf), String> {
        let clean = slots::validate_slot_name(raw_slot)?;
        let dir = slots::slot_dir(&self.base_data_dir, &clean)?;
        let m = dir.join("model.ckpt");
        let g = dir.join("graph.db");
        let c = dir.join("character.sheet");
        let r = dir.join("ranker.model");
        let n = dir.join("novel.meta");
        Ok((clean, dir, m, g, c, r, n))
    }

    fn switch_to_slot(&mut self, clean: String, dir: PathBuf) {
        self.active_slot = Some(clean);
        self.model_path = dir.join("model.ckpt");
        self.graph_path = dir.join("graph.db");
        self.char_path = dir.join("character.sheet");
        self.ranker_path = dir.join("ranker.model");
        self.novel_path = dir.join("novel.meta");
    }
}

/// Serializes the engine's world graph and campaign metadata to JSON (pure `std`, no serde).
pub fn graph_to_json(engine: &ChatbotEngine, max_nodes: usize) -> String {
    let stats = engine.graph.stats();
    let mut nodes: Vec<_> = engine
        .graph
        .iter_nodes()
        .filter(|n| n.kind != NodeKind::Concept || max_nodes >= 400)
        .collect();
    nodes.sort_by(|a, b| {
        let kind_rank = |k: NodeKind| match k {
            NodeKind::Entity => 0,
            NodeKind::Topic => 1,
            NodeKind::Fact => 2,
            NodeKind::Turn => 3,
            NodeKind::Concept => 4,
        };
        kind_rank(a.kind)
            .cmp(&kind_rank(b.kind))
            .then_with(|| b.weight.total_cmp(&a.weight))
            .then_with(|| a.id.cmp(&b.id))
    });
    nodes.truncate(max_nodes);
    let kept: HashSet<u64> = nodes.iter().map(|n| n.id).collect();

    let mut out = String::from("{\"stats\":{");
    out.push_str(&format!(
        "\"nodes\":{},\"edges\":{},\"facts\":{},\"entities\":{},\"topics\":{},\"concepts\":{},\"turns\":{}",
        stats.node_count,
        stats.edge_count,
        stats.fact_count,
        stats.entity_count,
        stats.topic_count,
        stats.concept_count,
        stats.turn_count
    ));
    out.push_str("},\"scene\":\"");
    out.push_str(engine.rules.scene.as_str());
    out.push_str("\",\"character\":{");
    out.push_str(&format!(
        "\"name\":\"{}\",\"role\":\"{}\",\"location\":\"{}\",\"items\":{}",
        json_escape(engine.character.name.as_deref().unwrap_or("(unnamed)")),
        json_escape(engine.character.role.as_deref().unwrap_or("(unset)")),
        json_escape(engine.character.location.as_deref().unwrap_or("(unknown)")),
        engine.character.inventory.len()
    ));
    out.push_str("},\"nodes\":[");
    for (i, n) in nodes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let tags_json: Vec<String> = n
            .tags
            .iter()
            .map(|t| format!("\"{}\"", json_escape(t)))
            .collect();
        out.push_str(&format!(
            "{{\"id\":{},\"kind\":\"{}\",\"label\":\"{}\",\"content\":\"{}\",\"weight\":{:.2},\"access\":{},\"tags\":[{}]}}",
            n.id,
            n.kind.as_str(),
            json_escape(&n.label),
            json_escape(&n.content),
            n.weight,
            n.access_count,
            tags_json.join(",")
        ));
    }
    out.push_str("],\"edges\":[");
    let mut first = true;
    for e in engine.graph.edges() {
        if !kept.contains(&e.from) || !kept.contains(&e.to) {
            continue;
        }
        if !first {
            out.push(',');
        }
        first = false;
        out.push_str(&format!(
            "{{\"from\":{},\"to\":{},\"kind\":\"{}\",\"weight\":{:.2},\"reinf\":{}}}",
            e.from,
            e.to,
            e.kind.as_str(),
            e.weight,
            e.reinforcement
        ));
    }
    out.push_str("],\"npcs\":[");
    for (i, (name, disp, w)) in engine.graph.active_npc_dispositions().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"name\":\"{}\",\"disposition\":\"{}\",\"weight\":{:.2}}}",
            json_escape(name),
            disp,
            w
        ));
    }
    out.push_str("],\"quests\":[");
    for (i, (id, text)) in engine.graph.active_quests().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":{},\"text\":\"{}\"}}",
            id,
            json_escape(text)
        ));
    }
    out.push_str("],\"conflicts\":");
    out.push_str(&engine.graph.contradictions().len().to_string());
    out.push('}');
    out
}

/// Serializes the full interactive RP Studio state (character sheet, scene, graph stats,
/// NPCs, quests, contradictions, communities, reranker summary, and save slots) to JSON.
pub fn state_to_json(engine: &ChatbotEngine, config: Option<&WebConfig>) -> String {
    let stats = engine.graph.stats();
    let ch = &engine.character;
    let traits_json: Vec<String> = ch
        .traits
        .iter()
        .map(|t| format!("\"{}\"", json_escape(t)))
        .collect();
    let inv_json: Vec<String> = ch
        .inventory
        .iter()
        .map(|item| format!("\"{}\"", json_escape(item)))
        .collect();
    let explain_json: Vec<String> = engine
        .last_explanation
        .iter()
        .map(|line| format!("\"{}\"", json_escape(line)))
        .collect();

    let mut out = String::from("{");
    out.push_str(&format!(
        "\"model_summary\":\"{}\",",
        json_escape(&engine.model.summary())
    ));
    out.push_str(&format!(
        "\"ranker_summary\":\"{}\",",
        json_escape(&engine.ranker.stats_summary())
    ));
    out.push_str(&format!(
        "\"scene\":\"{}\",\"scene_hint\":\"{}\",\"web_mode\":\"{}\",",
        engine.rules.scene.as_str(),
        json_escape(engine.rules.scene.hint()),
        engine.web_mode.as_str()
    ));
    if let Some(ref novel) = engine.novel {
        let chars_json: Vec<String> = novel
            .characters
            .iter()
            .take(12)
            .map(|c| format!("\"{}\"", json_escape(&c.name)))
            .collect();
        out.push_str(&format!(
            "\"novel\":{{\"title\":\"{}\",\"slug\":\"{}\",\"total_words\":{},\"chapter_count\":{},\"starting_chapter\":{},\"active_character\":\"{}\",\"characters\":[{}]}},",
            json_escape(&novel.title),
            json_escape(&novel.slug),
            novel.total_words,
            novel.chapters.len(),
            novel.starting_chapter,
            json_escape(novel.active_character.as_deref().unwrap_or("")),
            chars_json.join(",")
        ));
    } else {
        out.push_str("\"novel\":null,");
    }
    out.push_str(&format!(
        "\"stats\":{{\"nodes\":{},\"edges\":{},\"facts\":{},\"entities\":{},\"topics\":{},\"concepts\":{},\"turns\":{}}},",
        stats.node_count,
        stats.edge_count,
        stats.fact_count,
        stats.entity_count,
        stats.topic_count,
        stats.concept_count,
        stats.turn_count
    ));
    out.push_str(&format!(
        "\"character\":{{\"name\":\"{}\",\"role\":\"{}\",\"location\":\"{}\",\"status\":\"{}\",\"hp\":{},\"max_hp\":{},\"stamina\":{},\"max_stamina\":{},\"strength\":{},\"agility\":{},\"intellect\":{},\"charisma\":{},\"traits\":[{}],\"inventory\":[{}]}},",
        json_escape(ch.name.as_deref().unwrap_or("")),
        json_escape(ch.role.as_deref().unwrap_or("")),
        json_escape(ch.location.as_deref().unwrap_or("")),
        json_escape(&ch.status),
        ch.stats.hp,
        ch.stats.max_hp,
        ch.stats.stamina,
        ch.stats.max_stamina,
        ch.stats.strength,
        ch.stats.agility,
        ch.stats.intellect,
        ch.stats.charisma,
        traits_json.join(","),
        inv_json.join(",")
    ));

    out.push_str("\"npcs\":[");
    for (i, (name, disp, w)) in engine.graph.active_npc_dispositions().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"name\":\"{}\",\"disposition\":\"{}\",\"weight\":{:.2}}}",
            json_escape(name),
            disp,
            w
        ));
    }
    out.push_str("],\"quests\":[");
    for (i, (id, text)) in engine.graph.active_quests().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("{{\"id\":{},\"text\":\"{}\"}}", id, json_escape(text)));
    }
    out.push_str("],\"contradictions\":[");
    for (i, c) in engine.graph.contradictions().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"newer_id\":{},\"older_id\":{},\"reason\":\"{}\",\"resolved_by\":\"{}\"}}",
            c.newer_id,
            c.older_id,
            json_escape(&c.reason),
            json_escape(c.resolved_by)
        ));
    }
    out.push_str("],\"communities\":[");
    for (i, com) in engine.graph.communities(2).iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let ents: Vec<String> = com
            .key_entities
            .iter()
            .map(|e| format!("\"{}\"", json_escape(e)))
            .collect();
        let sample = com.sample_fact.as_deref().unwrap_or("");
        out.push_str(&format!(
            "{{\"id\":{},\"title\":\"{}\",\"node_count\":{},\"key_entities\":[{}],\"sample_fact\":\"{}\"}}",
            com.id,
            json_escape(&com.title),
            com.node_count,
            ents.join(","),
            json_escape(sample)
        ));
    }
    out.push_str("],\"last_explanation\":[");
    out.push_str(&explain_json.join(","));
    out.push_str("],");

    if let Some(cfg) = config {
        match &cfg.active_slot {
            Some(slot) => out.push_str(&format!("\"active_slot\":\"{}\",", json_escape(slot))),
            None => out.push_str("\"active_slot\":null,"),
        }
        out.push_str("\"slots\":[");
        if let Ok(list) = slots::list_slots(&cfg.base_data_dir) {
            for (i, s) in list.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!(
                    "{{\"name\":\"{}\",\"size_bytes\":{},\"file_count\":{}}}",
                    json_escape(&s.name),
                    s.size_bytes,
                    s.file_count
                ));
            }
        }
        out.push(']');
    } else {
        out.push_str("\"active_slot\":null,\"slots\":[]");
    }

    out.push('}');
    out
}

/// Starts a blocking localhost-only HTTP server serving a read-only graph snapshot.
pub fn serve(engine: &ChatbotEngine, port: u16) -> io::Result<()> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)?;
    let snapshot_json = graph_to_json(engine, 220);

    println!("World-graph visualizer running at http://{addr}");
    println!("Press Ctrl+C to stop (localhost-only, zero external assets).");

    for stream_res in listener.incoming() {
        if let Ok(mut stream) = stream_res {
            let _ = handle_readonly_connection(&mut stream, &snapshot_json);
        }
    }
    Ok(())
}

/// Starts a blocking localhost-only HTTP server serving the interactive
/// Gemini-inspired Roleplay Studio UI and live JSON API endpoints.
pub fn serve_interactive(
    engine: &mut ChatbotEngine,
    config: &mut WebConfig,
    port: u16,
) -> io::Result<()> {
    let addr = format!("127.0.0.1:{port}");
    let listener = TcpListener::bind(&addr)?;

    let slot_desc = config
        .active_slot
        .as_deref()
        .map(|s| format!("slot '{s}'"))
        .unwrap_or_else(|| config.model_path.parent().unwrap_or_else(|| std::path::Path::new(".")).display().to_string());
    println!("graph-chat-rs Roleplay Studio running at http://{addr} ({slot_desc})");
    println!("Press Ctrl+C to stop (100% offline, localhost-only, zero external assets).");

    for stream_res in listener.incoming() {
        if let Ok(mut stream) = stream_res {
            let _ = handle_interactive_connection(&mut stream, engine, config);
        }
    }
    Ok(())
}

/// Handles a single HTTP/1.1 read-only request (extracted for unit testing).
pub fn build_http_response(request_line: &str, graph_json: &str) -> Vec<u8> {
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/");

    if method != "GET" && method != "HEAD" {
        return http_resp(
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            "Method Not Allowed",
            false,
        );
    }
    let head_only = method == "HEAD";

    match path {
        "/" | "/index.html" => http_resp(
            "200 OK",
            "text/html; charset=utf-8",
            INDEX_HTML,
            head_only,
        ),
        "/api/graph" => http_resp(
            "200 OK",
            "application/json; charset=utf-8",
            graph_json,
            head_only,
        ),
        "/api/health" => http_resp(
            "200 OK",
            "application/json; charset=utf-8",
            "{\"ok\":true,\"offline\":true}",
            head_only,
        ),
        _ => http_resp(
            "404 Not Found",
            "text/plain; charset=utf-8",
            "Not Found",
            head_only,
        ),
    }
}

/// Handles a single interactive HTTP request against `engine` and optional `config`
/// (extracted for unit testing).
pub fn handle_interactive_request(
    method: &str,
    raw_path: &str,
    body: &str,
    engine: &mut ChatbotEngine,
    config: Option<&mut WebConfig>,
) -> Vec<u8> {
    let path = raw_path.split('?').next().unwrap_or("/");
    let head_only = method == "HEAD";

    match (method, path) {
        ("GET" | "HEAD", "/" | "/index.html") => http_resp(
            "200 OK",
            "text/html; charset=utf-8",
            INDEX_HTML,
            head_only,
        ),
        ("GET" | "HEAD", "/favicon.ico") => {
            b"HTTP/1.1 204 No Content\r\nCache-Control: public, max-age=86400\r\nConnection: close\r\n\r\n".to_vec()
        }
        ("GET" | "HEAD", "/api/health") => http_resp(
            "200 OK",
            "application/json; charset=utf-8",
            "{\"ok\":true,\"offline\":true,\"interactive\":true}",
            head_only,
        ),
        ("GET" | "HEAD", "/api/graph") => {
            let json = graph_to_json(engine, 260);
            http_resp("200 OK", "application/json; charset=utf-8", &json, head_only)
        }
        ("GET" | "HEAD", "/api/state") => {
            let json = state_to_json(engine, config.as_deref());
            http_resp("200 OK", "application/json; charset=utf-8", &json, head_only)
        }
        ("GET" | "HEAD", "/api/export-dot") => {
            let dot = engine.graph.export_dot(false, false);
            http_resp_with_header(
                "200 OK",
                "text/vnd.graphviz; charset=utf-8",
                "Content-Disposition: attachment; filename=\"world.dot\"\r\n",
                &dot,
                head_only,
            )
        }
        ("POST", "/api/chat") => {
            let msg = match json_get_string(body, "message") {
                Some(s) if !s.trim().is_empty() => s.trim().to_string(),
                _ => {
                    return json_error("400 Bad Request", "missing or empty message");
                }
            };
            let json = process_chat_message(&msg, engine, config);
            http_resp("200 OK", "application/json; charset=utf-8", &json, false)
        }
        ("POST", "/api/roll") => {
            let expr = json_get_string(body, "expr")
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "d20".to_string());
            match engine.rules.roll_expr(&expr) {
                Ok(roll) => {
                    let rolls: Vec<String> = roll.rolls.iter().map(|v| v.to_string()).collect();
                    let json = format!(
                        "{{\"ok\":true,\"expr\":\"{}\",\"formatted\":\"{}\",\"total\":{},\"modifier\":{},\"rolls\":[{}]}}",
                        json_escape(&roll.expression),
                        json_escape(&roll.format()),
                        roll.total,
                        roll.modifier,
                        rolls.join(",")
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                Err(e) => json_error("400 Bad Request", &e),
            }
        }
        ("POST", "/api/scene") => {
            let raw = match json_get_string(body, "scene") {
                Some(s) => s,
                None => return json_error("400 Bad Request", "missing scene"),
            };
            match SceneState::parse(&raw) {
                Some(next) => {
                    let prev = engine.rules.set_scene(next);
                    let state = state_to_json(engine, config.as_deref());
                    let json = format!(
                        "{{\"ok\":true,\"previous\":\"{}\",\"scene\":\"{}\",\"hint\":\"{}\",\"state\":{}}}",
                        prev.as_str(),
                        next.as_str(),
                        json_escape(next.hint()),
                        state
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                None => json_error(
                    "400 Bad Request",
                    "unknown scene (use exploration|social|stealth|combat|rest)",
                ),
            }
        }
        ("POST", "/api/feedback") => {
            let positive = match json_get_bool(body, "positive") {
                Some(v) => v,
                None => return json_error("400 Bad Request", "missing boolean field 'positive'"),
            };
            match engine.submit_feedback(positive) {
                Ok(msg) => {
                    if let Some(cfg) = config.as_deref() {
                        let _ = engine.save_stage4(&cfg.ranker_path);
                    }
                    let state = state_to_json(engine, config.as_deref());
                    let json = format!(
                        "{{\"ok\":true,\"message\":\"{}\",\"state\":{}}}",
                        json_escape(&msg),
                        state
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                Err(msg) => json_error("400 Bad Request", &msg),
            }
        }
        ("POST", "/api/teach") => {
            let fact = match json_get_string(body, "fact") {
                Some(s) if !s.trim().is_empty() => s.trim().to_string(),
                _ => return json_error("400 Bad Request", "missing or empty fact"),
            };
            let node_id = engine.teach_fact(&fact);
            if let Some(cfg) = config.as_deref() {
                let _ = cfg.save_engine(engine);
            }
            let state = state_to_json(engine, config.as_deref());
            let json = format!(
                "{{\"ok\":true,\"node_id\":{},\"message\":\"Learned fact as graph node #{} and updated local model.\",\"state\":{}}}",
                node_id, node_id, state
            );
            http_resp("200 OK", "application/json; charset=utf-8", &json, false)
        }
        ("POST", "/api/save-as") => {
            let Some(cfg) = config else {
                return json_error("501 Not Implemented", "save slots unavailable in read-only mode");
            };
            let raw = match json_get_string(body, "slot") {
                Some(s) => s,
                None => return json_error("400 Bad Request", "missing slot name"),
            };
            match cfg.slot_paths(&raw) {
                Ok((clean, _dir, m, g, c, r, n)) => {
                    if let Err(e) = engine.save_all(&m, &g, &c) {
                        return json_error("500 Internal Server Error", &format!("save failed: {e}"));
                    }
                    if let Err(e) = engine.save_stage4(&r) {
                        return json_error("500 Internal Server Error", &format!("ranker save failed: {e}"));
                    }
                    if let Err(e) = engine.save_novel(&n) {
                        return json_error("500 Internal Server Error", &format!("novel save failed: {e}"));
                    }
                    let state = state_to_json(engine, Some(cfg));
                    let json = format!(
                        "{{\"ok\":true,\"slot\":\"{}\",\"message\":\"Saved campaign snapshot to slot '{}'.\",\"state\":{}}}",
                        json_escape(&clean),
                        json_escape(&clean),
                        state
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                Err(e) => json_error("400 Bad Request", &e),
            }
        }
        ("POST", "/api/load-slot") => {
            let Some(cfg) = config else {
                return json_error("501 Not Implemented", "save slots unavailable in read-only mode");
            };
            let raw = match json_get_string(body, "slot") {
                Some(s) => s,
                None => return json_error("400 Bad Request", "missing slot name"),
            };
            match cfg.slot_paths(&raw) {
                Ok((clean, dir, m, g, c, r, n)) => {
                    if !dir.is_dir() || (!m.is_file() && !g.is_file()) {
                        return json_error("404 Not Found", &format!("slot '{clean}' not found"));
                    }
                    let mut loaded = ChatbotEngine::load_or_init_all(&m, &g, &c);
                    loaded.load_stage4(&r);
                    loaded.load_novel(&n);
                    loaded.web_mode = engine.web_mode;
                    *engine = loaded;
                    cfg.switch_to_slot(clean.clone(), dir);
                    let state = state_to_json(engine, Some(cfg));
                    let json = format!(
                        "{{\"ok\":true,\"slot\":\"{}\",\"message\":\"Loaded campaign slot '{}'.\",\"state\":{}}}",
                        json_escape(&clean),
                        json_escape(&clean),
                        state
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                Err(e) => json_error("400 Bad Request", &e),
            }
        }
        ("POST", "/api/novel") => {
            let text = match json_get_string(body, "text") {
                Some(s) if !s.trim().is_empty() => s,
                _ => return json_error("400 Bad Request", "missing or empty novel text"),
            };
            let title = json_get_string(body, "title")
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "Shared Novel".to_string());
            let character = json_get_string(body, "character");
            let start_ch = json_get_string(body, "starting_chapter")
                .and_then(|s| s.trim().parse::<usize>().ok());
            let idx = engine.import_novel_text(&title, &text, start_ch, character.as_deref());
            if let Some(cfg) = config {
                if let Ok((clean, dir, _, _, _, _, _)) = cfg.slot_paths(&idx.slug) {
                    cfg.switch_to_slot(clean, dir);
                }
                let _ = cfg.save_engine(engine);
                let state = state_to_json(engine, Some(cfg));
                let json = format!(
                    "{{\"ok\":true,\"message\":\"{}\",\"slot\":\"{}\",\"state\":{}}}",
                    json_escape(&idx.format_summary()),
                    json_escape(&idx.slug),
                    state
                );
                return http_resp("200 OK", "application/json; charset=utf-8", &json, false);
            }
            let state = state_to_json(engine, None);
            let json = format!(
                "{{\"ok\":true,\"message\":\"{}\",\"slot\":\"{}\",\"state\":{}}}",
                json_escape(&idx.format_summary()),
                json_escape(&idx.slug),
                state
            );
            http_resp("200 OK", "application/json; charset=utf-8", &json, false)
        }
        ("POST", "/api/web") => {
            let query = match json_get_string(body, "query") {
                Some(s) if !s.trim().is_empty() => s,
                _ => return json_error("400 Bad Request", "missing or empty query/URL"),
            };
            match engine.web_lookup_and_cache(&query) {
                Ok(snip) => {
                    if let Some(cfg) = config.as_deref() {
                        let _ = cfg.save_engine(engine);
                    }
                    let state = state_to_json(engine, config.as_deref());
                    let json = format!(
                        "{{\"ok\":true,\"title\":\"{}\",\"url\":\"{}\",\"source_kind\":\"{}\",\"text\":\"{}\",\"message\":\"Cached web canon: {}\",\"state\":{}}}",
                        json_escape(&snip.title),
                        json_escape(&snip.url),
                        json_escape(snip.source_kind),
                        json_escape(&snip.text),
                        json_escape(&snip.title),
                        state
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                Err(e) => json_error("400 Bad Request", &e),
            }
        }
        ("POST", "/api/web-mode") => {
            let raw = match json_get_string(body, "mode") {
                Some(s) => s,
                None => return json_error("400 Bad Request", "missing mode"),
            };
            match WebMode::parse(&raw) {
                Some(m) => {
                    engine.web_mode = m;
                    let state = state_to_json(engine, config.as_deref());
                    let json = format!(
                        "{{\"ok\":true,\"web_mode\":\"{}\",\"state\":{}}}",
                        m.as_str(),
                        state
                    );
                    http_resp("200 OK", "application/json; charset=utf-8", &json, false)
                }
                None => json_error("400 Bad Request", "unknown web mode (off|on-demand|auto)"),
            }
        }
        ("POST", "/api/reset") => {
            *engine = ChatbotEngine::from_builtin();
            if let Some(cfg) = config.as_deref() {
                if let Err(e) = cfg.save_engine(engine) {
                    return json_error("500 Internal Server Error", &e);
                }
            }
            let state = state_to_json(engine, config.as_deref());
            let json = format!(
                "{{\"ok\":true,\"message\":\"Campaign reset to the built-in lore corpus.\",\"state\":{}}}",
                state
            );
            http_resp("200 OK", "application/json; charset=utf-8", &json, false)
        }
        ("GET" | "HEAD", _) => http_resp(
            "404 Not Found",
            "text/plain; charset=utf-8",
            "Not Found",
            head_only,
        ),
        _ => http_resp(
            "405 Method Not Allowed",
            "text/plain; charset=utf-8",
            "Method Not Allowed",
            false,
        ),
    }
}

fn process_chat_message(
    input: &str,
    engine: &mut ChatbotEngine,
    config: Option<&mut WebConfig>,
) -> String {
    if input.starts_with('/') {
        let (cmd, rest) = match input.split_once(char::is_whitespace) {
            Some((c, r)) => (c, r.trim()),
            None => (input, ""),
        };
        let reply = match cmd {
            "/help" => "Commands: /novel, /novel-char <name>, /chapter [n], /web <query|url>, /web-mode [off|on-demand|auto], /roll [expr], /scene [state], /teach <fact>, /sheet, /inv, /quests, /npcs, /conflicts, /communities, /explain, /search <query>, /prune [w], /consolidate [t], /decay, /save, /ranker-stats".to_string(),
            "/novel" => engine
                .novel
                .as_ref()
                .map(|n| n.format_summary())
                .unwrap_or_else(|| "No novel loaded. Click 'Novel' in the top bar or + menu to upload or paste one.".to_string()),
            "/novel-char" => {
                if rest.is_empty() {
                    "Usage: /novel-char <character name>".to_string()
                } else if let Some(ref mut novel) = engine.novel {
                    novel.set_active_character(rest);
                    engine.character.set_name(rest);
                    if let Some(cfg) = config.as_deref() {
                        let _ = cfg.save_engine(engine);
                    }
                    format!("Active POV character set to \"{rest}\".")
                } else {
                    "No novel loaded yet.".to_string()
                }
            }
            "/chapter" => {
                if let Some(ref mut novel) = engine.novel {
                    if rest.is_empty() {
                        novel
                            .chapters
                            .iter()
                            .map(|c| {
                                let mark = if c.index == novel.starting_chapter { "*" } else { " " };
                                format!("{mark} Ch. {}: {} ({} words, mood: {})", c.index, c.title, c.word_count, c.mood)
                            })
                            .collect::<Vec<_>>()
                            .join("\n")
                    } else if let Ok(n) = rest.parse::<usize>() {
                        let ch = novel.set_starting_chapter(n);
                        if let Some(cfg) = config.as_deref() {
                            let _ = cfg.save_engine(engine);
                        }
                        format!("Active starting chapter set to Ch. {ch}.")
                    } else {
                        "Usage: /chapter [n]".to_string()
                    }
                } else {
                    "No novel loaded yet.".to_string()
                }
            }
            "/web" => {
                if rest.is_empty() {
                    format!("Usage: /web <query or URL> (mode: {})", engine.web_mode.as_str())
                } else {
                    match engine.web_lookup_and_cache(rest) {
                        Ok(snip) => {
                            if let Some(cfg) = config.as_deref() {
                                let _ = cfg.save_engine(engine);
                            }
                            format!("[Web: {} ({})]\n{}\nSource: {}\n(Cached into graph memory.)", snip.title, snip.source_kind, snip.text, snip.url)
                        }
                        Err(e) => format!("Web lookup error: {e}"),
                    }
                }
            }
            "/web-mode" => {
                if rest.is_empty() {
                    format!("Web mode: {} (off | on-demand | auto)", engine.web_mode.as_str())
                } else if let Some(m) = WebMode::parse(rest) {
                    engine.web_mode = m;
                    format!("Web mode set to: {}", m.as_str())
                } else {
                    "Usage: /web-mode [off|on-demand|auto]".to_string()
                }
            }
            "/sheet" => engine.character.format_sheet(),
            "/inventory" | "/inv" => engine.character.format_inventory(),
            "/quests" => engine.graph.format_quests(),
            "/npcs" => engine.graph.format_npcs(),
            "/conflicts" | "/contradictions" => engine.graph.format_contradictions(),
            "/communities" => engine.graph.format_communities(),
            "/explain" => engine.format_last_explanation(),
            "/ranker-stats" => engine.ranker.stats_summary(),
            "/roll" => {
                let expr = if rest.is_empty() { "d20" } else { rest };
                match engine.rules.roll_expr(expr) {
                    Ok(r) => r.format(),
                    Err(e) => format!("Roll error: {e}"),
                }
            }
            "/scene" => {
                if rest.is_empty() {
                    engine.rules.format_scene()
                } else if let Some(next) = SceneState::parse(rest) {
                    let prev = engine.rules.set_scene(next);
                    format!("Scene transitioned: {prev} -> {next}\n{}", next.hint())
                } else {
                    "Usage: /scene [exploration|social|stealth|combat|rest]".to_string()
                }
            }
            "/teach" => {
                if rest.is_empty() {
                    "Usage: /teach <fact>".to_string()
                } else {
                    let id = engine.teach_fact(rest);
                    if let Some(cfg) = config.as_deref() {
                        let _ = cfg.save_engine(engine);
                    }
                    format!("Learned fact as graph node #{id} and updated local model.")
                }
            }
            "/search" => {
                if rest.is_empty() {
                    "Usage: /search <query>".to_string()
                } else {
                    let hits = engine.graph.retrieve_relevant(rest, 2, 8);
                    if hits.is_empty() {
                        format!("No relevant graph nodes found for \"{rest}\".")
                    } else {
                        let mut lines = vec![format!("Top {} graph hits for \"{rest}\":", hits.len())];
                        for (idx, (score, node, hops)) in hits.iter().enumerate() {
                            let snippet: String = node.content.chars().take(110).collect();
                            lines.push(format!(
                                "{}. [{}] #{} {} (score={:.3}, hops={}): {}",
                                idx + 1,
                                node.kind,
                                node.id,
                                node.label,
                                score,
                                hops,
                                snippet
                            ));
                        }
                        lines.join("\n")
                    }
                }
            }
            "/decay" => {
                engine.graph.apply_decay(0.95, 0.1);
                if let Some(cfg) = config.as_deref() {
                    let _ = cfg.save_engine(engine);
                }
                "Applied memory decay (factor=0.95, min_weight=0.10).".to_string()
            }
            "/prune" => {
                let min_w = rest.parse::<f64>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.5);
                let rep = engine.graph.prune_stale(min_w);
                if let Some(cfg) = config.as_deref() {
                    let _ = cfg.save_engine(engine);
                }
                format!(
                    "Pruned {} stale nodes and {} edges below weight {min_w:.2}.",
                    rep.removed_nodes, rep.removed_edges
                )
            }
            "/consolidate" => {
                let t = rest
                    .parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite() && (0.5..=1.0).contains(v))
                    .unwrap_or(0.8);
                let rep = engine.graph.consolidate_duplicates(t);
                if let Some(cfg) = config.as_deref() {
                    let _ = cfg.save_engine(engine);
                }
                format!(
                    "Consolidated {} duplicate facts (removed {} nodes, {} edges).",
                    rep.merged_facts, rep.removed_nodes, rep.removed_edges
                )
            }
            "/save" => {
                if let Some(cfg) = config.as_deref() {
                    match cfg.save_engine(engine) {
                        Ok(()) => "Campaign saved to disk (checksummed v3/v2 checkpoints).".to_string(),
                        Err(e) => format!("Save failed: {e}"),
                    }
                } else {
                    "No disk save path configured.".to_string()
                }
            }
            "/stats" => {
                let st = engine.graph.stats();
                format!(
                    "{}\nGraph: {} nodes, {} edges, {} facts, {} turns | Scene: {}",
                    engine.model.summary(),
                    st.node_count,
                    st.edge_count,
                    st.fact_count,
                    st.turn_count,
                    engine.rules.scene
                )
            }
            other => format!("Unknown command: {other}. Type /help for commands."),
        };
        let state = state_to_json(engine, config.as_deref());
        return format!(
            "{{\"reply\":\"{}\",\"mode\":\"command\",\"graph_hits\":0,\"confidence\":1.0,\"sources\":[],\"explanation\":[],\"scene\":\"{}\",\"is_command\":true,\"state\":{}}}",
            json_escape(&reply),
            engine.rules.scene.as_str(),
            state
        );
    }

    let resp = engine.respond(input);
    if let Some(cfg) = config.as_deref() {
        let _ = cfg.save_engine(engine);
    }
    let sources_json: Vec<String> = resp
        .sources
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect();
    let explain_json: Vec<String> = engine
        .last_explanation
        .iter()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .collect();
    let state = state_to_json(engine, config.as_deref());

    format!(
        "{{\"reply\":\"{}\",\"mode\":\"{}\",\"graph_hits\":{},\"confidence\":{:.3},\"sources\":[{}],\"explanation\":[{}],\"scene\":\"{}\",\"is_command\":false,\"state\":{}}}",
        json_escape(&resp.reply),
        json_escape(resp.mode),
        resp.graph_hits,
        resp.confidence,
        sources_json.join(","),
        explain_json.join(","),
        engine.rules.scene.as_str(),
        state
    )
}

fn handle_readonly_connection(stream: &mut TcpStream, graph_json: &str) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    if n == 0 {
        return Ok(());
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let request_line = req.lines().next().unwrap_or("");
    let resp = build_http_response(request_line, graph_json);
    stream.write_all(&resp)?;
    stream.flush()
}

fn handle_interactive_connection(
    stream: &mut TcpStream,
    engine: &mut ChatbotEngine,
    config: &mut WebConfig,
) -> io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let (method, path, body) = match read_http_request(stream) {
        Some(v) => v,
        None => return Ok(()),
    };
    let resp = handle_interactive_request(&method, &path, &body, engine, Some(config));
    stream.write_all(&resp)?;
    stream.flush()
}

fn read_http_request(stream: &mut TcpStream) -> Option<(String, String, String)> {
    let mut data = Vec::with_capacity(2048);
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_length: usize = 0;

    loop {
        let n = stream.read(&mut chunk).ok()?;
        if n == 0 {
            break;
        }
        if data.len() + n > MAX_REQUEST_BYTES {
            return None;
        }
        data.extend_from_slice(&chunk[..n]);
        if header_end.is_none() {
            if let Some(pos) = find_subslice(&data, b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let head = String::from_utf8_lossy(&data[..pos]);
                for line in head.lines().skip(1) {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(he) = header_end {
            if data.len() >= he + content_length {
                break;
            }
        }
    }

    let he = header_end?;
    let head = String::from_utf8_lossy(&data[..he]);
    let request_line = head.lines().next()?;
    let mut parts = request_line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let body_end = (he + content_length).min(data.len());
    let body = String::from_utf8_lossy(&data[he..body_end]).to_string();
    Some((method, path, body))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn json_error(status: &str, message: &str) -> Vec<u8> {
    let body = format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(message));
    http_resp(status, "application/json; charset=utf-8", &body, false)
}

fn http_resp(status: &str, content_type: &str, body: &str, head_only: bool) -> Vec<u8> {
    http_resp_with_header(status, content_type, "", body, head_only)
}

fn http_resp_with_header(
    status: &str,
    content_type: &str,
    extra_headers: &str,
    body: &str,
    head_only: bool,
) -> Vec<u8> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{extra_headers}Connection: close\r\n\r\n",
        body.len()
    );
    let mut bytes = header.into_bytes();
    if !head_only {
        bytes.extend_from_slice(body.as_bytes());
    }
    bytes
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

/// Minimal pure-Rust JSON string field extractor (supports escapes and `\uXXXX`).
fn json_get_string(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut search = json;
    while let Some(idx) = search.find(&needle) {
        let after_key = search[idx + needle.len()..].trim_start();
        if let Some(after_colon) = after_key.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(rest) = val.strip_prefix('"') {
                return parse_json_str_body(rest);
            }
            return None;
        }
        search = &search[idx + needle.len()..];
    }
    None
}

fn parse_json_str_body(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'b' => out.push('\x08'),
                'f' => out.push('\x0c'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    let code = u32::from_str_radix(&hex, 16).ok()?;
                    if let Some(decoded) = char::from_u32(code) {
                        out.push(decoded);
                    }
                }
                other => out.push(other),
            },
            c => out.push(c),
        }
    }
    None
}

fn json_get_bool(json: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let idx = json.find(&needle)?;
    let val = json[idx + needle.len()..].trim_start().strip_prefix(':')?.trim_start();
    if val.starts_with("true") {
        Some(true)
    } else if val.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

const INDEX_HTML: &str = r##"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<script>try{const s=localStorage.getItem("color-scheme");if(s==="light"||s==="dark")document.querySelector('meta[name="color-scheme"]').content=s;}catch{}</script>
<title>graph-chat-rs — Roleplay Studio</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg viewBox='0 0 24 24'%3E%3Cpath fill='%238ab4f8' d='M12 2C12.8 7.5 16.5 11.2 22 12C16.5 12.8 12.8 16.5 12 22C11.2 16.5 7.5 12.8 2 12C7.5 11.2 11.2 7.5 12 2Z'/%3E%3C/svg%3E">
<style>
  :root {
    color-scheme: light dark;
    --bg: light-dark(#ffffff, #131314);
    --rail: light-dark(#f0f4f9, #1e1f20);
    --surface: light-dark(#f0f4f9, #1e1f20);
    --surface-2: light-dark(#e3e9f2, #282a2c);
    --surface-hover: light-dark(rgba(31,31,31,.06), rgba(227,227,227,.08));
    --text: light-dark(#1f1f1f, #e3e3e3);
    --muted: light-dark(#5f6368, #9aa0a6);
    --border: light-dark(rgba(31,31,31,.12), rgba(227,227,227,.12));
    --accent: light-dark(#1a73e8, #8ab4f8);
    --accent-bg: light-dark(#d3e3fd, #004a77);
    --accent-fg: light-dark(#041e49, #c2e7ff);
    --good: light-dark(#188038, #81c995);
    --bad: light-dark(#c5221f, #f28b82);
    --warn: light-dark(#b06000, #fdd663);
    --canvas-bg: light-dark(#f8fafd, #0f1012);
    --shadow: light-dark(0 2px 10px rgba(0,0,0,.07), 0 4px 18px rgba(0,0,0,.38));
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  :root:has(> head > meta[name="color-scheme"][content="dark"]) { color-scheme: dark; }
  :root:has(> head > meta[name="color-scheme"][content="light"]) { color-scheme: light; }

  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; background: var(--bg); color: var(--text); }
  body { overflow: hidden; }
  button, input, textarea, select { font: inherit; color: inherit; }
  button { cursor: pointer; background: none; border: 0; }
  button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible, select:focus-visible {
    outline: 2px solid var(--accent); outline-offset: 2px;
  }
  .sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); white-space: nowrap; }

  /* Layout Shell */
  .app { display: grid; grid-template-columns: 272px minmax(0, 1fr); height: 100dvh; transition: grid-template-columns .2s ease; }
  .app.rail-collapsed { grid-template-columns: 0px minmax(0, 1fr); }

  /* Sidebar Rail */
  .sidebar {
    background: var(--rail); border-right: 1px solid var(--border);
    display: flex; flex-direction: column; min-width: 0; overflow: hidden;
    padding: 12px 10px; gap: 10px;
  }
  .app.rail-collapsed .sidebar { padding-inline: 0; border-right: 0; }
  .rail-top { display: flex; align-items: center; justify-content: space-between; padding: 2px 4px; gap: 8px; }
  .brand { display: inline-flex; align-items: center; gap: 8px; font-weight: 600; font-size: 14px; letter-spacing: -.1px; white-space: nowrap; }
  .icon-btn {
    width: 36px; height: 36px; border-radius: 999px; display: inline-flex; align-items: center; justify-content: center;
    color: var(--muted); transition: background .15s, color .15s; flex: none;
  }
  .icon-btn:hover { background: var(--surface-hover); color: var(--text); }

  .new-btn {
    display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-radius: 999px;
    background: var(--surface-2); color: var(--text); font-size: 13.5px; font-weight: 500;
    transition: background .15s; white-space: nowrap;
  }
  .new-btn:hover { background: var(--accent-bg); color: var(--accent-fg); }

  .nav-group { display: flex; flex-direction: column; gap: 2px; }
  .section-label {
    font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: .06em;
    color: var(--muted); padding: 8px 12px 4px; white-space: nowrap;
  }
  .nav-item {
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 12px; border-radius: 999px; font-size: 13.5px; color: var(--text);
    text-align: left; width: 100%; transition: background .15s; white-space: nowrap;
  }
  .nav-item .nav-left { display: inline-flex; align-items: center; gap: 10px; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
  .nav-item:hover { background: var(--surface-hover); }
  .nav-item[aria-current="page"] { background: var(--accent-bg); color: var(--accent-fg); font-weight: 600; }
  .nav-badge { font-size: 11px; color: var(--muted); background: var(--surface-2); border-radius: 999px; padding: 1px 7px; flex: none; }
  .nav-item[aria-current="page"] .nav-badge { background: rgba(255,255,255,.16); color: inherit; }

  .slots-scroll { flex: 1; min-height: 0; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; padding-right: 2px; }
  .slot-row {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 8px 12px; border-radius: 999px; font-size: 13px; color: var(--muted); width: 100%; text-align: left;
  }
  .slot-row:hover { background: var(--surface-hover); color: var(--text); }
  .slot-row.active { background: var(--surface-2); color: var(--text); font-weight: 600; }
  .slot-empty { font-size: 12px; color: var(--muted); padding: 4px 12px; }

  .rail-footer { border-top: 1px solid var(--border); padding-top: 8px; display: flex; flex-direction: column; gap: 4px; }
  .offline-pill { font-size: 11.5px; color: var(--muted); padding: 4px 12px; display: flex; align-items: center; gap: 6px; white-space: nowrap; }
  .dot-live { width: 7px; height: 7px; border-radius: 50%; background: var(--good); flex: none; }

  /* Main Area */
  .main { display: flex; flex-direction: column; min-width: 0; height: 100dvh; position: relative; }
  .topbar {
    height: 60px; flex: none; display: flex; align-items: center; justify-content: space-between;
    padding: 0 16px; gap: 12px; border-bottom: 1px solid transparent;
  }
  .topbar-left { display: flex; align-items: center; gap: 8px; min-width: 0; }
  .title-stack { display: flex; flex-direction: column; min-width: 0; }
  .title-main { font-size: 16px; font-weight: 600; letter-spacing: -.2px; line-height: 1.2; white-space: nowrap; }
  .title-sub { font-size: 11.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .topbar-right { display: flex; align-items: center; gap: 8px; flex: none; }

  .scene-select {
    background: var(--surface); border: 1px solid var(--border); border-radius: 999px;
    padding: 6px 12px; font-size: 12.5px; font-weight: 500; cursor: pointer;
    field-sizing: content; max-inline-size: 18ch;
  }
  .pill-btn {
    display: inline-flex; align-items: center; gap: 6px; background: var(--surface); border: 1px solid var(--border);
    border-radius: 999px; padding: 6px 12px; font-size: 12.5px; font-weight: 500; color: var(--text);
    transition: background .15s, border-color .15s; white-space: nowrap;
  }
  .pill-btn:hover { background: var(--surface-2); border-color: var(--accent); }

  /* Views */
  .view { display: none; flex: 1; min-height: 0; flex-direction: column; }
  .view.active { display: flex; }

  /* Chat View */
  .chat-scroll { flex: 1; min-height: 0; overflow-y: auto; padding: 12px 20px 24px; scroll-behavior: smooth; }
  .chat-col { max-width: 780px; margin: 0 auto; display: flex; flex-direction: column; gap: 22px; }

  .welcome { padding: clamp(36px, 9vh, 88px) 0 18px; display: flex; flex-direction: column; gap: 28px; }
  .welcome h1 {
    margin: 0; font-size: clamp(30px, 4.4vw, 44px); line-height: 1.15; letter-spacing: -.03em; font-weight: 600;
    background: linear-gradient(90deg, #4285f4 0%, #9b72cb 50%, #d96570 100%);
    -webkit-background-clip: text; background-clip: text; color: transparent; width: fit-content;
  }
  .welcome p { margin: -18px 0 0; font-size: clamp(18px, 2.2vw, 22px); color: var(--muted); font-weight: 400; }
  .chip-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; }
  .prompt-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 16px;
    padding: 14px; text-align: left; display: flex; flex-direction: column; justify-content: space-between;
    gap: 12px; min-height: 92px; transition: background .15s, transform .12s, border-color .15s;
  }
  .prompt-card:hover { background: var(--surface-2); border-color: var(--accent); transform: translateY(-1px); }
  .prompt-card span { font-size: 13px; line-height: 1.38; color: var(--text); }
  .prompt-card small { font-size: 11px; color: var(--muted); font-weight: 500; }

  /* Messages */
  .msg { display: flex; gap: 12px; animation: fadeUp .18s ease-out; }
  @keyframes fadeUp { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
  .msg.user { justify-content: flex-end; }
  .user-bubble {
    max-width: min(82%, 580px); background: var(--surface-2); color: var(--text);
    padding: 11px 17px; border-radius: 22px 22px 6px 22px; font-size: 14.5px; line-height: 1.55;
    white-space: pre-wrap; word-break: break-word;
  }
  .gm-avatar {
    width: 28px; height: 28px; border-radius: 50%; flex: none; margin-top: 2px;
    display: inline-flex; align-items: center; justify-content: center;
    background: var(--surface); border: 1px solid var(--border);
  }
  .gm-body { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 8px; }
  .gm-text { font-size: 15px; line-height: 1.65; color: var(--text); white-space: pre-wrap; word-break: break-word; }
  .gm-text.command {
    background: var(--surface); border: 1px solid var(--border); border-radius: 14px;
    padding: 12px 14px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; line-height: 1.55;
  }
  .gm-actions { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
  .act-btn {
    display: inline-flex; align-items: center; gap: 4px; padding: 5px 8px; border-radius: 999px;
    font-size: 12px; color: var(--muted); transition: background .15s, color .15s;
  }
  .act-btn:hover { background: var(--surface-hover); color: var(--text); }
  .act-btn.good-active { color: var(--good); background: color-mix(in srgb, var(--good) 14%, transparent); }
  .act-btn.bad-active { color: var(--bad); background: color-mix(in srgb, var(--bad) 14%, transparent); }
  .meta-pill {
    font-size: 11px; color: var(--muted); background: var(--surface); border: 1px solid var(--border);
    border-radius: 999px; padding: 2px 8px; margin-left: 2px;
  }
  .explain-box {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 12px; font-size: 12px; color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap;
  }
  .thinking { display: inline-flex; gap: 5px; padding: 10px 0; align-items: center; }
  .thinking i { width: 6px; height: 6px; border-radius: 50%; background: var(--accent); opacity: .45; animation: pulse 1.1s infinite ease-in-out; }
  .thinking i:nth-child(2) { animation-delay: .18s; }
  .thinking i:nth-child(3) { animation-delay: .36s; }
  @keyframes pulse { 0%, 100% { opacity: .3; transform: translateY(0); } 50% { opacity: 1; transform: translateY(-3px); } }

  /* Sticky Composer */
  .composer-wrap { padding: 8px 20px 14px; background: linear-gradient(to top, var(--bg) 78%, transparent); flex: none; }
  .composer {
    max-width: 780px; margin: 0 auto; background: var(--surface); border: 1px solid var(--border);
    border-radius: 26px; padding: 10px 12px 10px 14px; display: flex; flex-direction: column; gap: 6px;
    box-shadow: var(--shadow); transition: border-color .15s;
  }
  .composer:focus-within { border-color: var(--accent); }
  .composer textarea {
    width: 100%; height: auto; resize: none; border: 0; background: transparent; outline: none;
    field-sizing: content; min-block-size: 1.5lh; max-block-size: 8lh;
    font-size: 14.5px; line-height: 1.5; padding: 4px 4px 2px;
  }
  .composer textarea::placeholder { color: var(--muted); }
  .composer-bar { display: flex; align-items: center; justify-content: space-between; gap: 8px; }
  .composer-left, .composer-right { display: flex; align-items: center; gap: 6px; }
  .send-btn {
    width: 34px; height: 34px; border-radius: 50%; display: inline-flex; align-items: center; justify-content: center;
    background: var(--accent); color: light-dark(#ffffff, #062e6f); transition: opacity .15s, transform .12s;
  }
  .send-btn:disabled { background: var(--surface-2); color: var(--muted); opacity: .7; cursor: not-allowed; }
  .send-btn:not(:disabled):hover { transform: scale(1.04); }
  .hint-line { text-align: center; font-size: 11px; color: var(--muted); margin-top: 7px; }

  /* Popover Action Menu */
  .tools-pop {
    margin: 0; padding: 6px; border: 1px solid var(--border); border-radius: 14px;
    background: var(--rail); color: var(--text); box-shadow: var(--shadow); min-width: 210px;
    position: fixed; inset: auto auto 92px 24px;
  }
  .tools-pop button {
    width: 100%; text-align: left; padding: 8px 12px; border-radius: 9px; font-size: 13px;
    display: flex; align-items: center; gap: 8px;
  }
  .tools-pop button:hover { background: var(--surface-hover); }

  /* World Graph View */
  .graph-layout { display: grid; grid-template-columns: minmax(0, 1fr) 300px; flex: 1; min-height: 0; }
  .graph-stage { position: relative; min-width: 0; background: var(--canvas-bg); }
  .graph-stage canvas { width: 100%; height: 100%; display: block; cursor: grab; }
  .graph-stage canvas:active { cursor: grabbing; }
  .graph-hud {
    position: absolute; top: 12px; left: 12px; right: 12px; display: flex; gap: 8px; flex-wrap: wrap; align-items: center;
    background: color-mix(in srgb, var(--rail) 90%, transparent); border: 1px solid var(--border);
    border-radius: 14px; padding: 8px 12px; backdrop-filter: blur(8px); width: fit-content; max-width: calc(100% - 24px);
  }
  .graph-hud input[type="search"] {
    background: var(--bg); border: 1px solid var(--border); border-radius: 999px; padding: 5px 11px; font-size: 12.5px; width: 170px;
  }
  .graph-hud label { display: inline-flex; align-items: center; gap: 4px; font-size: 12px; color: var(--muted); cursor: pointer; }
  .graph-side { background: var(--rail); border-left: 1px solid var(--border); padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }

  /* Card Views (Character & Chronicle) */
  .page-scroll { flex: 1; min-height: 0; overflow-y: auto; padding: 20px; }
  .page-wrap { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
  .page-title { margin: 0; font-size: 22px; font-weight: 600; letter-spacing: -.02em; }
  .cards-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; align-items: start; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 18px; padding: 16px; display: flex; flex-direction: column; gap: 10px; }
  .card h3 { margin: 0; font-size: 12px; text-transform: uppercase; letter-spacing: .06em; color: var(--muted); }
  .kv { display: flex; justify-content: space-between; gap: 12px; font-size: 13.5px; }
  .kv span { color: var(--muted); }
  .stat-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; }
  .stat-tile { background: var(--bg); border: 1px solid var(--border); border-radius: 14px; padding: 12px; text-align: center; }
  .stat-tile strong { display: block; font-size: 22px; font-weight: 600; }
  .stat-tile span { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .06em; }
  .meter { height: 8px; border-radius: 999px; background: var(--surface-2); overflow: hidden; }
  .meter > i { display: block; height: 100%; border-radius: 999px; background: var(--accent); transition: width .2s; }
  .meter.hp > i { background: var(--good); }
  .tag-list { display: flex; flex-wrap: wrap; gap: 6px; }
  .tag { background: var(--surface-2); border: 1px solid var(--border); border-radius: 999px; padding: 4px 10px; font-size: 12.5px; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }
  .badge.allied { background: color-mix(in srgb, var(--good) 18%, transparent); color: var(--good); }
  .badge.hostile { background: color-mix(in srgb, var(--bad) 18%, transparent); color: var(--bad); }
  .badge.known { background: color-mix(in srgb, var(--accent) 18%, transparent); color: var(--accent); }
  .list-clean { list-style: none; padding: 0; margin: 0; display: flex; flex-direction: column; gap: 8px; font-size: 13.5px; }
  .list-item { background: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 10px 12px; display: flex; justify-content: space-between; gap: 10px; align-items: center; }
  .detail-text { white-space: pre-wrap; word-break: break-word; font-size: 12.5px; color: var(--muted); line-height: 1.5; }

  /* Native Modal Dialogs */
  dialog.modal {
    border: 1px solid var(--border); border-radius: 20px; background: var(--rail); color: var(--text);
    padding: 20px; max-width: 420px; width: calc(100% - 32px); box-shadow: var(--shadow);
  }
  dialog.modal::backdrop { background: rgba(0,0,0,.48); backdrop-filter: blur(2px); }
  dialog.modal h3 { margin: 0 0 8px; font-size: 17px; }
  dialog.modal p { margin: 0 0 14px; font-size: 13.5px; color: var(--muted); }
  dialog.modal input, dialog.modal textarea {
    width: 100%; background: var(--bg); border: 1px solid var(--border); border-radius: 12px;
    padding: 10px 12px; font-size: 14px; margin-bottom: 14px;
  }
  .modal-actions { display: flex; justify-content: flex-end; gap: 8px; }
  .btn-primary {
    background: var(--accent); color: light-dark(#ffffff, #062e6f); font-weight: 600;
    padding: 8px 16px; border-radius: 999px; font-size: 13px;
  }

  /* Toast */
  .toast {
    position: fixed; bottom: 92px; left: 50%; transform: translateX(-50%) translateY(12px);
    background: var(--surface-2); color: var(--text); border: 1px solid var(--border);
    padding: 8px 16px; border-radius: 999px; font-size: 12.5px; box-shadow: var(--shadow);
    opacity: 0; pointer-events: none; transition: opacity .18s, transform .18s; z-index: 40;
  }
  .toast.show { opacity: 1; transform: translateX(-50%) translateY(0); }

  /* Mobile Drawer Dialog */
  dialog.drawer {
    --drawer-width: min(280px, 82dvw);
    inset: 0; width: auto; height: auto; max-width: none; max-height: none;
    margin: 0; padding: 0; border: 0; background: transparent; overflow: visible;
  }
  dialog.drawer::backdrop { background: rgba(0,0,0,.45); }
  .drawer-sheet { width: var(--drawer-width); height: 100svh; background: var(--rail); border-right: 1px solid var(--border); display: flex; flex-direction: column; padding: 12px 10px; gap: 10px; overflow-y: auto; }

  /* Theme Icon Branching */
  .theme-label-dark, .theme-label-light { display: none; }
  @media (prefers-color-scheme: light) { .theme-label-dark { display: inline; } }
  @media (prefers-color-scheme: dark) { .theme-label-light { display: inline; } }
  :root:has(> head > meta[name="color-scheme"][content="light"]) .theme-label-dark { display: inline; }
  :root:has(> head > meta[name="color-scheme"][content="light"]) .theme-label-light { display: none; }
  :root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-label-dark { display: none; }
  :root:has(> head > meta[name="color-scheme"][content="dark"]) .theme-label-light { display: inline; }

  .mobile-menu-btn { display: none; }
  @media (max-width: 860px) {
    .app, .app.rail-collapsed { grid-template-columns: minmax(0, 1fr); }
    .sidebar { display: none; }
    .mobile-menu-btn { display: inline-flex; }
    .desktop-menu-btn { display: none; }
    .graph-layout { grid-template-columns: minmax(0, 1fr); grid-template-rows: 1fr 220px; }
    .graph-side { border-left: 0; border-top: 1px solid var(--border); }
    .stat-grid { grid-template-columns: repeat(2, 1fr); }
  }
</style>
</head>
<body>
<div class="app" id="app">
  <aside class="sidebar" id="sidebar" aria-label="Campaign navigation">
    <div class="rail-top">
      <div class="brand">
        <svg width="20" height="20" viewBox="0 0 24 24" aria-hidden="true">
          <defs><linearGradient id="sp" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#4285f4"/><stop offset="55%" stop-color="#9b72cb"/><stop offset="100%" stop-color="#d96570"/></linearGradient></defs>
          <path fill="url(#sp)" d="M12 2C12.8 7.5 16.5 11.2 22 12C16.5 12.8 12.8 16.5 12 22C11.2 16.5 7.5 12.8 2 12C7.5 11.2 11.2 7.5 12 2Z"/>
        </svg>
        <span>Chronicle GM</span>
      </div>
      <button class="icon-btn desktop-menu-btn" id="collapse-btn" aria-label="Collapse sidebar" title="Toggle sidebar">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
      </button>
    </div>

    <button class="new-btn" id="new-adv-btn">
      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
      <span>New adventure</span>
    </button>

    <nav class="nav-group" aria-label="Views">
      <div class="section-label">Workspace</div>
      <button class="nav-item" data-view="chat" aria-current="page">
        <span class="nav-left"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>Story Chat</span>
      </button>
      <button class="nav-item" data-view="graph">
        <span class="nav-left"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><circle cx="6" cy="18" r="2.5"/><circle cx="18" cy="6" r="2.5"/><circle cx="18" cy="18" r="2.5"/><path d="M8 16.2L16 7.8M8.5 18h7M18 8.5v7"/></svg>World Graph</span>
        <span class="nav-badge" id="nav-nodes">0</span>
      </button>
      <button class="nav-item" data-view="sheet">
        <span class="nav-left"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><circle cx="12" cy="8" r="4"/><path d="M4 20c1.5-4 14.5-4 16 0"/></svg>Character Sheet</span>
        <span class="nav-badge" id="nav-items">0</span>
      </button>
      <button class="nav-item" data-view="chronicle">
        <span class="nav-left"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>Quests &amp; NPCs</span>
        <span class="nav-badge" id="nav-quests">0</span>
      </button>
    </nav>

    <div class="section-label" style="display:flex;justify-content:space-between;align-items:center;padding-right:6px;">
      <span>Save Slots</span>
      <button class="act-btn" id="save-as-open" title="Save snapshot to slot">+ Save as</button>
    </div>
    <div class="slots-scroll" id="slots-list">
      <div class="slot-empty">No named slots yet</div>
    </div>

    <div class="rail-footer">
      <button class="nav-item" id="theme-toggle" aria-label="Toggle color theme">
        <span class="nav-left">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>
          <span class="theme-label-dark">Dark theme</span>
          <span class="theme-label-light">Light theme</span>
        </span>
      </button>
      <div class="offline-pill"><span class="dot-live"></span><span>100% offline • Local Rust</span></div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="topbar-left">
        <button class="icon-btn desktop-menu-btn" id="expand-btn" style="display:none" aria-label="Open sidebar">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
        </button>
        <button class="icon-btn mobile-menu-btn" id="mobile-menu-open" aria-label="Open navigation menu" aria-expanded="false" aria-controls="mobile-drawer">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 6h16M4 12h16M4 18h16"/></svg>
        </button>
        <div class="title-stack">
          <span class="title-main">graph-chat-rs</span>
          <span class="title-sub" id="top-subtitle">LocalModel v3 • Graph Memory</span>
        </div>
      </div>
      <div class="topbar-right">
        <label class="sr-only" for="web-mode-select">Web grounding mode</label>
        <select class="scene-select" id="web-mode-select" title="Optional web grounding mode">
          <option value="off">Offline</option>
          <option value="on-demand">Web: On-demand</option>
          <option value="auto">Web: Auto</option>
        </select>
        <button class="pill-btn" id="open-novel-btn" title="Import any novel (.txt / .md or paste)">Novel</button>
        <label class="sr-only" for="scene-select">Scene state</label>
        <select class="scene-select" id="scene-select" title="Active scene state">
          <option value="exploration">Exploration</option>
          <option value="social">Social</option>
          <option value="stealth">Stealth</option>
          <option value="combat">Combat</option>
          <option value="rest">Rest</option>
        </select>
        <button class="pill-btn" id="quick-roll-btn" title="Roll d20">🎲 d20</button>
      </div>
    </header>

    <!-- Story Chat View -->
    <section class="view active" id="view-chat" aria-label="Roleplay chat">
      <div class="chat-scroll" id="chat-scroll">
        <div class="chat-col" id="chat-col">
          <div class="welcome" id="welcome">
            <h1 id="welcome-title">Hello, Traveler</h1>
            <p>Where shall the chronicle lead tonight?</p>
            <div class="chip-grid">
              <button class="prompt-card" data-prompt="My name is Lira and I am a ranger">
                <span>Introduce myself as Lira, a wandering ranger</span>
                <small>Character setup</small>
              </button>
              <button class="prompt-card" data-prompt="I enter the Lantern and Anchor Tavern and look around">
                <span>Enter the Lantern and Anchor Tavern</span>
                <small>Exploration</small>
              </button>
              <button class="prompt-card" data-prompt="I ask Mara Voss about the missing caravans">
                <span>Ask Mara Voss about the missing caravans</span>
                <small>Social &amp; lore</small>
              </button>
              <button class="prompt-card" data-prompt="I sneak past the guard">
                <span>Sneak past the guard</span>
                <small>Skill check</small>
              </button>
            </div>
          </div>
        </div>
      </div>

      <div class="composer-wrap">
        <form class="composer" id="chat-form">
          <label for="chat-input" class="sr-only">Describe your action or ask the GM</label>
          <textarea id="chat-input" rows="1" placeholder="Act, speak, or type /help for commands..."></textarea>
          <div class="composer-bar">
            <div class="composer-left">
              <button type="button" class="icon-btn" id="tools-btn" popovertarget="tools-pop" aria-label="Quick actions" title="Quick actions">
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
              </button>
              <span class="meta-pill" id="composer-slot">Default campaign</span>
            </div>
            <div class="composer-right">
              <button type="submit" class="send-btn" id="send-btn" disabled aria-label="Send message">
                <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>
              </button>
            </div>
          </div>
        </form>
        <div class="hint-line">100% offline local engine • Spreading-activation graph memory • Zero external APIs</div>
      </div>
    </section>

    <!-- World Graph View -->
    <section class="view" id="view-graph" aria-label="World graph explorer">
      <div class="graph-layout">
        <div class="graph-stage">
          <canvas id="c"></canvas>
          <div class="graph-hud">
            <input type="search" id="g-search" placeholder="Filter nodes...">
            <label><input type="checkbox" class="kf" value="entity" checked>Entities</label>
            <label><input type="checkbox" class="kf" value="topic" checked>Topics</label>
            <label><input type="checkbox" class="kf" value="fact" checked>Facts</label>
            <label><input type="checkbox" class="kf" value="turn">Turns</label>
            <button class="pill-btn" id="g-reset">Reset</button>
            <button class="pill-btn" id="g-refresh">Refresh</button>
          </div>
        </div>
        <aside class="graph-side">
          <div class="card">
            <h3>Snapshot</h3>
            <div id="g-stats" class="detail-text">Loading graph...</div>
          </div>
          <div class="card">
            <h3>Selected Node</h3>
            <div id="g-detail" class="detail-text">Click any node on the canvas to inspect its content, weight, and tags.</div>
          </div>
          <div class="card">
            <h3>Export</h3>
            <a class="pill-btn" href="/api/export-dot" download="world.dot" style="text-decoration:none;width:fit-content;">Download Graphviz DOT</a>
          </div>
        </aside>
      </div>
    </section>

    <!-- Character Sheet View -->
    <section class="view" id="view-sheet" aria-label="Character sheet">
      <div class="page-scroll">
        <div class="page-wrap" id="sheet-root"></div>
      </div>
    </section>

    <!-- Quests, NPCs & Conflicts View -->
    <section class="view" id="view-chronicle" aria-label="Quests and NPCs">
      <div class="page-scroll">
        <div class="page-wrap" id="chronicle-root"></div>
      </div>
    </section>
  </main>
</div>

<!-- Quick Tools Popover -->
<div id="tools-pop" popover class="tools-pop">
  <button type="button" data-tool="novel">Import / share novel (.txt/.md)</button>
  <button type="button" data-tool="web">Web lore lookup (Wikipedia / URL)</button>
  <button type="button" data-tool="roll">Roll dice (2d6+3)</button>
  <button type="button" data-tool="teach">Teach canon lore fact</button>
  <button type="button" data-tool="save-as">Save snapshot to slot</button>
  <button type="button" data-tool="explain">Explain last turn paths</button>
  <button type="button" data-tool="consolidate">Consolidate duplicates</button>
  <button type="button" data-tool="prune">Prune stale memory</button>
  <button type="button" data-tool="export">Export Graphviz DOT</button>
</div>

<!-- Import Novel Modal -->
<dialog class="modal" id="novel-modal" style="max-width:520px;">
  <form method="dialog" id="novel-form">
    <h3>Share any novel to roleplay</h3>
    <p>Upload a .txt/.md file or paste chapters below. Creates an isolated save slot with extracted chapters, cast, dialogue voices, and locations.</p>
    <label for="novel-file" class="sr-only">Upload novel file</label>
    <input id="novel-file" type="file" accept=".txt,.md,text/plain,text/markdown">
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;">
      <input id="novel-title" type="text" placeholder="Novel title (optional)">
      <input id="novel-char" type="text" placeholder="POV character (optional)">
    </div>
    <input id="novel-chapter" type="number" min="1" placeholder="Starting chapter (default: 1)">
    <textarea id="novel-text" rows="6" placeholder="Paste novel text, chapters, or summary here..."></textarea>
    <div class="modal-actions">
      <button type="button" class="pill-btn" data-close="novel-modal">Cancel</button>
      <button type="submit" class="btn-primary">Import &amp; play</button>
    </div>
  </form>
</dialog>

<!-- Web Lookup Modal -->
<dialog class="modal" id="web-modal">
  <form method="dialog" id="web-form">
    <h3>Look up canon info on the web</h3>
    <p>Searches Wikipedia or fetches a public URL, then caches the text into local graph memory so future turns stay offline.</p>
    <label for="web-query" class="sr-only">Query or URL</label>
    <input id="web-query" type="text" placeholder="e.g. Dune Arrakis or a public page URL" autocomplete="off">
    <div class="modal-actions">
      <button type="button" class="pill-btn" data-close="web-modal">Cancel</button>
      <button type="submit" class="btn-primary">Fetch &amp; cache</button>
    </div>
  </form>
</dialog>

<!-- Mobile Drawer -->
<dialog class="drawer" id="mobile-drawer" aria-label="Campaign navigation drawer">
  <div class="drawer-sheet" id="drawer-sheet">
    <div class="rail-top">
      <span class="brand">Chronicle GM</span>
      <button class="icon-btn" id="mobile-menu-close" aria-label="Close menu" autofocus>✕</button>
    </div>
    <div id="mobile-nav-clone" style="display:flex;flex-direction:column;gap:6px;"></div>
  </div>
</dialog>

<!-- Teach Fact Modal -->
<dialog class="modal" id="teach-modal">
  <form method="dialog" id="teach-form">
    <h3>Teach canon world fact</h3>
    <p>Add a persistent fact to both the world graph and the local lore model.</p>
    <label for="teach-input" class="sr-only">Fact text</label>
    <textarea id="teach-input" rows="3" placeholder="The innkeeper hides a brass key behind the hearthstone."></textarea>
    <div class="modal-actions">
      <button type="button" class="pill-btn" data-close="teach-modal">Cancel</button>
      <button type="submit" class="btn-primary">Save fact</button>
    </div>
  </form>
</dialog>

<!-- Save As Modal -->
<dialog class="modal" id="slot-modal">
  <form method="dialog" id="slot-form">
    <h3>Save campaign snapshot</h3>
    <p>Letters, digits, hyphens, and underscores only (1–48 chars).</p>
    <label for="slot-input" class="sr-only">Slot name</label>
    <input id="slot-input" type="text" placeholder="northern-watch" maxlength="48" autocomplete="off">
    <div class="modal-actions">
      <button type="button" class="pill-btn" data-close="slot-modal">Cancel</button>
      <button type="submit" class="btn-primary">Save slot</button>
    </div>
  </form>
</dialog>

<!-- Reset Modal -->
<dialog class="modal" id="reset-modal">
  <h3>Start a new adventure?</h3>
  <p>This resets the active campaign slot back to the built-in lore corpus. Save a snapshot first if you want to keep your current story.</p>
  <div class="modal-actions">
    <button type="button" class="pill-btn" data-close="reset-modal">Cancel</button>
    <button type="button" class="btn-primary" id="confirm-reset">Reset campaign</button>
  </div>
</dialog>

<div class="toast" id="toast" role="status" aria-live="polite"></div>

<script>
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;');

let appState = null;
let graphLoaded = false;
let currentView = 'chat';

function toast(msg) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2800);
}

/* Theme toggle (2-state override over system preference) */
function effectiveScheme() {
  const meta = document.querySelector('meta[name="color-scheme"]').content;
  if (meta === 'light' || meta === 'dark') return meta;
  return matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}
$('#theme-toggle').addEventListener('click', () => {
  const sysDark = matchMedia('(prefers-color-scheme: dark)').matches;
  const sys = sysDark ? 'dark' : 'light';
  const target = effectiveScheme() === 'dark' ? 'light' : 'dark';
  const meta = document.querySelector('meta[name="color-scheme"]');
  try {
    if (target === sys) localStorage.removeItem('color-scheme');
    else localStorage.setItem('color-scheme', target);
  } catch {}
  meta.content = target === sys ? 'light dark' : target;
  if (graphLoaded) drawGraph();
});

/* Sidebar Collapse & Mobile Drawer */
const appEl = $('#app');
const collapseBtn = $('#collapse-btn');
const expandBtn = $('#expand-btn');
collapseBtn.addEventListener('click', () => {
  appEl.classList.add('rail-collapsed');
  expandBtn.style.display = 'inline-flex';
});
expandBtn.addEventListener('click', () => {
  appEl.classList.remove('rail-collapsed');
  expandBtn.style.display = 'none';
});

const mobileDrawer = $('#mobile-drawer');
const mobileOpen = $('#mobile-menu-open');
mobileOpen.addEventListener('click', () => {
  const clone = $('#mobile-nav-clone');
  clone.innerHTML = '';
  document.querySelectorAll('.sidebar .nav-group .nav-item').forEach(btn => {
    const b = btn.cloneNode(true);
    b.addEventListener('click', () => { switchView(b.dataset.view); mobileDrawer.close(); });
    clone.appendChild(b);
  });
  mobileDrawer.showModal();
  mobileOpen.setAttribute('aria-expanded', 'true');
});
$('#mobile-menu-close').addEventListener('click', () => mobileDrawer.close());
mobileDrawer.addEventListener('click', (e) => { if (!$('#drawer-sheet').contains(e.target)) mobileDrawer.close(); });
mobileDrawer.addEventListener('close', () => mobileOpen.setAttribute('aria-expanded', 'false'));

/* Views */
function switchView(view) {
  currentView = view;
  document.querySelectorAll('.view').forEach(v => v.classList.toggle('active', v.id === 'view-' + view));
  document.querySelectorAll('.nav-item[data-view]').forEach(b => {
    if (b.dataset.view === view) b.setAttribute('aria-current', 'page');
    else b.removeAttribute('aria-current');
  });
  if (view === 'graph') {
    loadGraph();
  }
}
document.querySelectorAll('.nav-item[data-view]').forEach(btn => {
  btn.addEventListener('click', () => switchView(btn.dataset.view));
});

/* State Rendering */
function applyState(st) {
  if (!st) return;
  appState = st;
  $('#nav-nodes').textContent = st.stats.nodes;
  $('#nav-items').textContent = st.character.inventory.length;
  $('#nav-quests').textContent = st.quests.length + st.npcs.length;
  $('#scene-select').value = st.scene;
  if (st.web_mode && $('#web-mode-select')) $('#web-mode-select').value = st.web_mode;
  const charName = st.character.name || 'Traveler';
  $('#welcome-title').textContent = `Hello, ${charName}`;
  const novelTag = st.novel ? ` • ${st.novel.title} (Ch. ${st.novel.starting_chapter}/${st.novel.chapter_count})` : '';
  $('#top-subtitle').textContent = `${st.character.name || 'Unnamed'} • ${st.stats.nodes} nodes • ${st.scene}${novelTag}`;
  $('#composer-slot').textContent = st.active_slot ? `Slot: ${st.active_slot}` : 'Default campaign';

  renderSlots(st);
  renderSheet(st);
  renderChronicle(st);
}

function renderSlots(st) {
  const el = $('#slots-list');
  if (!st.slots || !st.slots.length) {
    el.innerHTML = '<div class="slot-empty">No named slots yet</div>';
    return;
  }
  el.innerHTML = st.slots.map(s => {
    const active = st.active_slot === s.name ? 'active' : '';
    const kb = (s.size_bytes / 1024).toFixed(0);
    return `<button class="slot-row ${active}" data-slot="${esc(s.name)}"><span>${esc(s.name)}</span><small>${kb} KB</small></button>`;
  }).join('');
  el.querySelectorAll('.slot-row').forEach(btn => {
    btn.addEventListener('click', () => loadSlot(btn.dataset.slot));
  });
}

function renderSheet(st) {
  const c = st.character;
  const hpPct = Math.max(0, Math.min(100, (c.hp / Math.max(1, c.max_hp)) * 100));
  const stmPct = Math.max(0, Math.min(100, (c.stamina / Math.max(1, c.max_stamina)) * 100));
  $('#sheet-root').innerHTML = `
    <h2 class="page-title">${esc(c.name || 'Unnamed Adventurer')}</h2>
    <div class="cards-2">
      <div class="card">
        <h3>Identity</h3>
        <div class="kv"><span>Role</span><b>${esc(c.role || 'Unassigned')}</b></div>
        <div class="kv"><span>Location</span><b>${esc(c.location || 'Unknown')}</b></div>
        <div class="kv"><span>Status</span><b>${esc(c.status || 'Ready')}</b></div>
        <div class="kv"><span>Scene</span><b>${esc(st.scene)}</b></div>
      </div>
      <div class="card">
        <h3>Vitals</h3>
        <div class="kv"><span>Health</span><b>${c.hp} / ${c.max_hp}</b></div>
        <div class="meter hp"><i style="width:${hpPct}%"></i></div>
        <div class="kv"><span>Stamina</span><b>${c.stamina} / ${c.max_stamina}</b></div>
        <div class="meter"><i style="width:${stmPct}%"></i></div>
      </div>
    </div>
    <div class="card">
      <h3>Attributes</h3>
      <div class="stat-grid">
        <div class="stat-tile"><strong>${c.strength}</strong><span>STR</span></div>
        <div class="stat-tile"><strong>${c.agility}</strong><span>AGI</span></div>
        <div class="stat-tile"><strong>${c.intellect}</strong><span>INT</span></div>
        <div class="stat-tile"><strong>${c.charisma}</strong><span>CHA</span></div>
      </div>
    </div>
    <div class="cards-2">
      <div class="card">
        <h3>Traits</h3>
        <div class="tag-list">${c.traits.length ? c.traits.map(t => `<span class="tag">${esc(t)}</span>`).join('') : '<span class="detail-text">No traits recorded yet.</span>'}</div>
      </div>
      <div class="card">
        <h3>Inventory (${c.inventory.length})</h3>
        <div class="tag-list">${c.inventory.length ? c.inventory.map(i => `<span class="tag">${esc(i)}</span>`).join('') : '<span class="detail-text">Your pack is empty.</span>'}</div>
      </div>
    </div>`;
}

function renderChronicle(st) {
  const npcs = st.npcs.length
    ? st.npcs.map(n => `<li class="list-item"><b>${esc(n.name)}</b><span class="badge ${esc(n.disposition)}">${esc(n.disposition)}</span></li>`).join('')
    : '<li class="detail-text">No tracked NPCs yet.</li>';
  const quests = st.quests.length
    ? st.quests.map(q => `<li class="list-item"><span>${esc(q.text)}</span><small class="meta-pill">#${q.id}</small></li>`).join('')
    : '<li class="detail-text">No active quests yet.</li>';
  const conflicts = st.contradictions.length
    ? st.contradictions.map(c => `<li class="list-item"><span>${esc(c.reason)}</span><small class="meta-pill">${esc(c.resolved_by)}</small></li>`).join('')
    : '<li class="detail-text">No canon contradictions detected.</li>';
  const comms = st.communities.slice(0, 8).map(c => `<div class="list-item" style="flex-direction:column;align-items:flex-start;gap:4px;"><b>${esc(c.title)} <small style="color:var(--muted);font-weight:400;">(${c.node_count} nodes)</small></b><span class="detail-text">${esc(c.sample_fact || c.key_entities.join(', '))}</span></div>`).join('');

  $('#chronicle-root').innerHTML = `
    <h2 class="page-title">Quests, NPCs &amp; Memory</h2>
    <div class="cards-2">
      <div class="card"><h3>NPC Dispositions</h3><ul class="list-clean">${npcs}</ul></div>
      <div class="card"><h3>Active Quests</h3><ul class="list-clean">${quests}</ul></div>
    </div>
    <div class="card"><h3>Canon Contradictions (${st.contradictions.length})</h3><ul class="list-clean">${conflicts}</ul></div>
    <div class="card"><h3>Graph Regions &amp; Communities</h3><div class="list-clean">${comms || '<span class="detail-text">No clusters yet.</span>'}</div></div>
    <div class="card"><h3>Local Engine</h3><div class="detail-text">${esc(st.model_summary)}\n${esc(st.ranker_summary)}</div></div>`;
}

/* Chat Stream */
const chatCol = $('#chat-col');
const chatScroll = $('#chat-scroll');
const chatInput = $('#chat-input');
const sendBtn = $('#send-btn');

function hideWelcome() {
  const w = $('#welcome');
  if (w) w.style.display = 'none';
}

function appendUserMsg(text) {
  hideWelcome();
  const row = document.createElement('div');
  row.className = 'msg user';
  row.innerHTML = `<div class="user-bubble">${esc(text)}</div>`;
  chatCol.appendChild(row);
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

function appendThinking() {
  const row = document.createElement('div');
  row.className = 'msg gm';
  row.innerHTML = `<div class="gm-avatar"><svg width="15" height="15" viewBox="0 0 24 24"><path fill="#8ab4f8" d="M12 2C12.8 7.5 16.5 11.2 22 12C16.5 12.8 12.8 16.5 12 22C11.2 16.5 7.5 12.8 2 12C7.5 11.2 11.2 7.5 12 2Z"/></svg></div><div class="gm-body"><div class="thinking"><i></i><i></i><i></i></div></div>`;
  chatCol.appendChild(row);
  chatScroll.scrollTop = chatScroll.scrollHeight;
  return row;
}

function appendGmMsg(data) {
  hideWelcome();
  const row = document.createElement('div');
  row.className = 'msg gm';
  const explainLines = data.explanation || [];
  const srcText = (data.sources && data.sources.length) ? data.sources.slice(0, 3).join(', ') : '';
  const isCmd = !!data.is_command;
  row.innerHTML = `
    <div class="gm-avatar" aria-hidden="true">
      <svg width="15" height="15" viewBox="0 0 24 24"><defs><linearGradient id="sg" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#4285f4"/><stop offset="100%" stop-color="#d96570"/></linearGradient></defs><path fill="url(#sg)" d="M12 2C12.8 7.5 16.5 11.2 22 12C16.5 12.8 12.8 16.5 12 22C11.2 16.5 7.5 12.8 2 12C7.5 11.2 11.2 7.5 12 2Z"/></svg>
    </div>
    <div class="gm-body">
      <div class="gm-text ${isCmd ? 'command' : ''}">${esc(data.reply)}</div>
      <div class="gm-actions">
        ${isCmd ? '' : `
          <button type="button" class="act-btn fb-good" title="Good response (train MLP reranker)">👍</button>
          <button type="button" class="act-btn fb-bad" title="Bad response (train MLP reranker)">👎</button>
          ${explainLines.length ? '<button type="button" class="act-btn exp-toggle">Why?</button>' : ''}
          <button type="button" class="act-btn copy-btn">Copy</button>
          <span class="meta-pill">${esc(data.mode)}</span>
          <span class="meta-pill">${data.graph_hits} hits</span>
          <span class="meta-pill">${Math.round((data.confidence || 0) * 100)}%</span>
          ${srcText ? `<span class="meta-pill">${esc(srcText)}</span>` : ''}
        `}
      </div>
      ${explainLines.length ? `<div class="explain-box" hidden>${esc(explainLines.join('\n'))}</div>` : ''}
    </div>`;

  const goodBtn = row.querySelector('.fb-good');
  const badBtn = row.querySelector('.fb-bad');
  if (goodBtn) goodBtn.addEventListener('click', () => sendFeedback(true, goodBtn, badBtn));
  if (badBtn) badBtn.addEventListener('click', () => sendFeedback(false, goodBtn, badBtn));
  const expBtn = row.querySelector('.exp-toggle');
  if (expBtn) expBtn.addEventListener('click', () => {
    const box = row.querySelector('.explain-box');
    box.hidden = !box.hidden;
    expBtn.textContent = box.hidden ? 'Why?' : 'Hide trace';
  });
  const copyBtn = row.querySelector('.copy-btn');
  if (copyBtn) copyBtn.addEventListener('click', async () => {
    try { await navigator.clipboard.writeText(data.reply); toast('Copied reply'); } catch { toast('Copy unavailable'); }
  });

  chatCol.appendChild(row);
  chatScroll.scrollTop = chatScroll.scrollHeight;
}

async function sendMessage(text) {
  const clean = text.trim();
  if (!clean) return;
  if (currentView !== 'chat') switchView('chat');
  appendUserMsg(clean);
  chatInput.value = '';
  sendBtn.disabled = true;
  const loader = appendThinking();
  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message: clean })
    });
    const raw = await res.text();
    let data = null;
    try { data = raw ? JSON.parse(raw) : null; } catch {}
    loader.remove();
    if (!res.ok) {
      appendGmMsg({ reply: (data && data.error) ? data.error : `Server returned HTTP ${res.status}.`, mode: 'error', graph_hits: 0, confidence: 0, is_command: true });
      return;
    }
    appendGmMsg(data);
    applyState(data.state);
    if (graphLoaded) loadGraph();
  } catch (e) {
    loader.remove();
    appendGmMsg({ reply: 'Connection to local server lost.', mode: 'error', graph_hits: 0, confidence: 0, is_command: true });
  }
}

async function sendFeedback(positive, goodBtn, badBtn) {
  const res = await fetch('/api/feedback', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ positive })
  });
  const data = await res.json();
  if (data.ok) {
    goodBtn.classList.toggle('good-active', positive);
    badBtn.classList.toggle('bad-active', !positive);
    applyState(data.state);
    toast(data.message);
  } else {
    toast(data.error || 'No recent candidate to rate');
  }
}

async function loadSlot(name) {
  const res = await fetch('/api/load-slot', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ slot: name })
  });
  const data = await res.json();
  if (data.ok) {
    applyState(data.state);
    toast(data.message);
    if (graphLoaded) loadGraph();
  } else toast(data.error || 'Failed to load slot');
}

/* Form + IME-safe Enter Submit */
chatInput.addEventListener('input', () => { sendBtn.disabled = !chatInput.value.trim(); });
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    if (e.isComposing || e.keyCode === 229) return;
    $('#chat-form').requestSubmit();
  }
});
$('#chat-form').addEventListener('submit', (e) => {
  e.preventDefault();
  sendMessage(chatInput.value);
});

document.querySelectorAll('.prompt-card').forEach(btn => {
  btn.addEventListener('click', () => sendMessage(btn.dataset.prompt));
});

/* Topbar Controls */
$('#scene-select').addEventListener('change', async (e) => {
  const res = await fetch('/api/scene', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ scene: e.target.value })
  });
  const data = await res.json();
  if (data.ok) {
    applyState(data.state);
    toast(`Scene: ${data.scene}`);
  }
});

$('#quick-roll-btn').addEventListener('click', async () => {
  const res = await fetch('/api/roll', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expr: 'd20' })
  });
  const data = await res.json();
  if (data.ok) {
    toast(data.formatted);
    appendGmMsg({ reply: data.formatted, mode: 'dice', graph_hits: 0, confidence: 1, is_command: true });
  }
});

/* Popover Tools */
const toolsPop = $('#tools-pop');
toolsPop.querySelectorAll('button[data-tool]').forEach(btn => {
  btn.addEventListener('click', async () => {
    try { toolsPop.hidePopover(); } catch {}
    const t = btn.dataset.tool;
    if (t === 'novel') $('#novel-modal').showModal();
    else if (t === 'web') $('#web-modal').showModal();
    else if (t === 'roll') sendMessage('/roll 2d6+3');
    else if (t === 'explain') sendMessage('/explain');
    else if (t === 'consolidate') sendMessage('/consolidate');
    else if (t === 'prune') sendMessage('/prune');
    else if (t === 'teach') $('#teach-modal').showModal();
    else if (t === 'save-as') $('#slot-modal').showModal();
    else if (t === 'export') location.href = '/api/export-dot';
  });
});

$('#open-novel-btn').addEventListener('click', () => $('#novel-modal').showModal());
$('#web-mode-select').addEventListener('change', async (e) => {
  const res = await fetch('/api/web-mode', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode: e.target.value })
  });
  const data = await res.json();
  if (data.ok) { applyState(data.state); toast(`Web mode: ${data.web_mode}`); }
});
$('#novel-file').addEventListener('change', async (e) => {
  const file = e.target.files && e.target.files[0];
  if (!file) return;
  const text = await file.text();
  $('#novel-text').value = text;
  if (!$('#novel-title').value.trim()) {
    $('#novel-title').value = file.name.replace(/\.(txt|md)$/i, '').replace(/[_-]+/g, ' ');
  }
});
$('#novel-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const text = $('#novel-text').value.trim();
  if (!text) { toast('Please upload a file or paste novel text'); return; }
  const res = await fetch('/api/novel', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      title: $('#novel-title').value.trim(),
      character: $('#novel-char').value.trim(),
      starting_chapter: $('#novel-chapter').value.trim(),
      text
    })
  });
  const data = await res.json();
  $('#novel-modal').close();
  if (data.ok) {
    applyState(data.state);
    chatCol.querySelectorAll('.msg').forEach(m => m.remove());
    const w = $('#welcome'); if (w) w.style.display = 'flex';
    appendGmMsg({ reply: data.message, mode: 'novel', graph_hits: 0, confidence: 1, is_command: true });
    toast(`Imported novel into slot '${data.slot}'`);
    if (graphLoaded) loadGraph();
  } else toast(data.error || 'Failed to import novel');
});
$('#web-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const query = $('#web-query').value.trim();
  if (!query) return;
  $('#web-modal').close();
  const loader = appendThinking();
  const res = await fetch('/api/web', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query })
  });
  const data = await res.json();
  loader.remove();
  if (data.ok) {
    applyState(data.state);
    appendGmMsg({ reply: `[Web: ${data.title} (${data.source_kind})]\n${data.text}\nSource: ${data.url}`, mode: 'web-rag', graph_hits: 1, confidence: 0.78, sources: [`web:${data.source_kind}`], is_command: false });
    toast(data.message);
    if (graphLoaded) loadGraph();
  } else toast(data.error || 'Web lookup failed');
});

/* Modals */
document.querySelectorAll('[data-close]').forEach(btn => {
  btn.addEventListener('click', () => $('#' + btn.dataset.close).close());
});
$('#save-as-open').addEventListener('click', () => $('#slot-modal').showModal());
$('#new-adv-btn').addEventListener('click', () => $('#reset-modal').showModal());

$('#teach-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const fact = $('#teach-input').value.trim();
  if (!fact) return;
  const res = await fetch('/api/teach', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fact })
  });
  const data = await res.json();
  $('#teach-modal').close();
  $('#teach-input').value = '';
  if (data.ok) {
    applyState(data.state);
    toast(data.message);
    appendGmMsg({ reply: data.message, mode: 'teach', graph_hits: 1, confidence: 1, is_command: true });
    if (graphLoaded) loadGraph();
  } else toast(data.error || 'Failed to save fact');
});

$('#slot-form').addEventListener('submit', async (e) => {
  e.preventDefault();
  const slot = $('#slot-input').value.trim();
  if (!slot) return;
  const res = await fetch('/api/save-as', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ slot })
  });
  const data = await res.json();
  $('#slot-modal').close();
  $('#slot-input').value = '';
  if (data.ok) { applyState(data.state); toast(data.message); }
  else toast(data.error || 'Invalid slot name');
});

$('#confirm-reset').addEventListener('click', async () => {
  const res = await fetch('/api/reset', { method: 'POST' });
  const data = await res.json();
  $('#reset-modal').close();
  if (data.ok) {
    applyState(data.state);
    chatCol.querySelectorAll('.msg').forEach(m => m.remove());
    const w = $('#welcome'); if (w) w.style.display = 'flex';
    toast(data.message);
    if (graphLoaded) loadGraph();
  }
});

/* World Graph Canvas */
const COLORS = { entity:'#f2c14e', topic:'#a78bfa', fact:'#4ade80', turn:'#94a3b8', concept:'#60a5fa' };
const ECOLORS = { allied_with:'#22c55e', hostile_to:'#ef4444', contradicts:'#ec4899', quest_for:'#f97316', located_in:'#38bdf8', carries:'#2dd4bf', knows:'#a3e635' };
const canvas = $('#c'), ctx = canvas.getContext('2d');
let gNodes = [], gEdges = [], gById = new Map(), gSel = null;
let cam = { x:0, y:0, z:1 }, drag = null, moved = false;

function resizeGraph() {
  const r = canvas.parentElement.getBoundingClientRect();
  if (!r.width || !r.height) return;
  canvas.width = r.width * devicePixelRatio;
  canvas.height = r.height * devicePixelRatio;
  drawGraph();
}
window.addEventListener('resize', () => { if (currentView === 'graph') resizeGraph(); });

function layoutGraph(rawNodes, rawEdges) {
  const n = rawNodes.length;
  gNodes = rawNodes.map((nd, i) => {
    const a = (i / Math.max(1, n)) * Math.PI * 2;
    const rad = nd.kind === 'entity' ? 140 : nd.kind === 'topic' ? 230 : 320;
    return Object.assign({}, nd, { x: Math.cos(a)*rad, y: Math.sin(a)*rad, vx:0, vy:0, r: nd.kind==='entity'?8:nd.kind==='topic'?6:4.5 });
  });
  gById = new Map(gNodes.map(nd => [nd.id, nd]));
  gEdges = rawEdges.filter(e => gById.has(e.from) && gById.has(e.to));
  for (let it = 0; it < 55; it++) {
    for (let i = 0; i < gNodes.length; i++) {
      const a = gNodes[i];
      a.vx -= a.x * 0.004; a.vy -= a.y * 0.004;
      for (let j = i + 1; j < gNodes.length; j++) {
        const b = gNodes[j];
        const dx = b.x - a.x, dy = b.y - a.y, d2 = dx*dx + dy*dy + 1;
        if (d2 < 12000) {
          const f = 90 / d2;
          a.vx -= dx*f; a.vy -= dy*f; b.vx += dx*f; b.vy += dy*f;
        }
      }
    }
    for (const e of gEdges) {
      const a = gById.get(e.from), b = gById.get(e.to);
      const dx = b.x - a.x, dy = b.y - a.y, f = 0.015;
      a.vx += dx*f; a.vy += dy*f; b.vx -= dx*f; b.vy -= dy*f;
    }
    for (const nd of gNodes) { nd.vx *= 0.72; nd.vy *= 0.72; nd.x += nd.vx; nd.y += nd.vy; }
  }
}

function visibleNodes() {
  const kf = new Set([...document.querySelectorAll('.kf:checked')].map(x => x.value));
  const q = $('#g-search').value.trim().toLowerCase();
  const vis = new Set();
  for (const nd of gNodes) {
    if (!kf.has(nd.kind)) continue;
    if (q && !(nd.label.toLowerCase().includes(q) || nd.content.toLowerCase().includes(q))) continue;
    vis.add(nd.id);
  }
  return vis;
}

function drawGraph() {
  const w = canvas.width, h = canvas.height, dpr = devicePixelRatio;
  if (!w || !h) return;
  const dark = effectiveScheme() === 'dark';
  ctx.setTransform(1,0,0,1,0,0);
  ctx.fillStyle = dark ? '#0f1012' : '#f8fafd';
  ctx.fillRect(0,0,w,h);
  ctx.translate(w/2 + cam.x*dpr, h/2 + cam.y*dpr);
  ctx.scale(cam.z*dpr, cam.z*dpr);
  const vis = visibleNodes();
  ctx.lineWidth = 1;
  for (const e of gEdges) {
    if (!vis.has(e.from) || !vis.has(e.to)) continue;
    const a = gById.get(e.from), b = gById.get(e.to);
    ctx.strokeStyle = ECOLORS[e.kind] || (dark ? 'rgba(154,160,166,0.22)' : 'rgba(95,99,104,0.22)');
    ctx.globalAlpha = ECOLORS[e.kind] ? 0.85 : 0.4;
    ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
  }
  ctx.globalAlpha = 1;
  ctx.font = '10px system-ui,sans-serif';
  for (const nd of gNodes) {
    if (!vis.has(nd.id)) continue;
    ctx.fillStyle = COLORS[nd.kind] || '#60a5fa';
    ctx.beginPath(); ctx.arc(nd.x, nd.y, nd.r, 0, Math.PI*2); ctx.fill();
    if (gSel && gSel.id === nd.id) {
      ctx.strokeStyle = dark ? '#ffffff' : '#1f1f1f'; ctx.lineWidth = 2; ctx.stroke(); ctx.lineWidth = 1;
    }
    if (nd.kind === 'entity' || nd.kind === 'topic' || cam.z > 1.35 || (gSel && gSel.id===nd.id)) {
      ctx.fillStyle = dark ? '#e3e3e3' : '#1f1f1f';
      ctx.fillText(nd.label.slice(0,22), nd.x + nd.r + 3, nd.y + 3);
    }
  }
}

async function loadGraph() {
  const res = await fetch('/api/graph');
  const data = await res.json();
  graphLoaded = true;
  $('#g-stats').textContent = `Nodes: ${data.stats.nodes} • Edges: ${data.stats.edges}\nFacts: ${data.stats.facts} • Entities: ${data.stats.entities}\nScene: ${data.scene} • Conflicts: ${data.conflicts}`;
  layoutGraph(data.nodes, data.edges);
  resizeGraph();
}

canvas.addEventListener('mousedown', e => { drag = { x:e.clientX, y:e.clientY, ox:cam.x, oy:cam.y }; moved = false; });
window.addEventListener('mousemove', e => {
  if (!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if (Math.abs(dx)+Math.abs(dy) > 3) moved = true;
  cam.x = drag.ox + dx; cam.y = drag.oy + dy; drawGraph();
});
window.addEventListener('mouseup', e => {
  if (drag && !moved && currentView === 'graph') {
    const r = canvas.getBoundingClientRect();
    const px = (e.clientX - r.left - r.width/2 - cam.x) / cam.z;
    const py = (e.clientY - r.top - r.height/2 - cam.y) / cam.z;
    const vis = visibleNodes();
    let best = null, bd = 14 / cam.z;
    for (const nd of gNodes) {
      if (!vis.has(nd.id)) continue;
      const d = Math.hypot(nd.x - px, nd.y - py);
      if (d < bd) { bd = d; best = nd; }
    }
    gSel = best;
    const el = $('#g-detail');
    if (best) el.innerHTML = `<span class="badge known">${esc(best.kind)}</span> <b>#${best.id} ${esc(best.label)}</b>\nweight: ${best.weight} • access: ${best.access}\ntags: ${(best.tags||[]).map(esc).join(', ')||'none'}\n\n${esc(best.content)}`;
    else el.textContent = 'Click any node on the canvas to inspect its content, weight, and tags.';
    drawGraph();
  }
  drag = null;
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  cam.z = Math.max(0.25, Math.min(4.0, cam.z * (e.deltaY < 0 ? 1.12 : 0.89)));
  drawGraph();
}, { passive: false });
$('#g-search').addEventListener('input', drawGraph);
document.querySelectorAll('.kf').forEach(el => el.addEventListener('change', drawGraph));
$('#g-reset').addEventListener('click', () => { cam = { x:0, y:0, z:1 }; drawGraph(); });
$('#g-refresh').addEventListener('click', loadGraph);

/* Boot */
fetch('/api/state').then(r => r.json()).then(applyState).catch(() => toast('Failed to load initial state'));
</script>
</body>
</html>
"##;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_json_and_http_responses_are_well_formed() {
        let mut engine = ChatbotEngine::from_builtin();
        engine.respond("I meet Mara Voss at the Lantern and Anchor Tavern.");
        engine.respond("Mara Voss trusts me.");
        let json = graph_to_json(&engine, 80);

        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"nodes\":["));
        assert!(json.contains("\"edges\":["));
        assert!(json.contains("Mara Voss"));
        assert!(json.contains("allied"));

        let ok_html = String::from_utf8(build_http_response("GET / HTTP/1.1", &json)).unwrap();
        assert!(ok_html.starts_with("HTTP/1.1 200 OK"));
        assert!(ok_html.contains("Chronicle GM"));
        assert!(!ok_html.contains("https://") && !ok_html.contains("http://"));

        let ok_json = String::from_utf8(build_http_response("GET /api/graph HTTP/1.1", &json)).unwrap();
        assert!(ok_json.starts_with("HTTP/1.1 200 OK"));
        assert!(ok_json.contains("application/json"));

        let not_found = String::from_utf8(build_http_response("GET /nope HTTP/1.1", &json)).unwrap();
        assert!(not_found.starts_with("HTTP/1.1 404 Not Found"));
        let bad_method = String::from_utf8(build_http_response("POST / HTTP/1.1", &json)).unwrap();
        assert!(bad_method.starts_with("HTTP/1.1 405 Method Not Allowed"));
    }

    #[test]
    fn interactive_api_chat_roll_scene_and_json_helpers() {
        assert_eq!(
            json_get_string("{\"message\":\"hello \\\"world\\\"\\nline2\"}", "message").as_deref(),
            Some("hello \"world\"\nline2")
        );
        assert_eq!(json_get_bool("{\"positive\": true}", "positive"), Some(true));
        assert_eq!(json_get_bool("{\"positive\":false}", "positive"), Some(false));

        let mut engine = ChatbotEngine::from_builtin();
        let chat_resp = String::from_utf8(handle_interactive_request(
            "POST",
            "/api/chat",
            "{\"message\":\"My name is Lira and I am a ranger\"}",
            &mut engine,
            None,
        ))
        .unwrap();
        assert!(chat_resp.starts_with("HTTP/1.1 200 OK"));
        assert!(chat_resp.contains("Lira"));

        let scene_resp = String::from_utf8(handle_interactive_request(
            "POST",
            "/api/scene",
            "{\"scene\":\"stealth\"}",
            &mut engine,
            None,
        ))
        .unwrap();
        assert!(scene_resp.contains("\"scene\":\"stealth\""));

        let roll_resp = String::from_utf8(handle_interactive_request(
            "POST",
            "/api/roll",
            "{\"expr\":\"2d6+3\"}",
            &mut engine,
            None,
        ))
        .unwrap();
        assert!(roll_resp.contains("\"ok\":true"));

        let state_resp = String::from_utf8(handle_interactive_request(
            "GET",
            "/api/state",
            "",
            &mut engine,
            None,
        ))
        .unwrap();
        assert!(state_resp.contains("\"name\":\"Lira\""));
        assert!(state_resp.contains("\"role\":\"ranger\""));

        let dot_resp = String::from_utf8(handle_interactive_request(
            "GET",
            "/api/export-dot",
            "",
            &mut engine,
            None,
        ))
        .unwrap();
        assert!(dot_resp.contains("digraph WorldGraph"));
    }
}
