use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use graph_chat_rs::chat::{ChatResponse, ChatbotEngine};
use graph_chat_rs::rules::SceneState;
use graph_chat_rs::webfetch::WebMode;
use graph_chat_rs::{eval, slots, web};

const DEFAULT_DATA_DIR: &str = "./data";
const MODEL_FILENAME: &str = "model.ckpt";
const GRAPH_FILENAME: &str = "graph.db";
const CHARACTER_FILENAME: &str = "character.sheet";
const RANKER_FILENAME: &str = "ranker.model";
const NOVEL_FILENAME: &str = "novel.meta";
const DEFAULT_GRAPH_LIMIT: usize = 12;
const DEFAULT_SEARCH_HOPS: usize = 2;
const DEFAULT_SEARCH_TOP_K: usize = 10;
const DEFAULT_CONTINUE_TOKENS: usize = 24;
const DEFAULT_DECAY_FACTOR: f64 = 0.95;
const DEFAULT_MIN_WEIGHT: f64 = 0.1;

#[derive(Debug, Default)]
struct CliOptions {
    data_dir: PathBuf,
    slot: Option<String>,
    train_file: Option<PathBuf>,
    train_dir: Option<PathBuf>,
    novel_file: Option<PathBuf>,
    web_auto: bool,
    ask_query: Option<String>,
    show_stats: bool,
    run_eval: bool,
    serve_port: Option<u16>,
    compact: bool,
    reset: bool,
    show_help: bool,
}

#[derive(Debug, Clone)]
struct CampaignPaths {
    base_data_dir: PathBuf,
    active_slot: Option<String>,
    active_dir: PathBuf,
    model_path: PathBuf,
    graph_path: PathBuf,
    char_path: PathBuf,
    ranker_path: PathBuf,
    novel_path: PathBuf,
}

impl CampaignPaths {
    fn from_base_and_slot(base_data_dir: PathBuf, slot: Option<&str>) -> Result<Self, String> {
        let (active_slot, active_dir) = match slot {
            Some(raw) => {
                let clean = slots::validate_slot_name(raw)?;
                let dir = slots::slot_dir(&base_data_dir, &clean)?;
                (Some(clean), dir)
            }
            None => (None, base_data_dir.clone()),
        };
        Ok(Self {
            base_data_dir,
            active_slot,
            model_path: active_dir.join(MODEL_FILENAME),
            graph_path: active_dir.join(GRAPH_FILENAME),
            char_path: active_dir.join(CHARACTER_FILENAME),
            ranker_path: active_dir.join(RANKER_FILENAME),
            novel_path: active_dir.join(NOVEL_FILENAME),
            active_dir,
        })
    }

    fn slot_paths(&self, slot: &str) -> Result<(String, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf), String> {
        let clean = slots::validate_slot_name(slot)?;
        let dir = slots::slot_dir(&self.base_data_dir, &clean)?;
        let m = dir.join(MODEL_FILENAME);
        let g = dir.join(GRAPH_FILENAME);
        let c = dir.join(CHARACTER_FILENAME);
        let r = dir.join(RANKER_FILENAME);
        let n = dir.join(NOVEL_FILENAME);
        Ok((clean, dir, m, g, c, r, n))
    }

    fn switch_to_slot(&mut self, clean_slot: String, dir: PathBuf) {
        self.active_slot = Some(clean_slot);
        self.model_path = dir.join(MODEL_FILENAME);
        self.graph_path = dir.join(GRAPH_FILENAME);
        self.char_path = dir.join(CHARACTER_FILENAME);
        self.ranker_path = dir.join(RANKER_FILENAME);
        self.novel_path = dir.join(NOVEL_FILENAME);
        self.active_dir = dir;
    }

    fn display_label(&self) -> String {
        match &self.active_slot {
            Some(name) => format!("slot '{name}' ({})", self.active_dir.display()),
            None => self.active_dir.display().to_string(),
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let opts = match parse_args(&args) {
        Ok(opts) => opts,
        Err(msg) => {
            eprintln!("Error: {msg}");
            eprintln!("Run with --help for usage information.");
            process::exit(2);
        }
    };

    if opts.show_help {
        print_cli_help();
        return;
    }

    if let Err(err) = run(opts) {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}

fn parse_args(args: &[String]) -> Result<CliOptions, String> {
    let mut opts = CliOptions {
        data_dir: PathBuf::from(DEFAULT_DATA_DIR),
        ..CliOptions::default()
    };

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                opts.show_help = true;
            }
            "--stats" => {
                opts.show_stats = true;
            }
            "--eval" => {
                opts.run_eval = true;
            }
            "--compact" => {
                opts.compact = true;
            }
            "--reset" => {
                opts.reset = true;
            }
            "--web" => {
                opts.web_auto = true;
            }
            "--novel" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing file path for --novel".to_string())?;
                if value.is_empty() {
                    return Err("file path for --novel cannot be empty".to_string());
                }
                opts.novel_file = Some(PathBuf::from(value));
                i += 1;
            }
            other if other.starts_with("--novel=") => {
                let value = &other["--novel=".len()..];
                if value.is_empty() {
                    return Err("file path for --novel cannot be empty".to_string());
                }
                opts.novel_file = Some(PathBuf::from(value));
            }
            "--serve" => {
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') {
                        let port = parse_port(next)?;
                        opts.serve_port = Some(port);
                        i += 1;
                    } else {
                        opts.serve_port = Some(web::DEFAULT_SERVE_PORT);
                    }
                } else {
                    opts.serve_port = Some(web::DEFAULT_SERVE_PORT);
                }
            }
            "--slot" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing slot name for --slot".to_string())?;
                opts.slot = Some(slots::validate_slot_name(value)?);
                i += 1;
            }
            "--data-dir" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing value for --data-dir".to_string())?;
                if value.is_empty() {
                    return Err("value for --data-dir cannot be empty".to_string());
                }
                opts.data_dir = PathBuf::from(value);
                i += 1;
            }
            "--train" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing file path for --train".to_string())?;
                if value.is_empty() {
                    return Err("file path for --train cannot be empty".to_string());
                }
                opts.train_file = Some(PathBuf::from(value));
                i += 1;
            }
            "--train-dir" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing directory path for --train-dir".to_string())?;
                if value.is_empty() {
                    return Err("directory path for --train-dir cannot be empty".to_string());
                }
                opts.train_dir = Some(PathBuf::from(value));
                i += 1;
            }
            "--ask" => {
                let value = args
                    .get(i + 1)
                    .ok_or_else(|| "missing question text for --ask".to_string())?;
                if value.trim().is_empty() {
                    return Err("question text for --ask cannot be empty".to_string());
                }
                opts.ask_query = Some(value.clone());
                i += 1;
            }
            other if other.starts_with("--serve=") => {
                let value = &other["--serve=".len()..];
                opts.serve_port = Some(parse_port(value)?);
            }
            other if other.starts_with("--slot=") => {
                let value = &other["--slot=".len()..];
                opts.slot = Some(slots::validate_slot_name(value)?);
            }
            other if other.starts_with("--data-dir=") => {
                let value = &other["--data-dir=".len()..];
                if value.is_empty() {
                    return Err("value for --data-dir cannot be empty".to_string());
                }
                opts.data_dir = PathBuf::from(value);
            }
            other if other.starts_with("--train=") => {
                let value = &other["--train=".len()..];
                if value.is_empty() {
                    return Err("file path for --train cannot be empty".to_string());
                }
                opts.train_file = Some(PathBuf::from(value));
            }
            other if other.starts_with("--train-dir=") => {
                let value = &other["--train-dir=".len()..];
                if value.is_empty() {
                    return Err("directory path for --train-dir cannot be empty".to_string());
                }
                opts.train_dir = Some(PathBuf::from(value));
            }
            other if other.starts_with("--ask=") => {
                let value = &other["--ask=".len()..];
                if value.trim().is_empty() {
                    return Err("question text for --ask cannot be empty".to_string());
                }
                opts.ask_query = Some(value.to_string());
            }
            unknown => {
                return Err(format!("unknown argument: {unknown}"));
            }
        }
        i += 1;
    }

    Ok(opts)
}

fn parse_port(raw: &str) -> Result<u16, String> {
    let port: u16 = raw
        .parse()
        .map_err(|_| format!("invalid port \"{raw}\" for --serve (expected 1..=65535)"))?;
    if port == 0 {
        return Err("port for --serve must be between 1 and 65535".to_string());
    }
    Ok(port)
}

fn file_size_or_zero(path: &Path) -> u64 {
    fs::metadata(path).map(|m| m.len()).unwrap_or(0)
}

fn run(opts: CliOptions) -> Result<(), String> {
    if opts.run_eval
        && !opts.reset
        && opts.train_file.is_none()
        && opts.train_dir.is_none()
        && opts.novel_file.is_none()
        && opts.ask_query.is_none()
        && !opts.show_stats
        && !opts.compact
        && opts.serve_port.is_none()
    {
        let report = eval::run_eval();
        println!("{}", report.format());
        return Ok(());
    }

    let mut paths = CampaignPaths::from_base_and_slot(opts.data_dir, opts.slot.as_deref())?;

    let one_shot = opts.reset
        || opts.train_file.is_some()
        || opts.train_dir.is_some()
        || opts.ask_query.is_some()
        || opts.show_stats
        || opts.run_eval
        || opts.compact
        || opts.serve_port.is_some();

    let mut engine = if opts.reset {
        reset_state(
            &paths.model_path,
            &paths.graph_path,
            &paths.char_path,
            &paths.ranker_path,
            &paths.novel_path,
        )?
    } else {
        let mut eng = ChatbotEngine::load_or_init_all(
            &paths.model_path,
            &paths.graph_path,
            &paths.char_path,
        );
        eng.load_stage4(&paths.ranker_path);
        eng.load_novel(&paths.novel_path);
        eng
    };

    if opts.web_auto {
        engine.web_mode = WebMode::Auto;
    }

    if let Some(novel_path) = opts.novel_file.as_deref() {
        let idx = engine
            .import_novel_file(novel_path, None, None)
            .map_err(|e| format!("failed to import novel {}: {e}", novel_path.display()))?;
        // Auto-create an isolated campaign slot named after the novel when --slot wasn't given.
        if paths.active_slot.is_none() {
            if let Ok((_, dir, _, _, _, _, _)) = paths.slot_paths(&idx.slug) {
                paths.switch_to_slot(idx.slug.clone(), dir);
            }
        }
        save_engine(&engine, &paths)?;
        println!("{}", idx.format_summary());
        println!("Saved novel campaign to {}.", paths.display_label());
    }

    if opts.reset {
        println!(
            "State reset and re-initialized from built-in corpus at {}.",
            paths.display_label()
        );
    }

    if let Some(train_path) = opts.train_file.as_deref() {
        let count = engine
            .ingest_file(train_path)
            .map_err(|e| format!("failed to train from {}: {e}", train_path.display()))?;
        save_engine(&engine, &paths)?;
        println!(
            "Ingested {count} entries from {} and saved checkpoint to {}.",
            train_path.display(),
            paths.display_label()
        );
    }

    if let Some(train_dir) = opts.train_dir.as_deref() {
        let count = engine
            .ingest_dir(train_dir)
            .map_err(|e| format!("failed to train lore pack {}: {e}", train_dir.display()))?;
        save_engine(&engine, &paths)?;
        println!(
            "Ingested {count} lore entries from {} (rebuilt BPE & embeddings) and saved checkpoint to {}.",
            train_dir.display(),
            paths.display_label()
        );
    }

    if let Some(question) = opts.ask_query.as_deref() {
        let response = engine.respond(question);
        print_response(&response);
        save_engine(&engine, &paths)?;
    }

    if opts.compact {
        let before_model = file_size_or_zero(&paths.model_path);
        let before_graph = file_size_or_zero(&paths.graph_path);
        save_engine(&engine, &paths)?;
        let after_model = file_size_or_zero(&paths.model_path);
        let after_graph = file_size_or_zero(&paths.graph_path);
        let before_total = before_model + before_graph;
        let after_total = after_model + after_graph;
        println!("Compacted checksummed checkpoints in {}:", paths.display_label());
        println!("  model.ckpt (v3 compact): {before_model} B -> {after_model} B");
        println!("  graph.db   (v2 compact): {before_graph} B -> {after_graph} B");
        if before_total > 0 {
            let delta_pct = (after_total as f64 - before_total as f64) / before_total as f64 * 100.0;
            println!("  total: {before_total} B -> {after_total} B ({delta_pct:+.1}%)");
        } else {
            println!("  total written: {after_total} B");
        }
    }

    if opts.run_eval {
        let report = eval::run_eval();
        println!("{}", report.format());
    }

    if opts.show_stats {
        print_stats(&engine, &paths);
    }

    if let Some(port) = opts.serve_port {
        let mut web_cfg = web::WebConfig {
            base_data_dir: paths.base_data_dir.clone(),
            active_slot: paths.active_slot.clone(),
            model_path: paths.model_path.clone(),
            graph_path: paths.graph_path.clone(),
            char_path: paths.char_path.clone(),
            ranker_path: paths.ranker_path.clone(),
            novel_path: paths.novel_path.clone(),
        };
        web::serve_interactive(&mut engine, &mut web_cfg, port)
            .map_err(|e| format!("failed to serve Roleplay Studio on 127.0.0.1:{port}: {e}"))?;
        return Ok(());
    }

    if one_shot {
        return Ok(());
    }

    run_repl(&mut engine, &mut paths)
}

fn reset_state(
    model_path: &Path,
    graph_path: &Path,
    char_path: &Path,
    ranker_path: &Path,
    novel_path: &Path,
) -> Result<ChatbotEngine, String> {
    remove_if_exists(model_path)?;
    remove_if_exists(graph_path)?;
    remove_if_exists(char_path)?;
    remove_if_exists(ranker_path)?;
    remove_if_exists(novel_path)?;
    let engine = ChatbotEngine::from_builtin();
    engine.save_all(model_path, graph_path, char_path).map_err(|e| {
        format!(
            "failed to save state ({}, {}, {}): {e}",
            model_path.display(),
            graph_path.display(),
            char_path.display()
        )
    })?;
    engine
        .save_stage4(ranker_path)
        .map_err(|e| format!("failed to save ranker ({}): {e}", ranker_path.display()))?;
    Ok(engine)
}

fn remove_if_exists(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("failed to remove {}: {e}", path.display())),
    }
}

fn save_engine(engine: &ChatbotEngine, paths: &CampaignPaths) -> Result<(), String> {
    engine
        .save_all(&paths.model_path, &paths.graph_path, &paths.char_path)
        .map_err(|e| {
            format!(
                "failed to save state ({}, {}, {}): {e}",
                paths.model_path.display(),
                paths.graph_path.display(),
                paths.char_path.display()
            )
        })?;
    engine
        .save_stage4(&paths.ranker_path)
        .map_err(|e| format!("failed to save ranker ({}): {e}", paths.ranker_path.display()))?;
    engine
        .save_novel(&paths.novel_path)
        .map_err(|e| format!("failed to save novel index ({}): {e}", paths.novel_path.display()))
}

fn run_repl(engine: &mut ChatbotEngine, paths: &mut CampaignPaths) -> Result<(), String> {
    let stats = engine.graph.stats();
    println!("graph-chat-rs — Roleplay Simulator (Stage 6: any-novel narrator + optional web grounding)");
    println!(
        "Loaded: {} | World Graph: {} nodes, {} edges, {} facts, {} turns | Scene: {} | Web: {}",
        engine.model.summary(),
        stats.node_count,
        stats.edge_count,
        stats.fact_count,
        stats.turn_count,
        engine.rules.scene.as_str(),
        engine.web_mode.as_str()
    );
    if let Some(ref novel) = engine.novel {
        println!("{}", novel.format_summary());
    }
    println!(
        "Save target: {} (type /help for commands, /quit to save and exit)",
        paths.display_label()
    );
    println!();

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    let mut step_counter: u64 = 0;

    loop {
        print!("player> ");
        io::stdout().flush().map_err(|e| format!("stdout flush failed: {e}"))?;

        line.clear();
        let bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed to read stdin: {e}"))?;
        if bytes == 0 {
            println!();
            save_engine(engine, paths)?;
            println!("EOF reached. State saved to {}.", paths.display_label());
            break;
        }

        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if input.starts_with('/') {
            let should_exit = handle_command(engine, paths, input, &mut step_counter)?;
            if should_exit {
                break;
            }
            continue;
        }

        let response = engine.respond(input);
        print_response(&response);
    }

    Ok(())
}

fn handle_command(
    engine: &mut ChatbotEngine,
    paths: &mut CampaignPaths,
    input: &str,
    step_counter: &mut u64,
) -> Result<bool, String> {
    let (cmd, rest) = match input.split_once(char::is_whitespace) {
        Some((c, r)) => (c, r.trim()),
        None => (input, ""),
    };

    match cmd {
        "/help" => {
            print_repl_help();
        }
        "/stats" => {
            print_stats(engine, paths);
        }
        "/sheet" => {
            println!("{}", engine.character.format_sheet());
        }
        "/inventory" | "/inv" => {
            println!("{}", engine.character.format_inventory());
        }
        "/quests" => {
            println!("{}", engine.graph.format_quests());
        }
        "/npcs" => {
            println!("{}", engine.graph.format_npcs());
        }
        "/conflicts" | "/contradictions" => {
            println!("{}", engine.graph.format_contradictions());
        }
        "/communities" => {
            println!("{}", engine.graph.format_communities());
        }
        "/slots" => {
            println!("{}", slots::format_slots(&paths.base_data_dir));
            if let Some(active) = &paths.active_slot {
                println!("Active slot: {active}");
            } else {
                println!("Active target: default ({})", paths.active_dir.display());
            }
        }
        "/save-as" => {
            if rest.is_empty() {
                println!("Usage: /save-as <slot>");
                return Ok(false);
            }
            match paths.slot_paths(rest) {
                Ok((clean, dir, m, g, c, r, n)) => {
                    engine.save_all(&m, &g, &c).map_err(|e| format!("save failed: {e}"))?;
                    engine.save_stage4(&r).map_err(|e| format!("ranker save failed: {e}"))?;
                    engine.save_novel(&n).map_err(|e| format!("novel save failed: {e}"))?;
                    println!(
                        "Saved campaign snapshot to slot '{clean}' ({}). Use /load {clean} to switch to it.",
                        dir.display()
                    );
                }
                Err(e) => {
                    println!("Invalid slot name: {e}");
                }
            }
        }
        "/load" => {
            if rest.is_empty() {
                println!("Usage: /load <slot>");
                return Ok(false);
            }
            match paths.slot_paths(rest) {
                Ok((clean, dir, m, g, c, r, n)) => {
                    if !dir.is_dir() || (!m.is_file() && !g.is_file()) {
                        println!(
                            "Slot '{clean}' not found in {}. Use /slots to list saved campaigns.",
                            slots::saves_root(&paths.base_data_dir).display()
                        );
                        return Ok(false);
                    }
                    let mut loaded = ChatbotEngine::load_or_init_all(&m, &g, &c);
                    loaded.load_stage4(&r);
                    loaded.load_novel(&n);
                    loaded.web_mode = engine.web_mode;
                    *engine = loaded;
                    paths.switch_to_slot(clean.clone(), dir);
                    let st = engine.graph.stats();
                    println!(
                        "Loaded slot '{clean}' ({} nodes, {} edges, {} facts, scene: {}).",
                        st.node_count, st.edge_count, st.fact_count, engine.rules.scene
                    );
                }
                Err(e) => {
                    println!("Invalid slot name: {e}");
                }
            }
        }
        "/novel" => {
            if rest.is_empty() {
                if let Some(ref novel) = engine.novel {
                    println!("{}", novel.format_summary());
                } else {
                    println!("Usage: /novel <path-to-novel.txt|.md>");
                }
                return Ok(false);
            }
            let path = Path::new(rest);
            match engine.import_novel_file(path, None, None) {
                Ok(idx) => {
                    if let Ok((clean, dir, _, _, _, _, _)) = paths.slot_paths(&idx.slug) {
                        paths.switch_to_slot(clean, dir);
                    }
                    save_engine(engine, paths)?;
                    println!("{}", idx.format_summary());
                    println!("Saved novel campaign to {}.", paths.display_label());
                }
                Err(e) => println!("Failed to import novel {}: {e}", path.display()),
            }
        }
        "/novel-char" => {
            if rest.is_empty() {
                println!("Usage: /novel-char <character name>");
                return Ok(false);
            }
            if let Some(ref mut novel) = engine.novel {
                novel.set_active_character(rest);
                engine.character.set_name(rest);
                save_engine(engine, paths)?;
                println!("Active POV character set to \"{}\".", rest);
            } else {
                println!("No novel loaded yet. Import one with /novel <file>.");
            }
        }
        "/chapter" => {
            if let Some(ref mut novel) = engine.novel {
                if rest.is_empty() {
                    for ch in &novel.chapters {
                        let mark = if ch.index == novel.starting_chapter { "*" } else { " " };
                        println!(" {mark} Ch. {}: {} ({} words, mood: {})", ch.index, ch.title, ch.word_count, ch.mood);
                    }
                } else if let Ok(n) = rest.parse::<usize>() {
                    let ch = novel.set_starting_chapter(n);
                    save_engine(engine, paths)?;
                    println!("Active starting chapter set to Ch. {ch}.");
                } else {
                    println!("Usage: /chapter [chapter-number]");
                }
            } else {
                println!("No novel loaded yet. Import one with /novel <file>.");
            }
        }
        "/web" => {
            if rest.is_empty() {
                println!("Usage: /web <query or https://url> (mode: {})", engine.web_mode.as_str());
                return Ok(false);
            }
            match engine.web_lookup_and_cache(rest) {
                Ok(snip) => {
                    save_engine(engine, paths)?;
                    println!("[Web: {} ({})]\n{}\nSource: {}\n(Cached into graph memory & local model.)", snip.title, snip.source_kind, snip.text, snip.url);
                }
                Err(e) => println!("Web lookup error: {e}"),
            }
        }
        "/web-mode" => {
            if rest.is_empty() {
                println!("Web mode: {} (options: off | on-demand | auto)", engine.web_mode.as_str());
            } else if let Some(m) = WebMode::parse(rest) {
                engine.web_mode = m;
                println!("Web mode set to: {}", m.as_str());
            } else {
                println!("Usage: /web-mode [off|on-demand|auto]");
            }
        }
        "/roll" => {
            let expr = if rest.is_empty() { "d20" } else { rest };
            match engine.rules.roll_expr(expr) {
                Ok(roll) => println!("{}", roll.format()),
                Err(e) => println!("Roll error: {e}"),
            }
        }
        "/scene" => {
            if rest.is_empty() {
                println!("{}", engine.rules.format_scene());
            } else if let Some(next) = SceneState::parse(rest) {
                let prev = engine.rules.set_scene(next);
                println!(
                    "Scene transitioned: {} -> {}\n  {}",
                    prev,
                    next,
                    next.hint()
                );
            } else {
                println!("Usage: /scene [exploration|social|stealth|combat|rest]");
            }
        }
        "/explain" => {
            println!("{}", engine.format_last_explanation());
        }
        "/good" => match engine.submit_feedback(true) {
            Ok(msg) => println!("{msg}"),
            Err(msg) => println!("{msg}"),
        },
        "/bad" => match engine.submit_feedback(false) {
            Ok(msg) => println!("{msg}"),
            Err(msg) => println!("{msg}"),
        },
        "/ranker-stats" => {
            println!("{}", engine.ranker.stats_summary());
        }
        "/export-dot" => {
            if rest.is_empty() {
                println!("Usage: /export-dot <file.dot>");
                return Ok(false);
            }
            let path = Path::new(rest);
            match engine.graph.export_dot_to_file(path) {
                Ok(()) => {
                    println!("Exported Graphviz DOT world map to {}.", path.display());
                }
                Err(e) => {
                    println!("Failed to export DOT map to {}: {e}", path.display());
                }
            }
        }
        "/prune" => {
            let min_weight = if rest.is_empty() {
                0.5
            } else {
                match rest.parse::<f64>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => v,
                    _ => {
                        println!("Usage: /prune [non-negative-min-weight]");
                        return Ok(false);
                    }
                }
            };
            let report = engine.graph.prune_stale(min_weight);
            println!(
                "Pruned {} stale nodes and {} edges below weight {min_weight:.2} (pinned canon & active quests preserved).",
                report.removed_nodes, report.removed_edges
            );
        }
        "/consolidate" => {
            let threshold = if rest.is_empty() {
                0.80
            } else {
                match rest.parse::<f64>() {
                    Ok(v) if v.is_finite() && (0.5..=1.0).contains(&v) => v,
                    _ => {
                        println!("Usage: /consolidate [similarity-threshold 0.5..=1.0]");
                        return Ok(false);
                    }
                }
            };
            let report = engine.graph.consolidate_duplicates(threshold);
            println!(
                "Consolidated {} duplicate facts (removed {} nodes, {} redundant edges at threshold={threshold:.2}).",
                report.merged_facts, report.removed_nodes, report.removed_edges
            );
        }
        "/graph" => {
            let limit = if rest.is_empty() {
                DEFAULT_GRAPH_LIMIT
            } else {
                match rest.parse::<usize>() {
                    Ok(n) if n > 0 => n,
                    _ => {
                        println!("Usage: /graph [positive-integer]");
                        return Ok(false);
                    }
                }
            };
            println!("{}", engine.graph.format_summary(limit));
        }
        "/search" => {
            if rest.is_empty() {
                println!("Usage: /search <query>");
                return Ok(false);
            }
            let hits = engine
                .graph
                .retrieve_relevant(rest, DEFAULT_SEARCH_HOPS, DEFAULT_SEARCH_TOP_K);
            if hits.is_empty() {
                println!("No relevant graph nodes found for \"{rest}\".");
            } else {
                println!("Top {} graph hits for \"{rest}\":", hits.len());
                for (rank, (score, node, hops)) in hits.iter().enumerate() {
                    let preview = compact_preview(&node.content, 100);
                    println!(
                        "  {}. [{}] #{} {} (score={:.3}, hops={}, w={:.2}, hits={}): {}",
                        rank + 1,
                        node.kind,
                        node.id,
                        node.label,
                        score,
                        hops,
                        node.weight,
                        node.access_count,
                        preview
                    );
                }
            }
        }
        "/teach" => {
            if rest.is_empty() {
                println!("Usage: /teach <fact>");
                return Ok(false);
            }
            let node_id = engine.teach_fact(rest);
            println!("Learned fact as graph node #{node_id} and updated local model.");
        }
        "/train" => {
            if rest.is_empty() {
                println!("Usage: /train <path>");
                return Ok(false);
            }
            let path = Path::new(rest);
            match engine.ingest_file(path) {
                Ok(count) => {
                    println!("Ingested {count} entries from {}.", path.display());
                }
                Err(e) => {
                    println!("Failed to train from {}: {e}", path.display());
                }
            }
        }
        "/train-dir" => {
            if rest.is_empty() {
                println!("Usage: /train-dir <path>");
                return Ok(false);
            }
            let path = Path::new(rest);
            match engine.ingest_dir(path) {
                Ok(count) => {
                    println!(
                        "Ingested {count} lore entries from {} (rebuilt BPE & embeddings).",
                        path.display()
                    );
                }
                Err(e) => {
                    println!("Failed to train lore pack {}: {e}", path.display());
                }
            }
        }
        "/continue" => {
            if rest.is_empty() {
                println!("Usage: /continue <seed>");
                return Ok(false);
            }
            *step_counter = step_counter.wrapping_add(1);
            let rng_seed = make_seed(rest, *step_counter);
            let continuation =
                engine
                    .model
                    .generate_continuation(rest, DEFAULT_CONTINUE_TOKENS, rng_seed);
            if continuation.trim().is_empty() {
                println!("(No continuation available from current local n-gram model.)");
            } else {
                println!("{continuation}");
            }
        }
        "/decay" => {
            engine.graph.apply_decay(DEFAULT_DECAY_FACTOR, DEFAULT_MIN_WEIGHT);
            println!(
                "Applied memory decay (factor={DEFAULT_DECAY_FACTOR:.2}, min_weight={DEFAULT_MIN_WEIGHT:.2})."
            );
        }
        "/save" => {
            save_engine(engine, paths)?;
            println!(
                "Saved campaign to {} (model={}, graph={}, sheet={}, ranker={}, novel={}).",
                paths.display_label(),
                paths.model_path.display(),
                paths.graph_path.display(),
                paths.char_path.display(),
                paths.ranker_path.display(),
                paths.novel_path.display()
            );
        }
        "/reset" => {
            *engine = reset_state(
                &paths.model_path,
                &paths.graph_path,
                &paths.char_path,
                &paths.ranker_path,
                &paths.novel_path,
            )?;
            println!(
                "Reset {} to built-in pretrained corpus and saved clean checkpoint.",
                paths.display_label()
            );
        }
        "/quit" | "/exit" => {
            save_engine(engine, paths)?;
            println!("State saved to {}. Goodbye.", paths.display_label());
            return Ok(true);
        }
        unknown => {
            println!("Unknown command: {unknown}. Type /help for available commands.");
        }
    }

    Ok(false)
}

fn print_response(resp: &ChatResponse) {
    let sources = if resp.sources.is_empty() {
        "none".to_string()
    } else {
        resp.sources.join(", ")
    };
    println!("gm> {}", resp.reply);
    println!(
        "  [mode: {} | graph_hits: {} | conf: {:.2} | sources: {}]",
        resp.mode, resp.graph_hits, resp.confidence, sources
    );
}

fn print_stats(engine: &ChatbotEngine, paths: &CampaignPaths) {
    let stats = engine.graph.stats();
    println!("=== graph-chat-rs stats ===");
    println!("Target: {}", paths.display_label());
    println!("Model: {}", engine.model.summary());
    if let Some(ref novel) = engine.novel {
        println!("{}", novel.format_summary());
    }
    println!(
        "World Graph: {} nodes ({} facts, {} concepts, {} entities, {} topics, {} turns), {} edges",
        stats.node_count,
        stats.fact_count,
        stats.concept_count,
        stats.entity_count,
        stats.topic_count,
        stats.turn_count,
        stats.edge_count
    );
    println!(
        "Character: {} | Role: {} | Location: {} | Items: {}",
        engine.character.name.as_deref().unwrap_or("(unnamed)"),
        engine.character.role.as_deref().unwrap_or("(unset)"),
        engine.character.location.as_deref().unwrap_or("(unknown)"),
        engine.character.inventory.len()
    );
    println!(
        "Scene: {} | Web: {} | {}",
        engine.rules.scene,
        engine.web_mode.as_str(),
        engine.ranker.stats_summary()
    );
    println!(
        "Files: model={} ({} B), graph={} ({} B), character={} ({} B), ranker={} ({} B), novel={} ({} B)",
        paths.model_path.display(),
        file_size_or_zero(&paths.model_path),
        paths.graph_path.display(),
        file_size_or_zero(&paths.graph_path),
        paths.char_path.display(),
        file_size_or_zero(&paths.char_path),
        paths.ranker_path.display(),
        file_size_or_zero(&paths.ranker_path),
        paths.novel_path.display(),
        file_size_or_zero(&paths.novel_path)
    );
}

fn compact_preview(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let preview: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    }
}

fn make_seed(text: &str, counter: u64) -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9e37_79b9_7f4a_7c15);
    let mut h = nanos ^ counter.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    if h == 0 { 1 } else { h }
}

fn print_cli_help() {
    println!(
        "\
graph-chat-rs — Offline-first Rust roleplay simulator with graph memory & optional web grounding

USAGE:
  graph-chat-rs [OPTIONS]

OPTIONS:
  --data-dir <dir>    Base save directory (default: ./data)
  --slot <name>       Use an isolated campaign save slot under <data-dir>/saves/<name>
  --novel <file>      Import any .txt/.md novel as a roleplay world (auto-creates a save slot)
  --web               Enable automatic web lookup (Wikipedia / public URLs) on low confidence
  --train <file>      Ingest a local lore file into model + world graph and save
  --train-dir <dir>   Recursively ingest a Markdown/text lore pack directory and save
  --ask \"<prompt>\"    Send a single RP action/question, print GM reply, and save turn memory
  --eval              Run the offline roleplay & graph-recall benchmark suite and exit
  --serve [port]      Serve the localhost-only Roleplay Studio UI & graph viewer (default: 7878)
  --compact           Re-save checkpoints in compact checksummed format and print size delta
  --stats             Print local lore model, world graph, character, scene, web, and ranker stats
  --reset             Clear saved campaign state and re-initialize from built-in lore
  -h, --help          Show this help message and exit

If no one-shot flag (--reset, --train, --train-dir, --ask, --eval, --serve, --compact, --stats)
is given, starts an interactive roleplay REPL. Type /help inside the REPL for commands."
    );
}

fn print_repl_help() {
    println!(
        "\
Interactive roleplay & memory commands:
  /help             Show this command list
  /stats            Show local lore model, world graph, character, scene, web, and ranker stats
  /novel [file]     Import any .txt/.md novel (auto-creates slot) or show active novel summary
  /novel-char <n>   Switch active POV character in the loaded novel
  /chapter [n]      List chapters or jump to starting chapter n
  /web <q|url>      Look up canon info on Wikipedia or fetch a public URL and cache in graph
  /web-mode [m]     Show or set web mode (off | on-demand | auto)
  /sheet            Display your persistent character sheet (stats, traits, gear, location)
  /inventory        Display items currently in your pack (/inv alias supported)
  /quests           List active quests and rumors from the world graph
  /npcs             List tracked NPCs and their dispositions (allied, hostile, known)
  /conflicts        Show detected canon contradictions resolved by recency
  /communities      Summarize clustered regions and lore themes in the world graph
  /slots            List named campaign save slots under <data-dir>/saves/
  /save-as <slot>   Save a snapshot of the current campaign to a named save slot
  /load <slot>      Switch to and load a named campaign save slot
  /roll [expr]      Roll deterministic local dice (default: d20; e.g. 2d6+3)
  /scene [state]    Show or switch scene state (exploration|social|stealth|combat|rest)
  /explain          Show multi-hop graph paths & coref resolutions behind the last reply
  /good, /bad       Train the local MLP reranker on the last response's retrieval features
  /ranker-stats     Show MLP reranker architecture, feedback counts, and last BCE loss
  /export-dot <f>   Export the world graph as a Graphviz DOT map file
  /prune [w]        Prune stale nodes below weight w (default: 0.50; keeps pinned/quests)
  /consolidate [t]  Merge duplicate facts above Jaccard threshold t (default: 0.80)
  /graph [n]        Show a summary of up to n world graph nodes (default: {DEFAULT_GRAPH_LIMIT})
  /search <query>   Run spreading-activation recall over lore and story memory
  /teach <fact>     Store canon world lore or a note in graph memory + local model
  /train <path>     Ingest a local lore file (topic|text or blank-line paragraphs)
  /train-dir <dir>  Recursively ingest a directory of .md/.txt lore packs
  /continue <seed>  Generate lore/story continuation from the local n-gram model
  /decay            Apply gentle memory weight decay (factor={DEFAULT_DECAY_FACTOR:.2})
  /save             Persist model, graph, character sheet, ranker, and novel index to active target
  /reset            Reset active campaign state to the built-in pretrained lore corpus
  /quit, /exit      Save active campaign state and exit"
    );
}


