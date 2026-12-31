use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use graph_chat_rs::chat::{ChatResponse, ChatbotEngine};

const DEFAULT_DATA_DIR: &str = "./data";
const MODEL_FILENAME: &str = "model.ckpt";
const GRAPH_FILENAME: &str = "graph.db";
const CHARACTER_FILENAME: &str = "character.sheet";
const DEFAULT_GRAPH_LIMIT: usize = 12;
const DEFAULT_SEARCH_HOPS: usize = 2;
const DEFAULT_SEARCH_TOP_K: usize = 10;
const DEFAULT_CONTINUE_TOKENS: usize = 24;
const DEFAULT_DECAY_FACTOR: f64 = 0.95;
const DEFAULT_MIN_WEIGHT: f64 = 0.1;

#[derive(Debug, Default)]
struct CliOptions {
    data_dir: PathBuf,
    train_file: Option<PathBuf>,
    train_dir: Option<PathBuf>,
    ask_query: Option<String>,
    show_stats: bool,
    reset: bool,
    show_help: bool,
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
            "--reset" => {
                opts.reset = true;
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

fn run(opts: CliOptions) -> Result<(), String> {
    let model_path = opts.data_dir.join(MODEL_FILENAME);
    let graph_path = opts.data_dir.join(GRAPH_FILENAME);
    let char_path = opts.data_dir.join(CHARACTER_FILENAME);

    let one_shot = opts.reset
        || opts.train_file.is_some()
        || opts.train_dir.is_some()
        || opts.ask_query.is_some()
        || opts.show_stats;

    let mut engine = if opts.reset {
        reset_state(&model_path, &graph_path, &char_path)?
    } else {
        ChatbotEngine::load_or_init_all(&model_path, &graph_path, &char_path)
    };

    if opts.reset {
        println!(
            "State reset and re-initialized from built-in corpus at {}.",
            opts.data_dir.display()
        );
    }

    if let Some(train_path) = opts.train_file.as_deref() {
        let count = engine
            .ingest_file(train_path)
            .map_err(|e| format!("failed to train from {}: {e}", train_path.display()))?;
        save_engine(&engine, &model_path, &graph_path, &char_path)?;
        println!(
            "Ingested {count} entries from {} and saved checkpoint.",
            train_path.display()
        );
    }

    if let Some(train_dir) = opts.train_dir.as_deref() {
        let count = engine
            .ingest_dir(train_dir)
            .map_err(|e| format!("failed to train lore pack {}: {e}", train_dir.display()))?;
        save_engine(&engine, &model_path, &graph_path, &char_path)?;
        println!(
            "Ingested {count} lore entries from {} (rebuilt BPE & embeddings) and saved checkpoint.",
            train_dir.display()
        );
    }

    if let Some(question) = opts.ask_query.as_deref() {
        let response = engine.respond(question);
        print_response(&response);
        save_engine(&engine, &model_path, &graph_path, &char_path)?;
    }

    if opts.show_stats {
        print_stats(&engine, &model_path, &graph_path, &char_path);
    }

    if one_shot {
        return Ok(());
    }

    run_repl(&mut engine, &model_path, &graph_path, &char_path)
}

fn reset_state(
    model_path: &Path,
    graph_path: &Path,
    char_path: &Path,
) -> Result<ChatbotEngine, String> {
    remove_if_exists(model_path)?;
    remove_if_exists(graph_path)?;
    remove_if_exists(char_path)?;
    let engine = ChatbotEngine::from_builtin();
    save_engine(&engine, model_path, graph_path, char_path)?;
    Ok(engine)
}

fn remove_if_exists(path: &Path) -> Result<(), String> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("failed to remove {}: {e}", path.display())),
    }
}

fn save_engine(
    engine: &ChatbotEngine,
    model_path: &Path,
    graph_path: &Path,
    char_path: &Path,
) -> Result<(), String> {
    engine.save_all(model_path, graph_path, char_path).map_err(|e| {
        format!(
            "failed to save state ({}, {}, {}): {e}",
            model_path.display(),
            graph_path.display(),
            char_path.display()
        )
    })
}

fn run_repl(
    engine: &mut ChatbotEngine,
    model_path: &Path,
    graph_path: &Path,
    char_path: &Path,
) -> Result<(), String> {
    let stats = engine.graph.stats();
    println!("graph-chat-rs — Offline Text-Based Roleplay Simulator (Stage 2: BPE + embeddings + graph memory)");
    println!(
        "Loaded: {} | World Graph: {} nodes, {} edges, {} facts, {} turns",
        engine.model.summary(),
        stats.node_count,
        stats.edge_count,
        stats.fact_count,
        stats.turn_count
    );
    println!(
        "Save dir: {} (type /help for commands, /quit to save and exit)",
        model_path.parent().unwrap_or_else(|| Path::new(".")).display()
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
            save_engine(engine, model_path, graph_path, char_path)?;
            println!(
                "EOF reached. State saved to {}.",
                model_path.parent().unwrap_or_else(|| Path::new(".")).display()
            );
            break;
        }

        let input = line.trim();
        if input.is_empty() {
            continue;
        }

        if input.starts_with('/') {
            let should_exit =
                handle_command(engine, model_path, graph_path, char_path, input, &mut step_counter)?;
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
    model_path: &Path,
    graph_path: &Path,
    char_path: &Path,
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
            print_stats(engine, model_path, graph_path, char_path);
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
            save_engine(engine, model_path, graph_path, char_path)?;
            println!(
                "Saved model to {}, graph to {}, and character sheet to {}.",
                model_path.display(),
                graph_path.display(),
                char_path.display()
            );
        }
        "/reset" => {
            *engine = reset_state(model_path, graph_path, char_path)?;
            println!("Reset state to built-in pretrained corpus and saved clean checkpoint.");
        }
        "/quit" | "/exit" => {
            save_engine(engine, model_path, graph_path, char_path)?;
            println!("State saved. Goodbye.");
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

fn print_stats(engine: &ChatbotEngine, model_path: &Path, graph_path: &Path, char_path: &Path) {
    let stats = engine.graph.stats();
    println!("=== graph-chat-rs stats ===");
    println!("Model: {}", engine.model.summary());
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
        "Files: model={}, graph={}, character={}",
        model_path.display(),
        graph_path.display(),
        char_path.display()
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
graph-chat-rs — Offline-first Rust text-based roleplay simulator with graph memory

USAGE:
  graph-chat-rs [OPTIONS]

OPTIONS:
  --data-dir <dir>    Save directory for model.ckpt, graph.db, and character.sheet (default: ./data)
  --train <file>      Ingest a local lore file into model + world graph and save
  --train-dir <dir>   Recursively ingest a Markdown/text lore pack directory and save
  --ask \"<prompt>\"    Send a single RP action/question, print GM reply, and save turn memory
  --stats             Print local lore model, world graph, and character statistics
  --reset             Clear saved campaign state and re-initialize from built-in lore
  -h, --help          Show this help message and exit

If no one-shot flag (--reset, --train, --train-dir, --ask, --stats) is given, starts an
interactive roleplay REPL. Type /help inside the REPL for interactive commands."
    );
}

fn print_repl_help() {
    println!(
        "\
Interactive roleplay & memory commands:
  /help             Show this command list
  /stats            Show local lore model, world graph, and character statistics
  /sheet            Display your persistent character sheet (stats, traits, gear, location)
  /inventory        Display items currently in your pack (/inv alias supported)
  /quests           List active quests and rumors from the world graph
  /npcs             List tracked NPCs and their dispositions (allied, hostile, known)
  /conflicts        Show detected canon contradictions resolved by recency
  /communities      Summarize clustered regions and lore themes in the world graph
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
  /save             Persist model.ckpt, graph.db, and character.sheet to the save directory
  /reset            Reset campaign state to the built-in pretrained lore corpus
  /quit, /exit      Save campaign state and exit"
    );
}
