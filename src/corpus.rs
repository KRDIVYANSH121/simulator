use std::fs;
use std::io;
use std::path::Path;

/// A single built-in offline pretrained roleplay lore or engine entry.
#[derive(Debug, Clone, Copy)]
pub struct PretrainedEntry {
    pub id: &'static str,
    pub topic: &'static str,
    pub tags: &'static [&'static str],
    pub text: &'static str,
}

/// Returns the curated built-in offline pretrained corpus tailored for a
/// text-based roleplay simulator powered by graph memory: locations, NPCs,
/// factions, items/relics, quests/rumors, RP mechanics, and engine self-description.
pub fn default_corpus() -> Vec<PretrainedEntry> {
    vec![
        // --- Engine self-description (4) ---
        PretrainedEntry {
            id: "self-01",
            topic: "self",
            tags: &["roleplay", "offline", "identity", "rust", "gm"],
            text: "I am graph-chat-rs, an offline text-based roleplay simulator and game master written in pure Rust with zero external AI APIs.",
        },
        PretrainedEntry {
            id: "self-02",
            topic: "self",
            tags: &["architecture", "graph-rag", "memory", "model"],
            text: "I pair a local pretrained BM25 TF-IDF lore model and n-gram flavor generator with a persistent KnowledgeGraph that remembers your character, items, locations, NPCs, and turns via spreading activation.",
        },
        PretrainedEntry {
            id: "self-03",
            topic: "self",
            tags: &["teach", "train", "worldbuilding", "persistence"],
            text: "You can add custom world lore with /teach <fact> or import full lore packs with /train <file>; both the model checkpoint and story graph persist locally on disk.",
        },
        PretrainedEntry {
            id: "self-04",
            topic: "self",
            tags: &["privacy", "local", "offline", "commands"],
            text: "Every prompt, emote, inventory update, and NPC encounter stays on your machine. Try saying your name, picking up items, entering places, using *actions*, or checking your inventory.",
        },
        // --- Starter Settings & Locations (10) ---
        PretrainedEntry {
            id: "loc-01",
            topic: "location",
            tags: &["tavern", "lantern", "anchor", "starter", "haven"],
            text: "The Lantern and Anchor Tavern glows with amber hearthlight, smelling of spiced ale, wet pine, and cedar smoke. Travelers gather around scarred oak tables while maps hang behind the counter.",
        },
        PretrainedEntry {
            id: "loc-02",
            topic: "location",
            tags: &["forest", "briarwood", "woods", "wilderness"],
            text: "The Briarwood Forest wraps the valley roads in silver mist, mossy roots, and whispering canopy pines. Lantern moss clings to ancient stones where stray travelers often lose the trail.",
        },
        PretrainedEntry {
            id: "loc-03",
            topic: "location",
            tags: &["citadel", "iron", "fortress", "keep"],
            text: "The Iron Citadel rises from black basalt cliffs with hammered gates, soot-darkened watchtowers, and ringing forge yards guarded by the Iron Vanguard.",
        },
        PretrainedEntry {
            id: "loc-04",
            topic: "location",
            tags: &["ruins", "vael", "sunken", "dungeon"],
            text: "The Sunken Ruins of Vael half-drown beneath still marsh water, revealing cracked marble arches, carved star-runes, and echoing vaults that occasionally chime like a distant bronze bell.",
        },
        PretrainedEntry {
            id: "loc-05",
            topic: "location",
            tags: &["market", "starlight", "bazaar", "trade"],
            text: "The Starlight Market opens under strung glass lanterns at dusk, where caravan traders hawk silk cloaks, rare herbs, brass astrolabes, clockwork lockpicks, and whispered rumors.",
        },
        PretrainedEntry {
            id: "loc-06",
            topic: "location",
            tags: &["spire", "obsidian", "tower", "arcane"],
            text: "The Obsidian Spire pierces the clouds above the northern ridge. Scholars say its shattered apex still hums with residual static from an older age of sky-navigation.",
        },
        PretrainedEntry {
            id: "loc-07",
            topic: "location",
            tags: &["harbor", "docks", "port", "coast"],
            text: "Cinder Harbor smells of brine and tarred rope, lined with creaking piers, fog bells, and lantern-lit warehouses where smugglers meet before the midnight tide.",
        },
        PretrainedEntry {
            id: "loc-08",
            topic: "location",
            tags: &["archive", "library", "scriptorium", "lore"],
            text: "The Quiet Archive holds cedar shelves of salt-stained ledgers, wax-sealed treaties, and star charts cataloged by lantern light for anyone willing to trade a story for a page.",
        },
        PretrainedEntry {
            id: "loc-09",
            topic: "location",
            tags: &["starport", "orbital", "relay", "scifi"],
            text: "Orbital Relay Seven drifts above the rust-red moon, its docking bay buzzing with mag-lifts, amber hazard strips, coolant haze, and weary freighter crews awaiting clearance.",
        },
        PretrainedEntry {
            id: "loc-10",
            topic: "location",
            tags: &["camp", "road", "clearing", "rest"],
            text: "A sheltered stone clearing beside the king's road offers dry kindling, a cold spring, and a clear view of the ridge, making it a favored camp for scouts and couriers.",
        },
        // --- NPCs (7) ---
        PretrainedEntry {
            id: "npc-01",
            topic: "npc",
            tags: &["mara", "voss", "innkeeper", "tavern"],
            text: "Mara Voss runs the Lantern and Anchor Tavern. Sharp-eyed and calm, she keeps a ledger of missing caravans, rents warm rooms upstairs, and trades local rumors for honest news.",
        },
        PretrainedEntry {
            id: "npc-02",
            topic: "npc",
            tags: &["torin", "blacksmith", "forge", "citadel"],
            text: "Torin Ironhand is a gruff master blacksmith near the Iron Citadel gates who repairs battered blades, reinforces travel gear, and distrusts gilded noble commissions.",
        },
        PretrainedEntry {
            id: "npc-03",
            topic: "npc",
            tags: &["lyra", "scholar", "archive", "ruins"],
            text: "Scholar Lyra studies the carved star-runes of Vael inside the Quiet Archive. She offers generous silver for rubbings, cipher keys, or intact relics recovered from the sunken vaults.",
        },
        PretrainedEntry {
            id: "npc-04",
            topic: "npc",
            tags: &["kaelen", "captain", "guard", "vanguard"],
            text: "Captain Kaelen commands the Iron Vanguard gate watch. He respects discipline and verifiable proof over bravado, and posts bounties when bandits disrupt the supply road.",
        },
        PretrainedEntry {
            id: "npc-05",
            topic: "npc",
            tags: &["zev", "merchant", "market", "trader"],
            text: "Zev is a witty spice and relic merchant in the Starlight Market who always knows which caravan arrived late, who is hiring discreet couriers, and how to value strange brass curios.",
        },
        PretrainedEntry {
            id: "npc-06",
            topic: "npc",
            tags: &["bram", "ranger", "forest", "guide"],
            text: "Bram the ranger patrols the edge of Briarwood Forest with a scarred yew bow and charcoal trail maps, warning newcomers never to follow lanterns off the marked stone cairns.",
        },
        PretrainedEntry {
            id: "npc-07",
            topic: "npc",
            tags: &["seven", "archivist", "android", "starport", "scifi"],
            text: "Unit Seven-9 is the soft-spoken synth archivist aboard Orbital Relay Seven, maintaining encrypted ship logs, colony beacon records, and salvage permits across the outer belt.",
        },
        // --- Factions (5) ---
        PretrainedEntry {
            id: "fac-01",
            topic: "faction",
            tags: &["guild", "silver", "lantern", "explorers"],
            text: "The Silver Lantern Guild charters explorers, cartographers, and couriers to map unsafe roads, recover lost mail, and maintain signal beacons between frontier towns.",
        },
        PretrainedEntry {
            id: "fac-02",
            topic: "faction",
            tags: &["vanguard", "iron", "soldiers", "citadel"],
            text: "The Iron Vanguard defends the citadel passes and king's roads with heavy discipline, steel shields, and strict tolls that merchants begrudgingly pay for safety.",
        },
        PretrainedEntry {
            id: "fac-03",
            topic: "faction",
            tags: &["syndicate", "ashen", "rogues", "smugglers"],
            text: "The Ashen Syndicate operates quietly beneath the Starlight Market and Cinder Harbor, trading coded favors, safe passage, and contraband relics far from Vanguard patrols.",
        },
        PretrainedEntry {
            id: "fac-04",
            topic: "faction",
            tags: &["verdant", "circle", "druids", "forest"],
            text: "The Verdant Circle tends the old cairns and healing groves of Briarwood Forest, negotiating cautious truces with travelers who leave the ancient heartwood untouched.",
        },
        PretrainedEntry {
            id: "fac-05",
            topic: "faction",
            tags: &["voidwalkers", "scifi", "salvagers", "space"],
            text: "The Voidwalkers are independent deep-space salvagers and scouts who run light corvettes out of Orbital Relay Seven, charting derelict hulls and dead jump beacons.",
        },
        // --- Items & Relics (8) ---
        PretrainedEntry {
            id: "item-01",
            topic: "item",
            tags: &["compass", "brass", "relic", "navigation"],
            text: "The Brass Compass has no cardinal letters on its dial; instead its pale needle trembles softly toward the nearest buried star-rune or active beacon.",
        },
        PretrainedEntry {
            id: "item-02",
            topic: "item",
            tags: &["lantern", "storm", "gear", "light"],
            text: "A hooded storm lantern burns smokeless whale oil behind blue glass, pushing back marsh fog while concealing its flame from distant scouts when shuttered.",
        },
        PretrainedEntry {
            id: "item-03",
            topic: "item",
            tags: &["cipher", "key", "ruins", "puzzle"],
            text: "The Cipher Key is a heavy bronze disc etched with rotating lunar teeth designed to unlock sealed chambers inside the Sunken Ruins of Vael.",
        },
        PretrainedEntry {
            id: "item-04",
            topic: "item",
            tags: &["pendant", "moonstone", "amulet", "magic"],
            text: "A moonstone pendant grows cool near illusions and warm near old wards, making it prized by scouts entering misty ruins or enchanted groves.",
        },
        PretrainedEntry {
            id: "item-05",
            topic: "item",
            tags: &["salve", "healing", "potion", "alchemy"],
            text: "Briarroot healing salve smells sharply of crushed mint and resin, easing bruises, shallow cuts, and road fatigue when applied beside a warm fire.",
        },
        PretrainedEntry {
            id: "item-06",
            topic: "item",
            tags: &["map", "starlight", "chart", "quest"],
            text: "The Starlight Map appears blank by daylight, yet ink trails linking Cinder Harbor, the Briarwood cairns, and the Obsidian Spire glimmer faintly under moonlight.",
        },
        PretrainedEntry {
            id: "item-07",
            topic: "item",
            tags: &["dagger", "blade", "weapon", "steel"],
            text: "A balanced steel travel dagger forged near the Iron Citadel holds a keen edge for cutting rope, whittling stakes, or close-quarters defense in narrow alleys.",
        },
        PretrainedEntry {
            id: "item-08",
            topic: "item",
            tags: &["datapad", "beacon", "scifi", "tech"],
            text: "A scarred courier datapad stores encrypted telemetry fragments and orbital docking codes that can reopen sealed airlocks on derelict relay platforms.",
        },
        // --- Quests & Rumors (5) ---
        PretrainedEntry {
            id: "quest-01",
            topic: "quest",
            tags: &["caravan", "missing", "road", "mystery"],
            text: "Rumor: A spice caravan bound for the Starlight Market vanished two nights ago near the eastern Briarwood cairns, leaving behind an unlit lantern and fresh wheel tracks off the road.",
        },
        PretrainedEntry {
            id: "quest-02",
            topic: "quest",
            tags: &["bell", "ruins", "vael", "mystery"],
            text: "Quest hook: Every third midnight, a bronze bell rings from beneath the flooded arches of the Sunken Ruins of Vael. Scholar Lyra offers gold to anyone who learns what triggers it.",
        },
        PretrainedEntry {
            id: "quest-03",
            topic: "quest",
            tags: &["spire", "cipher", "obsidian", "relic"],
            text: "Quest hook: Three fragments of a bronze cipher are scattered between Mara's tavern cellar, Zev's market stall, and the Briarwood shrine; together they open the Obsidian Spire vault.",
        },
        PretrainedEntry {
            id: "quest-04",
            topic: "quest",
            tags: &["smuggler", "harbor", "syndicate", "intrigue"],
            text: "Rumor: Dockhands at Cinder Harbor saw hooded couriers loading an iron crate wrapped in salt-cloth onto a skiff bearing the Ashen Syndicate's ember mark.",
        },
        PretrainedEntry {
            id: "quest-05",
            topic: "quest",
            tags: &["relay", "distress", "scifi", "beacon"],
            text: "Quest hook: Orbital Relay Seven intercepted a looping distress ping from an unregistered shuttle drifting just outside the moon's dust shadow.",
        },
        // --- Roleplay Mechanics & Scene Cues (9) ---
        PretrainedEntry {
            id: "mech-01",
            topic: "mechanics",
            tags: &["exploration", "look", "examine", "clues"],
            text: "Exploration cue: Use look around or examine <object> to inspect doors, cairns, ledgers, tracks, and shadows for hidden clues, exits, and interactable items.",
        },
        PretrainedEntry {
            id: "mech-02",
            topic: "mechanics",
            tags: &["dialogue", "talk", "persuasion", "rumor"],
            text: "Dialogue cue: NPCs respond best to clear intent—asking about rumors, offering trades, showing faction tokens, or citing facts remembered from earlier scenes.",
        },
        PretrainedEntry {
            id: "mech-03",
            topic: "mechanics",
            tags: &["stealth", "sneak", "shadow", "rogue"],
            text: "Stealth cue: Dimming lanterns, timing footsteps with wind or harbor bells, and clinging to archway shadows help avoid guards, beasts, and watchful sentries.",
        },
        PretrainedEntry {
            id: "mech-04",
            topic: "mechanics",
            tags: &["combat", "action", "tactics", "fight"],
            text: "Combat cue: Terrain matters as much as steel—narrow doorways negate numbers, high ground widens sightlines, and disengaging early preserves strength for the real objective.",
        },
        PretrainedEntry {
            id: "mech-05",
            topic: "mechanics",
            tags: &["rest", "camp", "recovery", "night"],
            text: "Rest cue: Pausing at a warm tavern hearth or sheltered camp restores stamina, lets you review your inventory and clues, and opens quiet moments for NPC conversation.",
        },
        PretrainedEntry {
            id: "mech-06",
            topic: "mechanics",
            tags: &["barter", "trade", "gold", "market"],
            text: "Barter cue: Information, rare maps, salvage permits, and favors often carry more weight than loose coin when negotiating with merchants or syndicate fixers.",
        },
        PretrainedEntry {
            id: "mech-07",
            topic: "mechanics",
            tags: &["character", "name", "class", "identity"],
            text: "Character cue: State your name, class, or role naturally (for example, 'my name is Aria' or 'I am a ranger') so the graph memory anchors your identity across the whole campaign.",
        },
        PretrainedEntry {
            id: "mech-08",
            topic: "mechanics",
            tags: &["inventory", "items", "pickup", "memory"],
            text: "Inventory cue: Say 'I pick up <item>' or 'I take <item>' to log gear into graph memory, and ask 'inventory' at any time to review what you carry.",
        },
        PretrainedEntry {
            id: "mech-09",
            topic: "mechanics",
            tags: &["graph-memory", "recall", "continuity", "story"],
            text: "Continuity cue: Every turn, visited location, met NPC, and taught lore fact links into the knowledge graph, letting spreading activation recall connected story threads later.",
        },
    ]
}

/// Loads custom training facts or roleplay lore packs from a UTF-8 file.
///
/// Supports both:
/// - `topic|text` single-line records, and
/// - blank-line-separated paragraphs (assigned topic `"custom"`).
///
/// Lines beginning with `#` (after leading whitespace) and empty chunks are skipped.
pub fn load_custom_corpus(path: &Path) -> io::Result<Vec<(String, String)>> {
    let raw = fs::read_to_string(path)?;
    let mut out = Vec::new();
    let mut para: Vec<String> = Vec::new();

    let flush_para = |para: &mut Vec<String>, out: &mut Vec<(String, String)>| {
        if !para.is_empty() {
            let text = para.join(" ").trim().to_string();
            para.clear();
            if !text.is_empty() {
                out.push(("custom".to_string(), text));
            }
        }
    };

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            flush_para(&mut para, &mut out);
            continue;
        }
        if trimmed.starts_with('#') {
            continue;
        }

        if let Some((topic, text)) = trimmed.split_once('|') {
            let topic_clean = topic.trim();
            let text_clean = text.trim();
            let looks_like_topic = para.is_empty()
                && topic_clean.len() <= 64
                && !topic_clean.ends_with('.')
                && !topic_clean.ends_with('!')
                && !topic_clean.ends_with('?');
            if looks_like_topic {
                if !text_clean.is_empty() {
                    let final_topic = if topic_clean.is_empty() {
                        "custom"
                    } else {
                        topic_clean
                    };
                    out.push((final_topic.to_string(), text_clean.to_string()));
                }
                continue;
            }
        }

        para.push(trimmed.to_string());
    }

    flush_para(&mut para, &mut out);
    Ok(out)
}

/// A structured lore pack entry extracted from a directory of Markdown or text files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoreEntry {
    pub topic: String,
    pub tags: Vec<String>,
    pub text: String,
    pub source: String,
}

/// Parses a Markdown lore file, mapping active `#` headings to `topic` and collecting
/// heading words plus the file stem as `tags`. Skips fenced code blocks, HTML comments,
/// and horizontal rules.
pub fn load_markdown_lore(path: &Path) -> io::Result<Vec<LoreEntry>> {
    let raw = fs::read_to_string(path)?;
    let source = path
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "lore.md".to_string());
    let file_stem = path
        .file_stem()
        .map(|s| normalize_tag(&s.to_string_lossy()))
        .unwrap_or_default();

    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut para: Vec<String> = Vec::new();
    let mut in_fence = false;
    let mut in_html_comment = false;
    let mut out = Vec::new();

    let flush = |para: &mut Vec<String>,
                 stack: &[(usize, String)],
                 stem: &str,
                 src: &str,
                 out: &mut Vec<LoreEntry>| {
        if para.is_empty() {
            return;
        }
        let text = para.join(" ").trim().to_string();
        para.clear();
        if text.is_empty() {
            return;
        }
        let topic = stack
            .last()
            .map(|(_, h)| h.clone())
            .filter(|h| !h.is_empty())
            .or_else(|| (!stem.is_empty()).then(|| stem.to_string()))
            .unwrap_or_else(|| "lore".to_string());
        let mut tags = build_heading_tags(stack, stem);
        let topic_tag = normalize_tag(&topic);
        if !topic_tag.is_empty() && !tags.contains(&topic_tag) {
            tags.push(topic_tag);
        }
        out.push(LoreEntry {
            topic,
            tags,
            text,
            source: src.to_string(),
        });
    };

    for line in raw.lines() {
        let trimmed = line.trim();

        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }

        if in_html_comment {
            if trimmed.contains("-->") {
                in_html_comment = false;
            }
            continue;
        }
        if trimmed.starts_with("<!--") {
            if !trimmed.contains("-->") {
                in_html_comment = true;
            }
            continue;
        }

        if trimmed.is_empty() {
            flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
            continue;
        }

        if is_horizontal_rule(trimmed) {
            flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
            continue;
        }

        if let Some((level, heading)) = parse_md_heading(trimmed) {
            flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
            while let Some((prev_level, _)) = heading_stack.last() {
                if *prev_level >= level {
                    heading_stack.pop();
                } else {
                    break;
                }
            }
            heading_stack.push((level, heading));
            continue;
        }

        // Emit bullet items as individual lore entries so facts stay granular for retrieval.
        if let Some(item) = strip_bullet_prefix(trimmed) {
            flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
            if !item.is_empty() {
                para.push(item.to_string());
                flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
            }
            continue;
        }

        let cleaned = trimmed.trim_start_matches('>').trim();
        if !cleaned.is_empty() {
            para.push(cleaned.to_string());
        }
    }

    flush(&mut para, &heading_stack, &file_stem, &source, &mut out);
    Ok(out)
}

/// Recursively loads `.md`, `.markdown`, `.txt`, and `.lore` files from `dir`
/// in deterministic path order (skipping hidden files/directories starting with `.`).
pub fn load_lore_dir(dir: &Path) -> io::Result<Vec<LoreEntry>> {
    if !dir.exists() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("lore directory not found: {}", dir.display()),
        ));
    }
    if !dir.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("lore path is not a directory: {}", dir.display()),
        ));
    }

    let mut files = Vec::new();
    collect_lore_files(dir, &mut files)?;
    files.sort();

    let mut out = Vec::new();
    for file_path in files {
        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_lowercase())
            .unwrap_or_default();

        match ext.as_str() {
            "md" | "markdown" => {
                let mut entries = load_markdown_lore(&file_path)?;
                let rel = file_path
                    .strip_prefix(dir)
                    .unwrap_or(&file_path)
                    .to_string_lossy()
                    .to_string();
                let parent_tag = file_path
                    .parent()
                    .and_then(|p| p.strip_prefix(dir).ok())
                    .and_then(|p| p.file_name())
                    .map(|n| normalize_tag(&n.to_string_lossy()))
                    .unwrap_or_default();
                for entry in &mut entries {
                    entry.source = rel.clone();
                    if !parent_tag.is_empty() && !entry.tags.contains(&parent_tag) {
                        entry.tags.push(parent_tag.clone());
                    }
                }
                out.extend(entries);
            }
            "txt" | "lore" => {
                let entries = load_custom_corpus(&file_path)?;
                let rel = file_path
                    .strip_prefix(dir)
                    .unwrap_or(&file_path)
                    .to_string_lossy()
                    .to_string();
                let stem_tag = file_path
                    .file_stem()
                    .map(|n| normalize_tag(&n.to_string_lossy()))
                    .unwrap_or_default();
                let parent_tag = file_path
                    .parent()
                    .and_then(|p| p.strip_prefix(dir).ok())
                    .and_then(|p| p.file_name())
                    .map(|n| normalize_tag(&n.to_string_lossy()))
                    .unwrap_or_default();
                for (topic, text) in entries {
                    let mut tags = Vec::new();
                    let t_norm = normalize_tag(&topic);
                    if !t_norm.is_empty() {
                        tags.push(t_norm);
                    }
                    if !stem_tag.is_empty() && !tags.contains(&stem_tag) {
                        tags.push(stem_tag.clone());
                    }
                    if !parent_tag.is_empty() && !tags.contains(&parent_tag) {
                        tags.push(parent_tag.clone());
                    }
                    out.push(LoreEntry {
                        topic,
                        tags,
                        text,
                        source: rel.clone(),
                    });
                }
            }
            _ => {}
        }
    }

    Ok(out)
}

fn collect_lore_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) -> io::Result<()> {
    let mut entries: Vec<_> = fs::read_dir(dir)?.collect::<io::Result<Vec<_>>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            collect_lore_files(&path, out)?;
        } else if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "md" | "markdown" | "txt" | "lore") {
                out.push(path);
            }
        }
    }
    Ok(())
}

fn parse_md_heading(line: &str) -> Option<(usize, String)> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if hashes == 0 || hashes > 6 {
        return None;
    }
    let rest = line[hashes..].trim();
    if rest.is_empty() || !line[hashes..].starts_with(char::is_whitespace) {
        return None;
    }
    let cleaned = rest.trim_end_matches('#').trim().to_string();
    if cleaned.is_empty() {
        None
    } else {
        Some((hashes, cleaned))
    }
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    compact.len() >= 3
        && (compact.chars().all(|c| c == '-')
            || compact.chars().all(|c| c == '*')
            || compact.chars().all(|c| c == '_'))
}

fn strip_bullet_prefix(trimmed: &str) -> Option<&str> {
    for prefix in ["- ", "* ", "+ "] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return Some(rest.trim());
        }
    }
    None
}

fn normalize_tag(raw: &str) -> String {
    raw.chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("-")
}

fn build_heading_tags(stack: &[(usize, String)], file_stem: &str) -> Vec<String> {
    let mut tags = Vec::new();
    if !file_stem.is_empty() {
        tags.push(file_stem.to_string());
    }
    for (_, heading) in stack {
        for word in crate::tokenizer::content_tokens(heading) {
            if !tags.contains(&word) {
                tags.push(word);
            }
        }
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "graph_chat_rs_corpus_{}_{}_{}",
            label,
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn load_markdown_lore_maps_headings_and_skips_fences() {
        let dir = temp_dir("md");
        let md_path = dir.join("world.md");
        fs::write(
            &md_path,
            "# Elder Realm\n\n## Locations\n### Mossvale Keep\nMossvale Keep sits above silver waterfalls.\n\n- Guards wear blue cloaks.\n- A hidden tunnel leads beneath the well.\n\n```text\nignore this code fence\n```\n<!-- ignore comment -->\n---\n### Ashfen Marsh\nCold mist hangs over Ashfen Marsh.\n",
        )
        .expect("write md");

        let entries = load_markdown_lore(&md_path).expect("load md");
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].topic, "Mossvale Keep");
        assert!(entries[0].tags.contains(&"locations".to_string()));
        assert!(entries[0].tags.contains(&"mossvale".to_string()));
        assert!(entries[0].text.contains("silver waterfalls"));
        assert_eq!(entries[1].text, "Guards wear blue cloaks.");
        assert_eq!(entries[3].topic, "Ashfen Marsh");
        assert!(entries.iter().all(|e| !e.text.contains("code fence")));
        assert!(entries.iter().all(|e| !e.text.contains("ignore comment")));
    }

    #[test]
    fn load_lore_dir_recurses_deterministically() {
        let dir = temp_dir("dir");
        fs::create_dir_all(dir.join("regions")).expect("mkdir regions");
        fs::create_dir_all(dir.join(".hidden")).expect("mkdir hidden");

        fs::write(
            dir.join("regions/citadel.md"),
            "## Sunspire Citadel\nThe citadel mirrors dawn across the canyon.\n",
        )
        .expect("write citadel");
        fs::write(
            dir.join("npcs.txt"),
            "# comment\nnpc|Sera trades star charts for stories.\n",
        )
        .expect("write npcs");
        fs::write(dir.join(".hidden/skip.md"), "## Secret\nShould be skipped.\n")
            .expect("write hidden");

        let entries = load_lore_dir(&dir).expect("load dir");
        let missing = load_lore_dir(&dir.join("does-not-exist"));
        let _ = fs::remove_dir_all(&dir);

        assert!(missing.is_err());
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].topic, "npc");
        assert!(entries[1].tags.contains(&"regions".to_string()));
        assert_eq!(entries[1].topic, "Sunspire Citadel");
    }
}
