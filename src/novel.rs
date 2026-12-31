//! Any-novel ingestion, chapter/character/location extraction, persistence,
//! and a pure-Rust generative roleplay narrator (zero external crates or APIs).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use crate::model::LocalModel;
use crate::rules::SceneState;
use crate::tokenizer::content_tokens;

const NOVEL_HEADER: &str = "GRAPH_CHAT_NOVEL\t1";
const MAX_CHUNKS_PER_NOVEL: usize = 400;
const CHUNK_WORD_TARGET: usize = 220;
const UNTITLE_CHAPTER_WORDS: usize = 1600;

/// Common capitalized non-character words filtered out during name extraction.
const NON_NAMES: &[&str] = &[
    "the", "and", "but", "for", "nor", "yet", "so", "she", "he", "they", "him", "her",
    "his", "their", "them", "you", "your", "our", "its", "this", "that", "these", "those",
    "what", "when", "where", "which", "while", "who", "whom", "whose", "why", "how",
    "with", "from", "into", "over", "under", "after", "before", "above", "below", "between",
    "through", "during", "without", "again", "against", "about", "around", "across",
    "there", "here", "then", "than", "now", "not", "yes", "well", "just", "only", "very",
    "even", "still", "never", "always", "often", "once", "twice", "every", "each", "some",
    "many", "much", "more", "most", "other", "another", "such", "both", "all", "any", "few",
    "one", "two", "three", "four", "five", "first", "second", "third", "last", "next",
    "chapter", "part", "book", "prologue", "epilogue", "volume", "section", "page", "table",
    "contents", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "lord", "lady", "king", "queen", "sir", "mr", "mrs",
    "miss", "dr", "master", "captain", "professor", "father", "mother", "brother", "sister",
    "god", "good", "great", "little", "long", "old", "new", "dark", "light", "night", "day",
    "morning", "evening", "afternoon", "time", "house", "room", "door", "man", "woman",
    "boy", "girl", "child", "people", "nothing", "something", "everything", "anything",
    "maybe", "perhaps", "suddenly", "finally", "however", "because", "although", "though",
    "come", "look", "listen", "wait", "stop", "please", "thank", "thanks", "sorry", "hello",
    "okay", "yeah", "oh", "ah", "well", "let", "said", "asked", "replied", "whispered",
];

const SPEECH_VERBS: &[&str] = &[
    "said", "asked", "replied", "answered", "whispered", "murmured", "shouted", "cried",
    "called", "laughed", "sighed", "muttered", "growled", "snapped", "added", "began",
    "continued", "told", "warned", "promised", "breathed", "exclaimed",
];

/// A single indexed chapter from a shared novel.
#[derive(Debug, Clone)]
pub struct NovelChapter {
    pub index: usize,
    pub title: String,
    pub summary: String,
    pub mood: String,
    pub word_count: usize,
}

/// An extracted novel character with mention count and sample quoted dialogue lines.
#[derive(Debug, Clone)]
pub struct NovelCharacter {
    pub name: String,
    pub mentions: usize,
    pub quotes: Vec<String>,
}

/// Structured index persisted for a shared novel (`novel.meta`).
#[derive(Debug, Clone)]
pub struct NovelIndex {
    pub title: String,
    pub slug: String,
    pub total_words: usize,
    pub starting_chapter: usize,
    pub active_character: Option<String>,
    pub chapters: Vec<NovelChapter>,
    pub characters: Vec<NovelCharacter>,
    pub locations: Vec<String>,
    pub lore_chunks: Vec<(String, String)>, // (topic_label, chunk_text)
}

impl NovelIndex {
    /// Parses raw novel text (`.txt` or `.md`), extracting chapters, characters, dialogue
    /// quotes, locations, mood tags, and retrieval-sized chunks.
    pub fn from_text(title_hint: &str, raw_text: &str) -> Self {
        let cleaned = normalize_novel_text(raw_text);
        let raw_chapters = split_into_chapters(&cleaned);
        let title = detect_title(title_hint, &cleaned);
        let slug = slugify_slot(&title);

        let mut chapters = Vec::new();
        let mut lore_chunks = Vec::new();
        let mut total_words = 0usize;

        for (idx, (ch_title, ch_body)) in raw_chapters.into_iter().enumerate() {
            let words: Vec<&str> = ch_body.split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            let wc = words.len();
            total_words += wc;
            let summary = build_chapter_summary(&ch_body);
            let mood = detect_mood(&ch_body).to_string();
            chapters.push(NovelChapter {
                index: idx + 1,
                title: ch_title.clone(),
                summary,
                mood,
                word_count: wc,
            });

            if lore_chunks.len() < MAX_CHUNKS_PER_NOVEL {
                let topic = format!("novel:ch{}:{}", idx + 1, slugify_topic(&ch_title));
                for chunk in chunk_paragraphs(&ch_body, CHUNK_WORD_TARGET) {
                    if lore_chunks.len() >= MAX_CHUNKS_PER_NOVEL {
                        break;
                    }
                    lore_chunks.push((topic.clone(), chunk));
                }
            }
        }

        let characters = extract_characters_and_quotes(&cleaned);
        let locations = extract_locations(&cleaned);

        Self {
            title,
            slug,
            total_words,
            starting_chapter: 1,
            active_character: characters.first().map(|c| c.name.clone()),
            chapters,
            characters,
            locations,
            lore_chunks,
        }
    }

    /// Loads and indexes a novel directly from a local `.txt` or `.md` file.
    pub fn from_file(path: &Path) -> io::Result<Self> {
        let text = fs::read_to_string(path)?;
        let title_hint = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Shared Novel");
        Ok(Self::from_text(title_hint, &text))
    }

    /// Returns the currently active chapter metadata (clamped to valid bounds).
    pub fn current_chapter(&self) -> Option<&NovelChapter> {
        if self.chapters.is_empty() {
            return None;
        }
        let idx = self
            .starting_chapter
            .saturating_sub(1)
            .min(self.chapters.len() - 1);
        Some(&self.chapters[idx])
    }

    /// Sets starting chapter (1-indexed), returning the clamped chapter number.
    pub fn set_starting_chapter(&mut self, chapter: usize) -> usize {
        if self.chapters.is_empty() {
            self.starting_chapter = 1;
            return 1;
        }
        let clamped = chapter.clamp(1, self.chapters.len());
        self.starting_chapter = clamped;
        clamped
    }

    /// Selects the player's or spotlight POV character (if empty, clears).
    pub fn set_active_character(&mut self, name: &str) {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            self.active_character = None;
            return;
        }
        if let Some(found) = self
            .characters
            .iter()
            .find(|c| c.name.eq_ignore_ascii_case(trimmed))
        {
            self.active_character = Some(found.name.clone());
        } else {
            self.active_character = Some(trimmed.to_string());
        }
    }

    /// Finds a character whose name is mentioned in `input` (or falls back to the spotlight character).
    pub fn match_character_in_text(&self, input: &str) -> Option<&NovelCharacter> {
        let lower = input.to_lowercase();
        let mut best: Option<&NovelCharacter> = None;
        for ch in &self.characters {
            let name_l = ch.name.to_lowercase();
            let first_l = name_l.split_whitespace().next().unwrap_or(&name_l);
            if lower.contains(&name_l) || (first_l.len() >= 3 && contains_word(&lower, first_l)) {
                best = Some(ch);
                break;
            }
        }
        best
    }

    /// Returns a compact human-readable summary of the loaded novel.
    pub fn format_summary(&self) -> String {
        let ch_count = self.chapters.len();
        let char_names: Vec<&str> = self
            .characters
            .iter()
            .take(6)
            .map(|c| c.name.as_str())
            .collect();
        let active_ch = self
            .current_chapter()
            .map(|c| format!("Ch. {} ({}, mood: {})", c.index, c.title, c.mood))
            .unwrap_or_else(|| "none".to_string());
        format!(
            "Novel: \"{}\" | {} chapters | {} words | Active: {} | POV: {} | Cast: {}",
            self.title,
            ch_count,
            self.total_words,
            active_ch,
            self.active_character.as_deref().unwrap_or("(unset)"),
            if char_names.is_empty() {
                "none detected".to_string()
            } else {
                char_names.join(", ")
            }
        )
    }

    /// Pure-Rust generative roleplay narrator used to craft vivid, in-character,
    /// situation-aware replies when a novel is loaded (zero external LLM calls).
    pub fn compose_reply(
        &self,
        player_input: &str,
        retrieved_snippet: Option<&str>,
        scene: SceneState,
        model: &LocalModel,
        seed: u64,
    ) -> String {
        let lower = player_input.to_lowercase();
        let ch = self.current_chapter();
        let mood = ch.map(|c| c.mood.as_str()).unwrap_or("atmospheric");
        let loc_hint = self
            .locations
            .iter()
            .find(|l| lower.contains(&l.to_lowercase()))
            .or_else(|| self.locations.first())
            .map(String::as_str);

        let speaker = self
            .match_character_in_text(player_input)
            .or_else(|| {
                if is_dialogue_prompt(&lower) {
                    self.characters.iter().find(|c| {
                        Some(c.name.as_str()) != self.active_character.as_deref()
                            && !c.quotes.is_empty()
                    })
                } else {
                    None
                }
            });

        // Pick a grounded opening beat tailored to the player's situation.
        let beat = situation_beat(&lower, mood, scene, loc_hint, seed);

        // Build novel-grounded body: prefer retrieved passage, else chapter summary + generative continuation.
        let mut parts = vec![beat];

        if let Some(snip) = retrieved_snippet {
            let trimmed = snip.trim();
            if !trimmed.is_empty() {
                parts.push(truncate_words(trimmed, 42));
            }
        } else if let Some(ch_meta) = ch {
            if !ch_meta.summary.is_empty() {
                parts.push(format!("In {}, {}", ch_meta.title, truncate_words(&ch_meta.summary, 32)));
            }
        }

        // Weave a character-voiced line when addressing or interacting with a novel character.
        if let Some(npc) = speaker {
            if !npc.quotes.is_empty() {
                let q_idx = (seed as usize).wrapping_add(player_input.len()) % npc.quotes.len();
                let clean_q = npc.quotes[q_idx].trim().trim_end_matches(',').trim();
                let already_shown = parts.iter().any(|p| p.contains(clean_q));
                if !already_shown && !clean_q.is_empty() {
                    let punctuated = ensure_period(clean_q);
                    parts.push(format!(
                        "{} turns to you, voice low. \"{}\"",
                        npc.name, punctuated
                    ));
                } else {
                    parts.push(format!(
                        "{} meets your gaze, waiting to see whether you push further.",
                        npc.name
                    ));
                }
            } else {
                parts.push(format!(
                    "{} watches closely, weighing your words against everything at stake in {}.",
                    npc.name, self.title
                ));
            }
        }

        // Add a short locally-generated n-gram continuation seeded by player content tokens.
        let seed_phrase = content_tokens(player_input)
            .into_iter()
            .take(3)
            .collect::<Vec<_>>()
            .join(" ");
        if !seed_phrase.is_empty() {
            let cont = model.generate_continuation(&seed_phrase, 16, seed ^ 0x9e37_79b9);
            let cont_clean = cont.trim();
            if cont_clean.split_whitespace().count() >= 5 {
                let sentence = capitalize_first(&ensure_period(cont_clean));
                if !parts.iter().any(|p| p.contains(cont_clean)) {
                    parts.push(sentence);
                }
            }
        }

        // Closing interactive hook fitting the situation.
        parts.push(situation_hook(&lower, speaker.map(|s| s.name.as_str()), scene, seed));
        parts.join(" ")
    }

    /// Saves the novel metadata index (`novel.meta`) in escaped TSV format.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut w = BufWriter::new(File::create(path)?);
        writeln!(w, "{NOVEL_HEADER}")?;
        writeln!(
            w,
            "META\t{}\t{}\t{}\t{}\t{}",
            escape_tsv(&self.title),
            escape_tsv(&self.slug),
            self.total_words,
            self.starting_chapter,
            escape_tsv(self.active_character.as_deref().unwrap_or(""))
        )?;
        for ch in &self.chapters {
            writeln!(
                w,
                "CH\t{}\t{}\t{}\t{}\t{}",
                ch.index,
                escape_tsv(&ch.title),
                escape_tsv(&ch.mood),
                ch.word_count,
                escape_tsv(&ch.summary)
            )?;
        }
        for c in &self.characters {
            let qs: Vec<String> = c.quotes.iter().map(|q| escape_tsv(q)).collect();
            writeln!(
                w,
                "CHAR\t{}\t{}\t{}",
                escape_tsv(&c.name),
                c.mentions,
                qs.join("\x1f")
            )?;
        }
        for loc in &self.locations {
            writeln!(w, "LOC\t{}", escape_tsv(loc))?;
        }
        w.flush()
    }

    /// Loads a persisted `novel.meta` index from disk.
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let f = File::open(path)?;
        let reader = BufReader::new(f);
        let mut lines = reader.lines();
        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty novel.meta"))??;
        if header.trim() != NOVEL_HEADER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid novel.meta header",
            ));
        }

        let mut index = Self {
            title: "Shared Novel".to_string(),
            slug: "shared-novel".to_string(),
            total_words: 0,
            starting_chapter: 1,
            active_character: None,
            chapters: Vec::new(),
            characters: Vec::new(),
            locations: Vec::new(),
            lore_chunks: Vec::new(),
        };

        for line_res in lines {
            let line = line_res?;
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            match parts[0] {
                "META" if parts.len() >= 6 => {
                    index.title = unescape_tsv(parts[1]);
                    index.slug = unescape_tsv(parts[2]);
                    index.total_words = parts[3].parse().unwrap_or(0);
                    index.starting_chapter = parts[4].parse().unwrap_or(1).max(1);
                    let pov = unescape_tsv(parts[5]);
                    index.active_character = if pov.is_empty() { None } else { Some(pov) };
                }
                "CH" if parts.len() >= 6 => {
                    index.chapters.push(NovelChapter {
                        index: parts[1].parse().unwrap_or(index.chapters.len() + 1),
                        title: unescape_tsv(parts[2]),
                        mood: unescape_tsv(parts[3]),
                        word_count: parts[4].parse().unwrap_or(0),
                        summary: unescape_tsv(parts[5]),
                    });
                }
                "CHAR" if parts.len() >= 4 => {
                    let quotes = if parts[3].is_empty() {
                        Vec::new()
                    } else {
                        parts[3].split('\x1f').map(unescape_tsv).collect()
                    };
                    index.characters.push(NovelCharacter {
                        name: unescape_tsv(parts[1]),
                        mentions: parts[2].parse().unwrap_or(1),
                        quotes,
                    });
                }
                "LOC" if parts.len() >= 2 => {
                    index.locations.push(unescape_tsv(parts[1]));
                }
                _ => {}
            }
        }
        Ok(index)
    }
}

/// Converts a novel title into a strict slot-safe slug (`[a-z0-9_-]`, max 40 chars).
pub fn slugify_slot(title: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 40 {
            break;
        }
    }
    let trimmed = out.trim_matches('-').to_string();
    if trimmed.is_empty() {
        "novel-campaign".to_string()
    } else {
        trimmed
    }
}

fn slugify_topic(s: &str) -> String {
    let sl = slugify_slot(s);
    sl.chars().take(24).collect()
}

fn normalize_novel_text(raw: &str) -> String {
    raw.replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('“', "\"")
        .replace('”', "\"")
        .replace('’', "'")
        .replace('‘', "'")
}

fn detect_title(hint: &str, text: &str) -> String {
    for line in text.lines().take(12) {
        let t = line.trim();
        if let Some(h) = t.strip_prefix("# ") {
            let clean = h.trim();
            if !clean.is_empty() && clean.len() <= 80 {
                return clean.to_string();
            }
        }
    }
    let cleaned = hint.trim().replace(['_', '-'], " ");
    if cleaned.is_empty() {
        "Shared Novel".to_string()
    } else {
        cleaned
    }
}

fn is_chapter_heading(line: &str) -> bool {
    let t = line.trim();
    if t.is_empty() || t.len() > 80 {
        return false;
    }
    let stripped = t.trim_start_matches('#').trim();
    let low = stripped.to_lowercase();
    if t.starts_with("## ") || t.starts_with("# ") {
        return !stripped.is_empty();
    }
    for prefix in ["chapter ", "prologue", "epilogue", "part ", "book ", "act "] {
        if low == prefix.trim() || low.starts_with(prefix) {
            return stripped.len() <= 64;
        }
    }
    false
}

fn split_into_chapters(text: &str) -> Vec<(String, String)> {
    let mut chapters: Vec<(String, String)> = Vec::new();
    let mut current_title = String::new();
    let mut current_buf = String::new();
    let mut saw_heading = false;

    for line in text.lines() {
        if is_chapter_heading(line) {
            saw_heading = true;
            if !current_buf.trim().is_empty() {
                let title = if current_title.is_empty() {
                    "Opening".to_string()
                } else {
                    current_title.clone()
                };
                chapters.push((title, current_buf.trim().to_string()));
                current_buf.clear();
            }
            current_title = line.trim().trim_start_matches('#').trim().to_string();
        } else {
            current_buf.push_str(line);
            current_buf.push('\n');
        }
    }

    if !current_buf.trim().is_empty() {
        let title = if current_title.is_empty() {
            "Chapter 1".to_string()
        } else {
            current_title
        };
        chapters.push((title, current_buf.trim().to_string()));
    }

    // If no explicit headings existed and text is long, split by word count into readable chapters.
    if !saw_heading && chapters.len() == 1 {
        let body = chapters.remove(0).1;
        let paras: Vec<&str> = body
            .split("\n\n")
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        let mut buf = Vec::new();
        let mut wc = 0usize;
        let mut idx = 1usize;
        for p in paras {
            let pw = p.split_whitespace().count();
            if wc > 0 && wc + pw > UNTITLE_CHAPTER_WORDS {
                chapters.push((format!("Chapter {idx}"), buf.join("\n\n")));
                buf.clear();
                wc = 0;
                idx += 1;
            }
            buf.push(p);
            wc += pw;
        }
        if !buf.is_empty() {
            chapters.push((format!("Chapter {idx}"), buf.join("\n\n")));
        }
    }

    if chapters.is_empty() {
        chapters.push(("Chapter 1".to_string(), text.trim().to_string()));
    }
    chapters
}

fn chunk_paragraphs(text: &str, target_words: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = Vec::new();
    let mut wc = 0usize;

    for para in text.split("\n\n").map(str::trim).filter(|p| !p.is_empty()) {
        let collapsed = para.split_whitespace().collect::<Vec<_>>().join(" ");
        let pw = collapsed.split_whitespace().count();
        if pw == 0 {
            continue;
        }
        if wc > 0 && wc + pw > target_words {
            chunks.push(cur.join(" "));
            cur.clear();
            wc = 0;
        }
        cur.push(collapsed);
        wc += pw;
    }
    if !cur.is_empty() {
        chunks.push(cur.join(" "));
    }
    chunks
}

fn build_chapter_summary(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_words(&collapsed, 40)
}

fn detect_mood(text: &str) -> &'static str {
    let low = text.to_lowercase();
    let score = |words: &[&str]| -> usize {
        words.iter().filter(|w| low.contains(*w)).count()
    };
    let tension = score(&["shadow", "blood", "blade", "sword", "danger", "scream", "fear", "dark"]);
    let mystery = score(&["secret", "whisper", "strange", "mirror", "key", "riddle", "fog", "mist"]);
    let warm = score(&["hearth", "smile", "warm", "laugh", "tea", "fire", "song", "friend"]);
    let somber = score(&["rain", "grief", "alone", "ash", "quiet", "grave", "farewell", "tears"]);

    let max = tension.max(mystery).max(warm).max(somber);
    if max == 0 {
        "atmospheric"
    } else if tension == max {
        "tense"
    } else if mystery == max {
        "mysterious"
    } else if warm == max {
        "warm"
    } else {
        "somber"
    }
}

fn extract_characters_and_quotes(text: &str) -> Vec<NovelCharacter> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut quotes: HashMap<String, Vec<String>> = HashMap::new();

    // 1. Speech-attributed dialogue: "..." said Elena / Elena whispered, "..."
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let words: Vec<&str> = trimmed.split_whitespace().collect();
        for (i, w) in words.iter().enumerate() {
            let w_clean = w.trim_matches(|c: char| !c.is_ascii_alphabetic()).to_lowercase();
            if SPEECH_VERBS.contains(&w_clean.as_str()) {
                // Check token after verb ("said Elena") or before verb ("Elena whispered").
                for cand_idx in [i.checked_add(1), i.checked_sub(1)].into_iter().flatten() {
                    if let Some(raw_name) = words.get(cand_idx) {
                        if let Some(name) = clean_proper_name(raw_name) {
                            *counts.entry(name.clone()).or_insert(0) += 3;
                            if let Some(q) = extract_quoted_segment(trimmed) {
                                let list = quotes.entry(name).or_default();
                                if list.len() < 4 && !list.contains(&q) {
                                    list.push(q);
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    // 2. General mid-sentence capitalized proper names (skipping index 0 of sentences
    //    and modifiers immediately before place nouns like "Glass Tower").
    let mut at_sentence_start = true;
    let all_toks: Vec<&str> = text.split_whitespace().collect();
    for (idx, tok) in all_toks.iter().enumerate() {
        if !at_sentence_start {
            if let Some(name) = clean_proper_name(tok) {
                let next_is_place = all_toks
                    .get(idx + 1)
                    .map(|nt| {
                        let c = nt.trim_matches(|ch: char| !ch.is_ascii_alphabetic());
                        !c.is_empty() && is_place_noun(c)
                    })
                    .unwrap_or(false);
                if !next_is_place {
                    *counts.entry(name).or_insert(0) += 1;
                }
            }
        }
        at_sentence_start = tok.ends_with('.') || tok.ends_with('!') || tok.ends_with('?') || tok.ends_with('"');
    }

    let mut ranked: Vec<NovelCharacter> = counts
        .into_iter()
        .filter_map(|(name, mentions)| {
            let has_quotes = quotes.contains_key(&name);
            if mentions < 2 && !has_quotes {
                return None;
            }
            let qs = quotes.remove(&name).unwrap_or_default();
            Some(NovelCharacter {
                name,
                mentions,
                quotes: qs,
            })
        })
        .collect();
    ranked.sort_by(|a, b| b.mentions.cmp(&a.mentions).then_with(|| a.name.cmp(&b.name)));
    ranked.truncate(20);
    ranked
}

fn clean_proper_name(raw: &str) -> Option<String> {
    let trimmed = raw
        .trim_matches(|c: char| !c.is_ascii_alphabetic() && c != '\'')
        .trim_end_matches("'s");
    if trimmed.len() < 3 || trimmed.len() > 24 {
        return None;
    }
    let mut chars = trimmed.chars();
    let first = chars.next()?;
    if !first.is_ascii_uppercase() {
        return None;
    }
    if !chars.all(|c| c.is_ascii_lowercase()) {
        return None;
    }
    let low = trimmed.to_lowercase();
    if NON_NAMES.contains(&low.as_str()) {
        return None;
    }
    Some(trimmed.to_string())
}

fn extract_quoted_segment(line: &str) -> Option<String> {
    let start = line.find('"')?;
    let rest = &line[start + 1..];
    let end = rest.find('"')?;
    let q = rest[..end].trim();
    if q.len() >= 8 && q.len() <= 180 {
        Some(q.to_string())
    } else {
        None
    }
}

fn extract_locations(text: &str) -> Vec<String> {
    let mut freq: HashMap<String, usize> = HashMap::new();
    for line in text.lines() {
        let words: Vec<&str> = line.split_whitespace().collect();
        for i in 0..words.len() {
            let w = words[i].to_lowercase();
            if matches!(
                w.as_str(),
                "at" | "in" | "into" | "to" | "inside" | "outside" | "over" | "near" | "from" | "across" | "through"
            ) || (w == "of" && words.get(i + 1).map(|s| s.eq_ignore_ascii_case("the")).unwrap_or(false)) {
                let mut j = i + 1;
                if words.get(j).map(|s| s.eq_ignore_ascii_case("the")).unwrap_or(false) {
                    j += 1;
                }
                let mut parts = Vec::new();
                while let Some(tok) = words.get(j) {
                    let clean = tok.trim_matches(|c: char| !c.is_ascii_alphabetic());
                    if clean.len() >= 3
                        && clean.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false)
                        && !NON_NAMES.contains(&clean.to_lowercase().as_str())
                    {
                        parts.push(clean);
                        j += 1;
                        if parts.len() >= 3 {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if parts.len() >= 2 || (parts.len() == 1 && is_place_noun(parts[0])) {
                    let loc = parts.join(" ");
                    *freq.entry(loc).or_insert(0) += 1;
                }
            }
        }
    }
    let mut out: Vec<(String, usize)> = freq.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out.into_iter().take(12).map(|(l, _)| l).collect()
}

fn is_place_noun(w: &str) -> bool {
    let l = w.to_lowercase();
    [
        "castle", "tower", "forest", "harbor", "market", "citadel", "tavern", "inn",
        "library", "archive", "ruins", "hall", "bridge", "station", "manor", "palace",
        "city", "village", "valley", "mountain", "chamber", "gate", "sanctuary",
    ]
    .iter()
    .any(|n| l.ends_with(n))
}

fn is_dialogue_prompt(low: &str) -> bool {
    low.contains("ask ")
        || low.contains("tell ")
        || low.contains("talk ")
        || low.contains("speak ")
        || low.contains("say ")
        || low.contains('"')
        || low.ends_with('?')
}

fn contains_word(haystack_lower: &str, word_lower: &str) -> bool {
    haystack_lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|w| w == word_lower)
}

fn situation_beat(
    lower: &str,
    mood: &str,
    scene: SceneState,
    loc: Option<&str>,
    seed: u64,
) -> String {
    let place = loc.unwrap_or("the scene");
    if lower.starts_with("what if") {
        return format!("The story shifts onto an uncharted branch around {place}:");
    }
    let beats: &[&str] = match scene {
        SceneState::Combat => &[
            "Steel and tension snap across the moment.",
            "Every breath narrows as conflict breaks open.",
        ],
        SceneState::Stealth => &[
            "Shadows lengthen while every sound carries twice as far.",
            "Keeping low and quiet, the stillness holds around you.",
        ],
        SceneState::Social => &[
            "The conversation hangs in the air for a charged heartbeat.",
            "Glances meet and unspoken motives stir beneath the surface.",
        ],
        SceneState::Rest => &[
            "A rare hush settles over the evening.",
            "For a moment, the pressure recedes into quiet reflection.",
        ],
        SceneState::Exploration => match mood {
            "tense" => &[
                "The air feels taut and watchful as you press forward.",
                "An uneasy quiet presses against the edges of the scene.",
            ],
            "mysterious" => &[
                "Clues linger like mist between familiar details.",
                "Something unspoken hums beneath the surface here.",
            ],
            "warm" => &[
                "Soft light and familiar voices frame the moment.",
                "A steady warmth carries the thread forward.",
            ],
            "somber" => &[
                "Memories weigh gently over everything in sight.",
                "Silence lingers between the echoes of what passed.",
            ],
            _ => &[
                "The pages turn with you inside the moment.",
                "The world responds to your move without hesitation.",
            ],
        },
    };
    beats[(seed as usize) % beats.len()].to_string()
}

fn situation_hook(lower: &str, npc: Option<&str>, scene: SceneState, seed: u64) -> String {
    if let Some(name) = npc {
        return format!("How do you answer {name}?");
    }
    if lower.starts_with("what if") {
        return "Do you commit to this alternate path or test another angle?".to_string();
    }
    match scene {
        SceneState::Combat => "What is your next move?".to_string(),
        SceneState::Stealth => "Do you slip deeper into cover or make your break now?".to_string(),
        SceneState::Social => "Do you press harder, offer a secret, or change the subject?".to_string(),
        SceneState::Rest => "Do you tend your gear, question your companions, or turn the page?".to_string(),
        SceneState::Exploration => {
            if seed % 2 == 0 {
                "Where do you turn next?".to_string()
            } else {
                "What catches your eye first?".to_string()
            }
        }
    }
}

fn truncate_words(s: &str, max_words: usize) -> String {
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() <= max_words {
        s.trim().to_string()
    } else {
        format!("{}...", words[..max_words].join(" "))
    }
}

fn ensure_period(s: &str) -> String {
    let t = s.trim();
    if t.ends_with('.') || t.ends_with('!') || t.ends_with('?') || t.ends_with('"') {
        t.to_string()
    } else {
        format!("{t}.")
    }
}

fn capitalize_first(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        None => String::new(),
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
    }
}

fn escape_tsv(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\x1f', " ")
}

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(o) => out.push(o),
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_NOVEL: &str = "\
# The Glass Lighthouse

Chapter 1: Fog on the Pier
The cold mist hung over Cinder Harbor as Elena stepped onto the wet timber.
\"Wait for the bell before you cross,\" whispered Rowan from the shadows of the tower.
Elena gripped the brass key. \"We are already too late, Rowan,\" said Elena.

Chapter 2: Inside the Spire
Storm static shook the windows of the Glass Tower while Rowan checked the old map.
\"Look at the mark near Briarwood Forest,\" replied Rowan, pointing across the ink lines.
";

    #[test]
    fn parses_chapters_characters_quotes_and_locations() {
        let idx = NovelIndex::from_text("glass_lighthouse", SAMPLE_NOVEL);
        assert_eq!(idx.title, "The Glass Lighthouse");
        assert_eq!(idx.slug, "the-glass-lighthouse");
        assert_eq!(idx.chapters.len(), 2);
        assert_eq!(idx.chapters[0].title, "Chapter 1: Fog on the Pier");
        assert!(!idx.lore_chunks.is_empty());

        let names: Vec<&str> = idx.characters.iter().map(|c| c.name.as_str()).collect();
        assert!(names.contains(&"Elena"), "missing Elena in {names:?}");
        assert!(names.contains(&"Rowan"), "missing Rowan in {names:?}");

        let elena = idx.characters.iter().find(|c| c.name == "Elena").unwrap();
        assert!(!elena.quotes.is_empty());
        assert!(!idx.locations.is_empty());
    }

    #[test]
    fn generative_narrator_and_persistence_work() {
        let idx = NovelIndex::from_text("glass_lighthouse", SAMPLE_NOVEL);
        let mut model = LocalModel::new();
        model.train_from_text("novel", SAMPLE_NOVEL);

        let reply = idx.compose_reply(
            "What if I ask Rowan about the brass key?",
            None,
            SceneState::Social,
            &model,
            42,
        );
        assert!(reply.contains("Rowan"));
        assert!(reply.contains('?'));

        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_novel_test_{}.meta",
            std::process::id()
        ));
        idx.save_to_file(&path).expect("save novel.meta");
        let loaded = NovelIndex::load_from_file(&path).expect("load novel.meta");
        let _ = fs::remove_file(&path);
        assert_eq!(loaded.title, idx.title);
        assert_eq!(loaded.chapters.len(), 2);
        assert_eq!(loaded.characters.len(), idx.characters.len());
    }
}
