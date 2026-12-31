//! Named campaign save slots stored under `<data_dir>/saves/<slot>/`.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Filenames tracked inside a campaign directory or save slot.
pub const SLOT_FILES: &[&str] = &[
    "model.ckpt",
    "graph.db",
    "character.sheet",
    "ranker.model",
    "novel.meta",
];

/// Metadata describing an existing campaign save slot on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotInfo {
    pub name: String,
    pub path: PathBuf,
    pub size_bytes: u64,
    pub file_count: usize,
    pub has_model: bool,
    pub has_graph: bool,
    pub has_character: bool,
    pub has_ranker: bool,
}

/// Validates and normalizes a campaign save slot name (`[a-zA-Z0-9_-]`, 1..=48 chars),
/// rejecting path traversal or whitespace.
pub fn validate_slot_name(raw: &str) -> Result<String, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("slot name cannot be empty".to_string());
    }
    if trimmed.len() > 48 {
        return Err("slot name cannot exceed 48 characters".to_string());
    }
    if !trimmed
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(format!(
            "invalid slot name \"{trimmed}\": use only letters, digits, '-' or '_'"
        ));
    }
    Ok(trimmed.to_string())
}

/// Returns the root `saves/` directory inside `data_dir`.
pub fn saves_root(data_dir: &Path) -> PathBuf {
    data_dir.join("saves")
}

/// Returns the directory path for a validated save slot inside `data_dir`.
pub fn slot_dir(data_dir: &Path, slot: &str) -> Result<PathBuf, String> {
    let clean = validate_slot_name(slot)?;
    Ok(saves_root(data_dir).join(clean))
}

/// Lists all valid campaign save slots under `<data_dir>/saves/`.
pub fn list_slots(data_dir: &Path) -> io::Result<Vec<SlotInfo>> {
    let root = saves_root(data_dir);
    if !root.exists() {
        return Ok(Vec::new());
    }

    let mut out = Vec::new();
    for entry_res in fs::read_dir(&root)? {
        let entry = entry_res?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if validate_slot_name(&name).is_err() {
            continue;
        }

        let mut size_bytes = 0u64;
        let mut file_count = 0usize;
        for fname in SLOT_FILES {
            let fpath = path.join(fname);
            if let Ok(meta) = fs::metadata(&fpath) {
                if meta.is_file() {
                    size_bytes += meta.len();
                    file_count += 1;
                }
            }
        }

        out.push(SlotInfo {
            name,
            has_model: path.join("model.ckpt").is_file(),
            has_graph: path.join("graph.db").is_file(),
            has_character: path.join("character.sheet").is_file(),
            has_ranker: path.join("ranker.model").is_file(),
            path,
            size_bytes,
            file_count,
        });
    }

    out.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
    Ok(out)
}

/// Copies all present campaign files from `src_dir` into `dst_dir`.
pub fn copy_slot_files(src_dir: &Path, dst_dir: &Path) -> io::Result<usize> {
    fs::create_dir_all(dst_dir)?;
    let mut copied = 0usize;
    for fname in SLOT_FILES {
        let src = src_dir.join(fname);
        if src.is_file() {
            fs::copy(&src, dst_dir.join(fname))?;
            copied += 1;
        }
    }
    Ok(copied)
}

/// Formats a human-readable list of save slots under `data_dir`.
pub fn format_slots(data_dir: &Path) -> String {
    match list_slots(data_dir) {
        Ok(slots) if slots.is_empty() => {
            format!(
                "No saved campaign slots in {} yet. Use /save-as <name> or --slot <name>.",
                saves_root(data_dir).display()
            )
        }
        Ok(slots) => {
            let mut out = format!("Campaign Save Slots ({}):\n", slots.len());
            for s in slots {
                let mut flags = Vec::new();
                if s.has_model {
                    flags.push("model");
                }
                if s.has_graph {
                    flags.push("graph");
                }
                if s.has_character {
                    flags.push("sheet");
                }
                if s.has_ranker {
                    flags.push("ranker");
                }
                out.push_str(&format!(
                    "  - {} ({} files, {:.1} KB) [{}]\n",
                    s.name,
                    s.file_count,
                    s.size_bytes as f64 / 1024.0,
                    flags.join(", ")
                ));
            }
            out.trim_end().to_string()
        }
        Err(e) => format!("Failed to read save slots: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_slot_names_against_traversal() {
        assert_eq!(validate_slot_name("campaign_1").unwrap(), "campaign_1");
        assert_eq!(validate_slot_name("hero-run-2").unwrap(), "hero-run-2");
        assert!(validate_slot_name("").is_err());
        assert!(validate_slot_name("../escape").is_err());
        assert!(validate_slot_name("a/b").is_err());
        assert!(validate_slot_name("bad name").is_err());
    }

    #[test]
    fn list_copy_and_format_slots_work() {
        let root = std::env::temp_dir().join(format!(
            "graph_chat_rs_slots_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let slot_a = slot_dir(&root, "alpha").unwrap();
        let slot_b = slot_dir(&root, "beta").unwrap();

        fs::create_dir_all(&slot_a).unwrap();
        fs::write(slot_a.join("model.ckpt"), "m").unwrap();
        fs::write(slot_a.join("graph.db"), "gg").unwrap();

        let copied = copy_slot_files(&slot_a, &slot_b).unwrap();
        assert_eq!(copied, 2);

        let slots = list_slots(&root).unwrap();
        assert_eq!(slots.len(), 2);
        assert_eq!(slots[0].name, "alpha");
        assert_eq!(slots[1].name, "beta");
        assert!(slots[0].has_model && slots[0].has_graph && !slots[0].has_character);

        let txt = format_slots(&root);
        assert!(txt.contains("alpha") && txt.contains("beta"));
        let _ = fs::remove_dir_all(&root);
    }
}
