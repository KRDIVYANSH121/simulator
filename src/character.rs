//! Persistent player character sheet for roleplay state tracking.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

const CHARACTER_HEADER: &str = "GRAPH_CHAT_CHARACTER\t1";

/// Core numerical stats tracked on a player's character sheet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterStats {
    pub hp: i32,
    pub max_hp: i32,
    pub stamina: i32,
    pub max_stamina: i32,
    pub strength: i32,
    pub agility: i32,
    pub intellect: i32,
    pub charisma: i32,
}

impl Default for CharacterStats {
    fn default() -> Self {
        Self {
            hp: 20,
            max_hp: 20,
            stamina: 10,
            max_stamina: 10,
            strength: 10,
            agility: 10,
            intellect: 10,
            charisma: 10,
        }
    }
}

/// Structured persistent player character sheet synchronized with roleplay turns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CharacterSheet {
    pub name: Option<String>,
    pub role: Option<String>,
    pub location: Option<String>,
    pub status: String,
    pub stats: CharacterStats,
    pub traits: Vec<String>,
    pub inventory: Vec<String>,
}

impl Default for CharacterSheet {
    fn default() -> Self {
        Self {
            name: None,
            role: None,
            location: None,
            status: "Ready".to_string(),
            stats: CharacterStats::default(),
            traits: Vec::new(),
            inventory: Vec::new(),
        }
    }
}

impl CharacterSheet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_empty(&self) -> bool {
        self.name.is_none()
            && self.role.is_none()
            && self.location.is_none()
            && self.traits.is_empty()
            && self.inventory.is_empty()
    }

    pub fn set_name(&mut self, name: &str) {
        let clean = name.trim();
        if !clean.is_empty() {
            self.name = Some(clean.to_string());
        }
    }

    /// Sets the character role/class and applies light starting stat bonuses
    /// when stats are still at their baseline defaults.
    pub fn set_role(&mut self, role: &str) {
        let clean = role.trim();
        if clean.is_empty() {
            return;
        }
        let apply_preset = self.stats == CharacterStats::default();
        self.role = Some(clean.to_string());

        if apply_preset {
            let lower = clean.to_lowercase();
            if lower.contains("ranger") || lower.contains("scout") || lower.contains("hunter") {
                self.stats.agility += 2;
                self.stats.strength += 1;
            } else if lower.contains("mage")
                || lower.contains("wizard")
                || lower.contains("scholar")
                || lower.contains("arcanist")
            {
                self.stats.intellect += 3;
                self.stats.max_stamina += 2;
                self.stats.stamina = self.stats.max_stamina;
            } else if lower.contains("rogue")
                || lower.contains("thief")
                || lower.contains("assassin")
                || lower.contains("smuggler")
            {
                self.stats.agility += 2;
                self.stats.charisma += 1;
            } else if lower.contains("warrior")
                || lower.contains("knight")
                || lower.contains("paladin")
                || lower.contains("fighter")
            {
                self.stats.strength += 2;
                self.stats.max_hp += 4;
                self.stats.hp = self.stats.max_hp;
            } else if lower.contains("bard")
                || lower.contains("merchant")
                || lower.contains("diplomat")
                || lower.contains("envoy")
            {
                self.stats.charisma += 3;
            }
        }
    }

    pub fn set_location(&mut self, location: &str) {
        let clean = location.trim();
        if !clean.is_empty() {
            self.location = Some(clean.to_string());
        }
    }

    pub fn add_trait(&mut self, trait_name: &str) {
        let clean = trait_name.trim();
        if clean.is_empty() {
            return;
        }
        if !self.traits.iter().any(|t| t.eq_ignore_ascii_case(clean)) {
            self.traits.push(clean.to_string());
        }
    }

    pub fn add_item(&mut self, item: &str) {
        let clean = item.trim();
        if clean.is_empty() {
            return;
        }
        let target_key = item_key(clean);
        if !self.inventory.iter().any(|existing| item_key(existing) == target_key) {
            self.inventory.push(clean.to_string());
        }
    }

    pub fn remove_item(&mut self, item: &str) -> bool {
        let target_key = item_key(item);
        if let Some(pos) = self
            .inventory
            .iter()
            .position(|existing| item_key(existing) == target_key)
        {
            self.inventory.remove(pos);
            true
        } else {
            false
        }
    }

    pub fn format_sheet(&self) -> String {
        let name = self.name.as_deref().unwrap_or("(unnamed)");
        let role = self.role.as_deref().unwrap_or("(unset)");
        let location = self.location.as_deref().unwrap_or("(unknown)");
        let traits = if self.traits.is_empty() {
            "none".to_string()
        } else {
            self.traits.join(", ")
        };
        let inventory = if self.inventory.is_empty() {
            "empty".to_string()
        } else {
            self.inventory.join(", ")
        };

        format!(
            "=== Character Sheet ===\n\
             Name: {name}\n\
             Role/Class: {role}\n\
             Location: {location}\n\
             Status: {}\n\
             Vitals: HP {}/{} | Stamina {}/{}\n\
             Stats: STR {} | AGI {} | INT {} | CHA {}\n\
             Traits: {traits}\n\
             Inventory ({}): {inventory}",
            self.status,
            self.stats.hp,
            self.stats.max_hp,
            self.stats.stamina,
            self.stats.max_stamina,
            self.stats.strength,
            self.stats.agility,
            self.stats.intellect,
            self.stats.charisma,
            self.inventory.len()
        )
    }

    pub fn format_inventory(&self) -> String {
        if self.inventory.is_empty() {
            "Inventory is empty. Try \"I pick up a brass lantern\" to add gear.".to_string()
        } else {
            let lines: Vec<String> = self.inventory.iter().map(|i| format!("  - {i}")).collect();
            format!("Inventory ({} items):\n{}", self.inventory.len(), lines.join("\n"))
        }
    }

    /// Saves the character sheet to a lossless escaped TSV file.
    pub fn save_to_file(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let file = File::create(path)?;
        let mut w = BufWriter::new(file);
        writeln!(w, "{CHARACTER_HEADER}")?;
        if let Some(name) = &self.name {
            writeln!(w, "NAME\t{}", escape_field(name))?;
        }
        if let Some(role) = &self.role {
            writeln!(w, "ROLE\t{}", escape_field(role))?;
        }
        if let Some(loc) = &self.location {
            writeln!(w, "LOC\t{}", escape_field(loc))?;
        }
        writeln!(w, "STATUS\t{}", escape_field(&self.status))?;
        writeln!(
            w,
            "STATS\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.stats.hp,
            self.stats.max_hp,
            self.stats.stamina,
            self.stats.max_stamina,
            self.stats.strength,
            self.stats.agility,
            self.stats.intellect,
            self.stats.charisma
        )?;
        for tr in &self.traits {
            writeln!(w, "TRAIT\t{}", escape_field(tr))?;
        }
        for item in &self.inventory {
            writeln!(w, "ITEM\t{}", escape_field(item))?;
        }
        w.flush()
    }

    /// Loads a character sheet saved by [`CharacterSheet::save_to_file`].
    pub fn load_from_file(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut lines = reader.lines();

        let header = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty character sheet"))??;
        if header != CHARACTER_HEADER {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unexpected character sheet header: {header}"),
            ));
        }

        let mut sheet = CharacterSheet::new();
        for (idx, line_res) in lines.enumerate() {
            let line = line_res?;
            if line.is_empty() {
                continue;
            }
            let parts: Vec<&str> = line.split('\t').collect();
            let line_no = idx + 2;
            match parts[0] {
                "NAME" if parts.len() == 2 => {
                    sheet.name = Some(unescape_field(parts[1])?);
                }
                "ROLE" if parts.len() == 2 => {
                    sheet.role = Some(unescape_field(parts[1])?);
                }
                "LOC" if parts.len() == 2 => {
                    sheet.location = Some(unescape_field(parts[1])?);
                }
                "STATUS" if parts.len() == 2 => {
                    sheet.status = unescape_field(parts[1])?;
                }
                "STATS" if parts.len() == 9 => {
                    let parse_i32 = |s: &str| {
                        s.parse::<i32>().map_err(|_| {
                            io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!("invalid stat integer at line {line_no}"),
                            )
                        })
                    };
                    sheet.stats = CharacterStats {
                        hp: parse_i32(parts[1])?,
                        max_hp: parse_i32(parts[2])?,
                        stamina: parse_i32(parts[3])?,
                        max_stamina: parse_i32(parts[4])?,
                        strength: parse_i32(parts[5])?,
                        agility: parse_i32(parts[6])?,
                        intellect: parse_i32(parts[7])?,
                        charisma: parse_i32(parts[8])?,
                    };
                }
                "TRAIT" if parts.len() == 2 => {
                    sheet.add_trait(&unescape_field(parts[1])?);
                }
                "ITEM" if parts.len() == 2 => {
                    sheet.add_item(&unescape_field(parts[1])?);
                }
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("malformed character sheet record at line {line_no}"),
                    ));
                }
            }
        }

        Ok(sheet)
    }
}

fn item_key(raw: &str) -> String {
    let lower = raw.trim().to_lowercase();
    for prefix in ["the ", "a ", "an ", "my ", "some "] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    lower
}

fn escape_field(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn unescape_field(s: &str) -> io::Result<String> {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid escape sequence \\{other}"),
                    ));
                }
                None => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "trailing backslash in character sheet field",
                    ));
                }
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_applies_preset_once_and_inventory_dedups() {
        let mut sheet = CharacterSheet::new();
        sheet.set_name("Lira");
        sheet.set_role("ranger");
        assert_eq!(sheet.stats.agility, 12);
        assert_eq!(sheet.stats.strength, 11);

        // Changing role later doesn't stack presets infinitely.
        sheet.set_role("wizard");
        assert_eq!(sheet.stats.agility, 12);

        sheet.add_item("a brass lantern");
        sheet.add_item("The Brass Lantern");
        assert_eq!(sheet.inventory.len(), 1);
        assert!(sheet.remove_item("brass lantern"));
        assert!(sheet.inventory.is_empty());
    }

    #[test]
    fn save_and_load_roundtrip_preserves_all_fields() {
        let mut sheet = CharacterSheet::new();
        sheet.set_name("Kael\tVorn");
        sheet.set_role("rogue");
        sheet.set_location("Cinder Harbor");
        sheet.status = "Stealthed".to_string();
        sheet.add_trait("Sharp-eyed");
        sheet.add_trait("sharp-eyed");
        sheet.add_item("steel dagger");
        sheet.add_item("moonstone pendant");

        let path = std::env::temp_dir().join(format!(
            "graph_chat_rs_char_test_{}.sheet",
            std::process::id()
        ));
        sheet.save_to_file(&path).expect("save should succeed");
        let loaded = CharacterSheet::load_from_file(&path).expect("load should succeed");
        let _ = fs::remove_file(&path);

        assert_eq!(loaded, sheet);
        assert!(loaded.format_sheet().contains("Cinder Harbor"));
        assert!(loaded.format_inventory().contains("steel dagger"));
    }
}
