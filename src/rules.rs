//! Deterministic local dice roller, skill check engine, and roleplay scene
//! state machine (pure Rust `std`, zero external crates).

use std::fmt;

/// High-level narrative mode for the current roleplay scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SceneState {
    Exploration,
    Social,
    Stealth,
    Combat,
    Rest,
}

impl Default for SceneState {
    fn default() -> Self {
        SceneState::Exploration
    }
}

impl SceneState {
    pub fn as_str(&self) -> &'static str {
        match self {
            SceneState::Exploration => "exploration",
            SceneState::Social => "social",
            SceneState::Stealth => "stealth",
            SceneState::Combat => "combat",
            SceneState::Rest => "rest",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "exploration" | "explore" => Some(SceneState::Exploration),
            "social" | "dialogue" | "talk" => Some(SceneState::Social),
            "stealth" | "sneak" | "shadow" => Some(SceneState::Stealth),
            "combat" | "fight" | "battle" => Some(SceneState::Combat),
            "rest" | "camp" | "downtime" => Some(SceneState::Rest),
            _ => None,
        }
    }

    /// Brief atmospheric guidance matching the current scene state.
    pub fn hint(&self) -> &'static str {
        match self {
            SceneState::Exploration => "Inspect landmarks, follow tracks, or move between regions.",
            SceneState::Social => "Question NPCs, barter favors, or test persuasion and insight.",
            SceneState::Stealth => "Stay unseen, dim lights, and tread carefully (+1 to AGI checks).",
            SceneState::Combat => "Use terrain, strike decisively, or disengage (+1 to STR checks).",
            SceneState::Rest => "Recover stamina beside the hearth and review your journal/pack.",
        }
    }

    /// Scene-specific bonus applied to matching skill checks.
    pub fn skill_bonus(&self, stat: &str) -> i32 {
        match (self, stat.to_ascii_uppercase().as_str()) {
            (SceneState::Stealth, "AGI") => 1,
            (SceneState::Combat, "STR") => 1,
            (SceneState::Social, "CHA") => 1,
            (SceneState::Exploration, "INT") => 1,
            _ => 0,
        }
    }
}

impl fmt::Display for SceneState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of parsing and rolling a dice expression such as `d20` or `2d6+3`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiceRoll {
    pub expression: String,
    pub count: u32,
    pub sides: u32,
    pub modifier: i32,
    pub rolls: Vec<u32>,
    pub total: i32,
}

impl DiceRoll {
    pub fn format(&self) -> String {
        let dice_list: Vec<String> = self.rolls.iter().map(|r| r.to_string()).collect();
        let mod_part = if self.modifier > 0 {
            format!(" + {}", self.modifier)
        } else if self.modifier < 0 {
            format!(" - {}", self.modifier.abs())
        } else {
            String::new()
        };
        format!(
            "Roll {} -> [{}]{} = {}",
            self.expression,
            dice_list.join(", "),
            mod_part,
            self.total
        )
    }
}

/// Outcome of a deterministic character skill check against a Difficulty Class (DC).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillCheckResult {
    pub action: String,
    pub stat: &'static str,
    pub raw_roll: u32,
    pub stat_modifier: i32,
    pub scene_bonus: i32,
    pub total: i32,
    pub dc: i32,
    pub success: bool,
    pub crit_success: bool,
    pub crit_fail: bool,
}

impl SkillCheckResult {
    pub fn format_badge(&self) -> String {
        let outcome = if self.crit_success {
            "CRITICAL SUCCESS"
        } else if self.crit_fail {
            "CRITICAL FAIL"
        } else if self.success {
            "SUCCESS"
        } else {
            "FAIL"
        };
        let scene_part = if self.scene_bonus != 0 {
            format!(" {:+} scene", self.scene_bonus)
        } else {
            String::new()
        };
        let mod_part = if self.stat_modifier >= 0 {
            format!("+ {}", self.stat_modifier)
        } else {
            format!("- {}", self.stat_modifier.abs())
        };
        format!(
            "[Skill Check ({}) — {} d20({}) {}{} = {} vs DC {} -> {}]",
            self.action, self.stat, self.raw_roll, mod_part, scene_part, self.total, self.dc, outcome
        )
    }
}

/// A detected risky roleplay action requiring a skill check and optional scene transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RiskyAction {
    pub label: &'static str,
    pub stat: &'static str,
    pub dc: i32,
    pub next_scene: SceneState,
}

/// Deterministic scene state machine and seeded `xorshift64` dice/rules engine.
#[derive(Debug, Clone)]
pub struct SceneEngine {
    pub scene: SceneState,
    rng_state: u64,
    pub rolls_made: u64,
}

impl Default for SceneEngine {
    fn default() -> Self {
        Self::new(0x5EED_CAFE_BABA_1234)
    }
}

impl SceneEngine {
    pub fn new(seed: u64) -> Self {
        Self {
            scene: SceneState::Exploration,
            rng_state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
            rolls_made: 0,
        }
    }

    pub fn set_scene(&mut self, next: SceneState) -> SceneState {
        let prev = self.scene;
        self.scene = next;
        prev
    }

    pub fn rng_state(&self) -> u64 {
        self.rng_state
    }

    pub fn format_scene(&self) -> String {
        format!(
            "Scene: {} (rolls made: {})\n  {}",
            self.scene.as_str(),
            self.rolls_made,
            self.scene.hint()
        )
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    /// Rolls a die with `1..=sides` inclusively.
    pub fn roll_die(&mut self, sides: u32) -> u32 {
        let s = sides.max(1) as u64;
        self.rolls_made += 1;
        ((self.next_u64() % s) as u32) + 1
    }

    /// Parses and rolls an expression like `d20`, `2d6`, `2d6+3`, or `1d8-1`.
    pub fn roll_expr(&mut self, expr: &str) -> Result<DiceRoll, String> {
        let (count, sides, modifier) = parse_dice_expr(expr)?;
        let mut rolls = Vec::with_capacity(count as usize);
        let mut sum: i32 = 0;
        for _ in 0..count {
            let r = self.roll_die(sides);
            sum += r as i32;
            rolls.push(r);
        }
        Ok(DiceRoll {
            expression: expr.trim().to_ascii_lowercase(),
            count,
            sides,
            modifier,
            rolls,
            total: sum + modifier,
        })
    }

    /// Runs a deterministic d20 skill check using `(stat_value - 10) / 2` (floor div)
    /// plus any bonus from the active scene state.
    pub fn skill_check(
        &mut self,
        action: &str,
        stat: &'static str,
        stat_value: i32,
        dc: i32,
    ) -> SkillCheckResult {
        let raw_roll = self.roll_die(20);
        let stat_modifier = (stat_value - 10).div_euclid(2);
        let scene_bonus = self.scene.skill_bonus(stat);
        let total = raw_roll as i32 + stat_modifier + scene_bonus;
        let crit_success = raw_roll == 20;
        let crit_fail = raw_roll == 1;
        let success = if crit_success {
            true
        } else if crit_fail {
            false
        } else {
            total >= dc
        };

        SkillCheckResult {
            action: action.to_string(),
            stat,
            raw_roll,
            stat_modifier,
            scene_bonus,
            total,
            dc,
            success,
            crit_success,
            crit_fail,
        }
    }

    /// Detects risky RP actions (stealth, persuasion, combat, climbing, lockpicking, etc.).
    pub fn detect_risky_action(text: &str) -> Option<RiskyAction> {
        let lower = text.trim().trim_matches('*').to_ascii_lowercase();
        if lower.ends_with('?') || lower.is_empty() {
            return None;
        }

        let patterns: &[(&[&str], RiskyAction)] = &[
            (
                &["sneak", "creep", "hide from", "slip past", "pickpocket", "steal "],
                RiskyAction {
                    label: "stealth",
                    stat: "AGI",
                    dc: 12,
                    next_scene: SceneState::Stealth,
                },
            ),
            (
                &["pick the lock", "lockpick", "disarm", "climb ", "leap ", "dodge "],
                RiskyAction {
                    label: "acrobatics",
                    stat: "AGI",
                    dc: 12,
                    next_scene: SceneState::Exploration,
                },
            ),
            (
                &["persuade", "convince", "haggle", "negotiate", "bluff", "intimidate", "bribe"],
                RiskyAction {
                    label: "persuasion",
                    stat: "CHA",
                    dc: 12,
                    next_scene: SceneState::Social,
                },
            ),
            (
                &["attack ", "strike ", "slash ", "ambush ", "duel ", "fight ", "shoot "],
                RiskyAction {
                    label: "combat",
                    stat: "STR",
                    dc: 12,
                    next_scene: SceneState::Combat,
                },
            ),
            (
                &["decipher", "translate", "investigate", "inspect rune", "study the cipher", "hack "],
                RiskyAction {
                    label: "arcana/lore",
                    stat: "INT",
                    dc: 11,
                    next_scene: SceneState::Exploration,
                },
            ),
            (
                &["force open", "break down", "smash ", "kick down", "lift the"],
                RiskyAction {
                    label: "athletics",
                    stat: "STR",
                    dc: 13,
                    next_scene: SceneState::Exploration,
                },
            ),
        ];

        for (needles, spec) in patterns {
            if needles.iter().any(|n| lower.contains(n)) {
                return Some(*spec);
            }
        }
        None
    }

    /// Detects calm scene transitions (resting at camp/tavern, greeting/socializing).
    pub fn detect_scene_shift(text: &str) -> Option<SceneState> {
        let lower = text.trim().trim_matches('*').to_ascii_lowercase();
        if lower.contains("rest ") || lower == "rest" || lower.contains("make camp") || lower.contains("sleep") {
            return Some(SceneState::Rest);
        }
        if lower.starts_with("i talk to ")
            || lower.starts_with("i speak with ")
            || lower.starts_with("i speak to ")
            || lower.starts_with("i meet ")
            || lower.starts_with("i ask ")
        {
            return Some(SceneState::Social);
        }
        if lower.starts_with("i enter ") || lower.starts_with("i go to ") || lower.starts_with("look around") {
            return Some(SceneState::Exploration);
        }
        None
    }
}

/// Parses a dice expression like `d20`, `2d6`, `3d8+4`, or `1d12-2`.
pub fn parse_dice_expr(raw: &str) -> Result<(u32, u32, i32), String> {
    let s: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if s.is_empty() {
        return Err("empty dice expression".to_string());
    }

    let (count_str, rest) = s
        .split_once('d')
        .ok_or_else(|| format!("invalid dice expression \"{raw}\" (expected NdM[+/-K], e.g. d20 or 2d6+3)"))?;

    let count: u32 = if count_str.is_empty() {
        1
    } else {
        count_str
            .parse()
            .map_err(|_| format!("invalid dice count in \"{raw}\""))?
    };
    if count == 0 || count > 100 {
        return Err("dice count must be between 1 and 100".to_string());
    }

    let (sides_str, modifier) = if let Some((l, r)) = rest.split_once('+') {
        let m: i32 = r
            .parse()
            .map_err(|_| format!("invalid positive modifier in \"{raw}\""))?;
        (l, m)
    } else if let Some((l, r)) = rest.split_once('-') {
        let m: i32 = r
            .parse()
            .map_err(|_| format!("invalid negative modifier in \"{raw}\""))?;
        (l, -m)
    } else {
        (rest, 0)
    };

    let sides: u32 = sides_str
        .parse()
        .map_err(|_| format!("invalid die sides in \"{raw}\""))?;
    if sides < 2 || sides > 1000 {
        return Err("die sides must be between 2 and 1000".to_string());
    }

    Ok((count, sides, modifier))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_valid_and_rejects_invalid_dice_exprs() {
        assert_eq!(parse_dice_expr("d20").unwrap(), (1, 20, 0));
        assert_eq!(parse_dice_expr("2d6+3").unwrap(), (2, 6, 3));
        assert_eq!(parse_dice_expr("3D8 - 2").unwrap(), (3, 8, -2));
        assert!(parse_dice_expr("0d6").is_err());
        assert!(parse_dice_expr("d1").is_err());
        assert!(parse_dice_expr("banana").is_err());
    }

    #[test]
    fn dice_roller_is_deterministic_for_same_seed() {
        let mut a = SceneEngine::new(12345);
        let mut b = SceneEngine::new(12345);

        let ra = a.roll_expr("2d6+4").unwrap();
        let rb = b.roll_expr("2d6+4").unwrap();
        assert_eq!(ra, rb);
        assert!(ra.total >= 6 && ra.total <= 16);
        assert!(ra.format().contains("2d6+4"));
    }

    #[test]
    fn skill_checks_and_scene_transitions_work() {
        let mut engine = SceneEngine::new(99);
        assert_eq!(engine.scene, SceneState::Exploration);
        let risky = SceneEngine::detect_risky_action("I sneak past the guard").unwrap();
        assert_eq!(risky.stat, "AGI");
        assert_eq!(risky.next_scene, SceneState::Stealth);

        engine.set_scene(risky.next_scene);
        assert_eq!(engine.scene.skill_bonus("AGI"), 1);

        let check = engine.skill_check(risky.label, risky.stat, 14, risky.dc);
        assert_eq!(check.stat_modifier, 2);
        assert_eq!(check.scene_bonus, 1);
        assert!(check.format_badge().contains("Skill Check (stealth)"));

        assert_eq!(SceneState::parse("COMBAT"), Some(SceneState::Combat));
        assert_eq!(SceneEngine::detect_scene_shift("I make camp and rest"), Some(SceneState::Rest));
    }
}
