//! Optional, zero-dependency web lookup & direct URL fetcher using system `curl`.
//! Includes strict SSRF checks, timeouts, size caps, and clean HTML/JSON extraction.

use std::process::Command;

const MAX_FETCH_BYTES: usize = 196_608;
const MAX_EXTRACT_CHARS: usize = 3_200;

/// Controls whether external web access is used during roleplay.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WebMode {
    /// Never access the network.
    Off,
    /// Access the web only when explicitly invoked via `/web` or UI button.
    #[default]
    OnDemand,
    /// Access the web on demand AND automatically when local graph confidence is low.
    Auto,
}

impl WebMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            WebMode::Off => "off",
            WebMode::OnDemand => "on-demand",
            WebMode::Auto => "auto",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(WebMode::Off),
            "on-demand" | "ondemand" | "manual" | "on" => Some(WebMode::OnDemand),
            "auto" | "fallback" => Some(WebMode::Auto),
            _ => None,
        }
    }
}

/// Fetched canon summary or plain-text passage returned from the web.
#[derive(Debug, Clone)]
pub struct WebSnippet {
    pub title: String,
    pub url: String,
    pub text: String,
    pub source_kind: &'static str,
}

/// Validates a user-supplied URL, allowing only `http://`/`https://` and blocking
/// localhost, loopback, link-local, and private network ranges (SSRF guard).
pub fn validate_public_url(raw: &str) -> Result<String, String> {
    let url = raw.trim();
    if url.is_empty() || url.len() > 2048 {
        return Err("URL must be between 1 and 2048 characters".to_string());
    }
    if url.bytes().any(|b| b < 0x20 || b == 0x7f || b.is_ascii_whitespace()) {
        return Err("URL contains invalid whitespace or control characters".to_string());
    }
    let rest = if let Some(r) = url.strip_prefix("https://") {
        r
    } else if let Some(r) = url.strip_prefix("http://") {
        r
    } else {
        return Err("only http:// and https:// URLs are allowed".to_string());
    };
    let host_port = rest.split(['/', '?', '#']).next().unwrap_or("");
    let host_port = host_port.rsplit('@').next().unwrap_or(host_port);
    let host = if host_port.starts_with('[') {
        host_port
            .trim_start_matches('[')
            .split(']')
            .next()
            .unwrap_or("")
    } else {
        host_port.split(':').next().unwrap_or("")
    };
    let host_low = host.to_lowercase();
    if host_low.is_empty() {
        return Err("URL is missing a host".to_string());
    }
    if host_low == "localhost"
        || host_low.ends_with(".localhost")
        || host_low.ends_with(".local")
        || host_low == "::1"
        || host_low == "0.0.0.0"
        || host_low.starts_with("fe80:")
        || host_low.starts_with("fc")
        || host_low.starts_with("fd")
    {
        return Err(format!("blocked private/local host \"{host}\""));
    }
    if let Some(ip) = parse_ipv4(&host_low) {
        let is_private = ip[0] == 0
            || ip[0] == 10
            || ip[0] == 127
            || (ip[0] == 169 && ip[1] == 254)
            || (ip[0] == 172 && (16..=31).contains(&ip[1]))
            || (ip[0] == 192 && ip[1] == 168)
            || (ip[0] == 100 && (64..=127).contains(&ip[1]));
        if is_private {
            return Err(format!("blocked private IPv4 address \"{host}\""));
        }
    }
    Ok(url.to_string())
}

fn parse_ipv4(host: &str) -> Option<[u8; 4]> {
    let mut parts = host.split('.');
    let a = parts.next()?.parse().ok()?;
    let b = parts.next()?.parse().ok()?;
    let c = parts.next()?.parse().ok()?;
    let d = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some([a, b, c, d])
}

/// Performs either direct URL fetching (when `input` starts with `http://`/`https://`)
/// or a public Wikipedia search & summary lookup.
pub fn lookup(input: &str) -> Result<WebSnippet, String> {
    let q = input.trim();
    if q.is_empty() {
        return Err("web query or URL cannot be empty".to_string());
    }
    if q.starts_with("http://") || q.starts_with("https://") {
        fetch_url(q)
    } else {
        search_wikipedia(q)
    }
}

/// Fetches a public web page or plain-text novel URL using `curl`.
pub fn fetch_url(raw_url: &str) -> Result<WebSnippet, String> {
    let url = validate_public_url(raw_url)?;
    let raw_body = run_curl(&url)?;
    let text = if looks_like_html(&raw_body) {
        strip_html_to_text(&raw_body)
    } else {
        raw_body.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    let clipped: String = text.chars().take(MAX_EXTRACT_CHARS).collect();
    if clipped.trim().is_empty() {
        return Err("fetched page contained no readable text".to_string());
    }
    let title = extract_html_title(&raw_body).unwrap_or_else(|| {
        url.split('/')
            .last()
            .filter(|s| !s.is_empty())
            .unwrap_or("Web Page")
            .to_string()
    });
    Ok(WebSnippet {
        title,
        url,
        text: clipped,
        source_kind: "web-url",
    })
}

/// Queries Wikipedia's public search API and fetches the top article's plain-text summary.
pub fn search_wikipedia(query: &str) -> Result<WebSnippet, String> {
    let encoded = url_encode(query);
    let search_url = format!(
        "https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={encoded}&srlimit=1&format=json"
    );
    let search_json = run_curl(&search_url)?;
    let title = parse_wiki_search_title(&search_json)
        .ok_or_else(|| format!("no Wikipedia article found for \"{query}\""))?;
    let slug = url_encode(&title.replace(' ', "_"));
    let summary_url = format!("https://en.wikipedia.org/api/rest_v1/page/summary/{slug}");
    let summary_json = run_curl(&summary_url)?;
    parse_wiki_summary_json(&summary_json, &title)
        .ok_or_else(|| format!("could not extract summary for \"{title}\""))
}

fn run_curl(url: &str) -> Result<String, String> {
    let output = Command::new("curl")
        .arg("-sSL")
        .arg("--max-time")
        .arg("8")
        .arg("--max-filesize")
        .arg(MAX_FETCH_BYTES.to_string())
        .arg("-A")
        .arg("graph-chat-rs/0.1 (offline-first roleplay simulator)")
        .arg("--")
        .arg(url)
        .output()
        .map_err(|e| format!("failed to run curl (is curl installed?): {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "web fetch failed (curl exit {:?})",
            output.status.code()
        ));
    }
    let slice = if output.stdout.len() > MAX_FETCH_BYTES {
        &output.stdout[..MAX_FETCH_BYTES]
    } else {
        &output.stdout
    };
    Ok(String::from_utf8_lossy(slice).to_string())
}

/// Parses the top title from Wikipedia's `list=search` JSON response.
pub fn parse_wiki_search_title(json: &str) -> Option<String> {
    let search_idx = json.find("\"search\"")?;
    let after = &json[search_idx..];
    extract_json_string(after, "title")
}

/// Parses title, extract text, and canonical URL from Wikipedia's REST summary JSON.
pub fn parse_wiki_summary_json(json: &str, fallback_title: &str) -> Option<WebSnippet> {
    let extract = extract_json_string(json, "extract")?;
    if extract.trim().is_empty() {
        return None;
    }
    let title = extract_json_string(json, "title").unwrap_or_else(|| fallback_title.to_string());
    let url = extract_json_string(json, "page").unwrap_or_else(|| {
        format!(
            "https://en.wikipedia.org/wiki/{}",
            url_encode(&title.replace(' ', "_"))
        )
    });
    let text: String = extract.trim().chars().take(MAX_EXTRACT_CHARS).collect();
    Some(WebSnippet {
        title,
        url,
        text,
        source_kind: "wikipedia",
    })
}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut rest = json;
    while let Some(idx) = rest.find(&needle) {
        let after = rest[idx + needle.len()..].trim_start();
        if let Some(after_colon) = after.strip_prefix(':') {
            let val = after_colon.trim_start();
            if let Some(inner) = val.strip_prefix('"') {
                return parse_json_str(inner);
            }
        }
        rest = &rest[idx + needle.len()..];
    }
    None
}

fn parse_json_str(s: &str) -> Option<String> {
    let mut out = String::new();
    let mut chars = s.chars();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push(' '),
                'r' => out.push(' '),
                't' => out.push(' '),
                'u' => {
                    let mut hex = String::with_capacity(4);
                    for _ in 0..4 {
                        hex.push(chars.next()?);
                    }
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(decoded) = char::from_u32(code) {
                            out.push(decoded);
                        }
                    }
                }
                o => out.push(o),
            },
            c => out.push(c),
        }
    }
    None
}

fn url_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn looks_like_html(body: &str) -> bool {
    let low = body.trim_start().to_lowercase();
    low.starts_with("<!doctype") || low.starts_with("<html") || low.contains("<body") || low.contains("<p>")
}

fn extract_html_title(html: &str) -> Option<String> {
    let low = html.to_lowercase();
    let start = low.find("<title")?;
    let after_open = html[start..].find('>')? + start + 1;
    let end = low[after_open..].find("</title>")? + after_open;
    let raw = html[after_open..end].trim();
    if raw.is_empty() {
        None
    } else {
        Some(decode_html_entities(raw))
    }
}

/// Strips scripts, styles, comments, and tags from HTML, returning clean whitespace-collapsed text.
pub fn strip_html_to_text(html: &str) -> String {
    let mut s = html.to_string();
    for (open, close) in [("<script", "</script>"), ("<style", "</style>"), ("<!--", "-->")] {
        loop {
            let low = s.to_lowercase();
            let Some(start) = low.find(open) else { break };
            let Some(end_rel) = low[start..].find(close) else {
                s.truncate(start);
                break;
            };
            s.replace_range(start..start + end_rel + close.len(), " ");
        }
    }
    let mut out = String::with_capacity(s.len() / 2);
    let mut in_tag = false;
    for ch in s.chars() {
        if ch == '<' {
            in_tag = true;
            out.push(' ');
        } else if ch == '>' {
            in_tag = false;
        } else if !in_tag {
            out.push(ch);
        }
    }
    let decoded = decode_html_entities(&out);
    decoded.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_html_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&nbsp;", " ")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_validation_allows_public_and_blocks_private_urls() {
        assert!(validate_public_url("https://en.wikipedia.org/wiki/Dune").is_ok());
        assert!(validate_public_url("http://example.com/novel.txt").is_ok());
        assert!(validate_public_url("file:///etc/passwd").is_err());
        assert!(validate_public_url("http://127.0.0.1:8080/secret").is_err());
        assert!(validate_public_url("http://localhost/admin").is_err());
        assert!(validate_public_url("http://169.254.169.254/latest/meta-data").is_err());
        assert!(validate_public_url("http://10.0.0.1/").is_err());
        assert!(validate_public_url("http://192.168.1.5/").is_err());
        assert!(validate_public_url("https://example.com/a b").is_err());
    }

    #[test]
    fn html_strip_and_wiki_json_parsing_work_offline() {
        let html = "<html><head><title>Dune &amp; Arrakis</title><style>body{color:red}</style></head><body><script>alert(1)</script><p>Arrakis is a <b>desert</b> planet.</p></body></html>";
        assert_eq!(extract_html_title(html).as_deref(), Some("Dune & Arrakis"));
        assert_eq!(strip_html_to_text(html), "Dune & Arrakis Arrakis is a desert planet.");

        let search_json = r#"{"query":{"search":[{"title":"Dune (novel)","snippet":"..."}]}}"#;
        assert_eq!(parse_wiki_search_title(search_json).as_deref(), Some("Dune (novel)"));

        let summary_json = r#"{"title":"Dune (novel)","extract":"Dune is a 1965 epic science fiction novel by Frank Herbert."}"#;
        let snip = parse_wiki_summary_json(summary_json, "fallback").unwrap();
        assert_eq!(snip.title, "Dune (novel)");
        assert!(snip.text.contains("Frank Herbert"));
    }

    #[test]
    fn web_mode_round_trips() {
        assert_eq!(WebMode::parse("off"), Some(WebMode::Off));
        assert_eq!(WebMode::parse("on-demand"), Some(WebMode::OnDemand));
        assert_eq!(WebMode::parse("auto"), Some(WebMode::Auto));
        assert_eq!(WebMode::parse("nope"), None);
    }
}
