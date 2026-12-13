use rit_runtime::*;

#[inline]
fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        if is_line_break(c) {
            out.push(&s[start..i]);
            let mut next = i + c.len_utf8();
            if c == '\r' && next < bytes.len() && bytes[next] == b'\n' {
                iter.next();
                next += 1;
            }
            start = next;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

pub fn rit_impl(file_content: String) -> RitResult<Vec<String>> {
    if !file_content.contains("__all__") {
        return Ok(Vec::new());
    }
    let lines = py_splitlines(&file_content);
    let mut start_index: Option<usize> = None;
    for (i, line) in lines.iter().enumerate() {
        if line.starts_with("__all__") {
            start_index = Some(i);
        }
    }
    let si = match start_index {
        None => return Ok(Vec::new()),
        Some(i) => i,
    };
    let lines = &lines[si..];
    let first = lines[0];

    if first.ends_with(']') {
        let part = match first.split('=').nth(1) {
            Some(p) => p,
            None => return Err(RitError::Index("list index out of range".to_string())),
        };
        let inner = part.trim_matches(|c: char| c == ' ' || c == '[' || c == ']');
        return Ok(inner
            .split(',')
            .map(|o| {
                o.trim_matches(|c: char| c == '"' || c == '\'' || c == ' ')
                    .to_string()
            })
            .collect());
    }

    let mut all: Vec<String> = Vec::new();
    for line in &lines[1..] {
        let stripped = line.trim_matches(|c: char| py_isspace_char(c));
        if stripped == "]" {
            return Ok(all);
        }
        all.push(
            line.trim_matches(|c: char| c == '"' || c == '\'' || c == ',' || c == ' ')
                .to_string(),
        );
    }
    Ok(all)
}
