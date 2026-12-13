use rit_runtime::*;

fn is_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | '\x0b' | '\x0c' | '\x1c' | '\x1d' | '\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut iter = s.char_indices().peekable();
    while let Some((i, c)) = iter.next() {
        if is_line_break(c) {
            out.push(&s[start..i]);
            let mut end = i + c.len_utf8();
            if c == '\r' {
                if let Some(&(j, '\n')) = iter.peek() {
                    end = j + 1;
                    iter.next();
                }
            }
            start = end;
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn strip_set<'a>(s: &'a str, set: &[char]) -> &'a str {
    s.trim_matches(|c: char| set.contains(&c))
}

pub fn rit_impl(file_content: String) -> RitResult<Vec<String>> {
    if !file_content.contains("__all__") {
        return Ok(Vec::new());
    }

    let lines = py_splitlines(&file_content);
    let mut start_index: Option<usize> = None;
    for (index, line) in lines.iter().enumerate() {
        if line.starts_with("__all__") {
            start_index = Some(index);
        }
    }

    let start = match start_index {
        Some(s) => s,
        None => return Ok(Vec::new()),
    };

    let lines = &lines[start..];
    let first = lines[0];

    if first.ends_with(']') {
        let mut parts = first.split('=');
        parts.next();
        let seg = match parts.next() {
            Some(s) => s,
            None => return Err(RitError::Index("list index out of range".to_string())),
        };
        let inner = strip_set(seg, &[' ', '[', ']']);
        let set = ['"', '\'', ' '];
        Ok(inner
            .split(',')
            .map(|obj| strip_set(obj, &set).to_string())
            .collect())
    } else {
        let mut all: Vec<String> = Vec::new();
        let set = ['"', '\'', ',', ' '];
        for line in &lines[1..] {
            if py_strip(line) == "]" {
                return Ok(all);
            } else {
                all.push(strip_set(line, &set).to_string());
            }
        }
        Ok(all)
    }
}
