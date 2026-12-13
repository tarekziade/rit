use rit_runtime::*;

pub fn rit_impl(s: String) -> RitResult<(Vec<String>, String, bool)> {
    Ok((py_split_whitespace(&s), py_strip(&s), py_isspace(&s)))
}
