use rit_runtime::*;

pub fn rit_impl(text: String, shift: i64) -> RitResult<String> {
    // (c + shift) mod 26 == (c + shift mod 26) mod 26 exactly, and avoids overflow.
    let s = shift.rem_euclid(26) as u32;
    let mut res = String::with_capacity(text.len());
    for ch in text.chars() {
        if ('a'..='z').contains(&ch) {
            let c = (ch as u32 - 97 + s) % 26 + 97;
            res.push(char::from(c as u8));
        } else if ('A'..='Z').contains(&ch) {
            let c = (ch as u32 - 65 + s) % 26 + 65;
            res.push(char::from(c as u8));
        } else {
            res.push(ch);
        }
    }
    Ok(res)
}
