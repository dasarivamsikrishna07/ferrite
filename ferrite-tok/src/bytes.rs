//! GPT-2's reversible byte <-> unicode mapping.
//!
//! Byte-level BPE works on raw bytes, but GPT-2's `vocab.json` and `merges.txt` are text files
//! that store tokens as strings, and `merges.txt` separates the two halves of a merge with a
//! space. Control bytes and the space byte would make those files ambiguous, so GPT-2 maps
//! every one of the 256 byte values to a *printable* unicode character:
//!
//! * the 188 bytes that already are printable Latin-1 characters (`!`..=`~`, `¡`..=`¬`,
//!   `®`..=`ÿ`) map to themselves;
//! * the remaining 68 bytes (control codes, space, DEL, NBSP, soft hyphen, ...) map, in order,
//!   to U+0100, U+0101, ... — so the space byte `0x20` becomes `Ġ` (U+0120), which is why
//!   GPT-2 tokens like `Ġthe` mean " the".
//!
//! The mapping is only a storage encoding: the tokenizer itself operates on bytes.

/// Returns the table `byte -> char` used by GPT-2 (`bytes_to_unicode` in OpenAI's encoder.py).
pub fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut printable = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        printable[b as usize] = true;
    }
    let mut next = 256u32;
    for b in 0..256usize {
        table[b] = if printable[b] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(next).expect("U+0100..U+0143 are valid chars");
            next += 1;
            c
        };
    }
    table
}

/// Inverse of [`bytes_to_unicode`], as a lookup indexed by code point (all mapped code points
/// are below U+0144). Entries that are not in the mapping hold `None`.
pub fn unicode_to_bytes() -> Vec<Option<u8>> {
    let table = bytes_to_unicode();
    let mut inv = vec![None; 0x144];
    for (b, &c) in table.iter().enumerate() {
        inv[c as usize] = Some(b as u8);
    }
    inv
}

/// Encodes raw token bytes as a GPT-2 style printable string.
pub fn bytes_to_token_string(bytes: &[u8], table: &[char; 256]) -> String {
    bytes.iter().map(|&b| table[b as usize]).collect()
}

/// Decodes a GPT-2 style printable token string back to bytes. Returns `None` if the string
/// contains a character outside the mapping.
pub fn token_string_to_bytes(s: &str, inv: &[Option<u8>]) -> Option<Vec<u8>> {
    s.chars()
        .map(|c| inv.get(c as usize).copied().flatten())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapping_is_a_bijection_onto_printable_chars() {
        let t = bytes_to_unicode();
        let mut seen = std::collections::HashSet::new();
        for &c in &t {
            assert!(
                !c.is_control() && !c.is_whitespace(),
                "{c:?} is not printable"
            );
            assert!(seen.insert(c));
        }
        assert_eq!(t[b' ' as usize], 'Ġ');
        assert_eq!(t[b'\n' as usize], 'Ċ');
        assert_eq!(t[b'a' as usize], 'a');
        let inv = unicode_to_bytes();
        let all: Vec<u8> = (0..=255).collect();
        let s = bytes_to_token_string(&all, &t);
        assert_eq!(token_string_to_bytes(&s, &inv).unwrap(), all);
    }
}
