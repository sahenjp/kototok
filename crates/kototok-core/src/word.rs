//! Dictionary-free boundaries for word-mode replay. Each span is an upper
//! bound on a token, not a promise that the vocabulary contains a whole word.

use crate::script::{
    ScriptClass, classify_char, is_combining_or_joiner, multilingual_script_group,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    Japanese,
    Letter(u8),
    Number,
    Space,
    Symbol,
}

fn class(ch: char) -> Run {
    if ch.is_whitespace() {
        return Run::Space;
    }
    // Plane 3 Han extensions. Keep legacy pre-tokenization and model IDs stable.
    if matches!(ch as u32, 0x30000..=0x3134A | 0x31350..=0x33479) {
        return Run::Japanese;
    }
    match classify_char(ch) {
        // Leave okurigana and mixed Japanese compounds to the trained model.
        ScriptClass::Kanji
        | ScriptClass::Hiragana
        | ScriptClass::Katakana
        | ScriptClass::ProlongedMark => Run::Japanese,
        _ if ch.is_numeric() => Run::Number,
        ScriptClass::FullwidthAlnum => Run::Letter(multilingual_script_group('a')),
        _ if ch.is_alphabetic() => Run::Letter(multilingual_script_group(ch)),
        _ => Run::Symbol,
    }
}

fn extends(ch: char) -> bool {
    is_combining_or_joiner(ch)
        || matches!(ch, '\u{3099}' | '\u{309a}' | '\u{fe00}'..='\u{fe0f}'
            | '\u{1f3fb}'..='\u{1f3ff}' | '\u{e0100}'..='\u{e01ef}')
}

/// One forward scan with one scalar of lookahead. Punctuation stands alone
/// except for apostrophes between letters and separators between digits.
pub(crate) fn spans(mut text: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        let mut chars = text.char_indices().peekable();
        let (_, first) = chars.next()?;
        let run = class(first);
        let mut prev = first;
        let mut end = text.len();
        while let Some((i, ch)) = chars.next() {
            if !extends(ch) {
                let same = class(ch) == run;
                let keep = match run {
                    Run::Symbol => prev == '\u{200d}' && same,
                    Run::Letter(_) if matches!(ch, '\'' | '’' | '＇') => {
                        chars.peek().is_some_and(|&(_, next)| class(next) == run)
                    }
                    Run::Number
                        if matches!(ch, '.' | ',' | '．' | '，' | '٫' | '٬' | '\'' | '’') =>
                    {
                        chars.peek().is_some_and(|&(_, next)| class(next) == run)
                    }
                    _ => same,
                };
                if !keep {
                    end = i;
                    break;
                }
            }
            prev = ch;
        }
        let (span, rest) = text.split_at(end);
        text = rest;
        Some(span)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_and_internal_separators() {
        assert_eq!(
            spans("'can't' l’amour… 1,234.56!１２．３/٤٫٥").collect::<Vec<_>>(),
            [
                "'",
                "can't",
                "'",
                " ",
                "l’amour",
                "…",
                " ",
                "1,234.56",
                "!",
                "１２．３",
                "/",
                "٤٫٥"
            ]
        );
        assert_eq!(
            spans("a_b1..2").collect::<Vec<_>>(),
            ["a", "_", "b", "1", ".", ".", "2"]
        );
    }

    #[test]
    fn mixed_scripts_marks_and_emoji() {
        assert_eq!(spans("漢𰀀字A").collect::<Vec<_>>(), ["漢𰀀字", "A"]);
        assert_eq!(
            spans("cafe\u{301}ＡΩЯ漢字を調べるカタカナか\u{3099}한글\u{a0}नमस्ते👩🏽‍💻。")
                .collect::<Vec<_>>(),
            [
                "cafe\u{301}Ａ",
                "Ω",
                "Я",
                "漢字を調べるカタカナか\u{3099}",
                "한글",
                "\u{a0}",
                "नमस्ते",
                "👩🏽‍💻",
                "。"
            ]
        );
    }
}
