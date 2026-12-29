//! Rules about the crate's own source text that the compiler does not enforce.

use std::fs;
use std::path::{Path, PathBuf};

/// Trailing marker a line carries when its non-ASCII content is deliberate.
///
/// It belongs on a line whose whole point is that the text is not ASCII, as in
/// the cases in `scanner_tests` that hand the scan a long dash to watch it come
/// back.
const DELIBERATE: &str = "non-ASCII on purpose";

/// Marker declaring that a literal deliberately spans several source lines.
///
/// It goes on the line the literal opens on, or the line above when the
/// opening line has no room for a comment. `the_scanner_reads_its_own_file`
/// treats a multi-line span as evidence of a scan that lost its place, and
/// this is how a fixture that means to span lines says so, instead of that
/// reading being weakened to accommodate it.
const MULTILINE: &str = "spans lines on purpose";

/// Every `.rs` file under `dir`, recursively.
fn rust_sources(dir: &Path) -> Vec<PathBuf> {
    let mut sources = Vec::new();
    let entries =
        fs::read_dir(dir).unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("readable directory entry").path();
        if path.is_dir() {
            sources.extend(rust_sources(&path));
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            sources.push(path);
        }
    }
    sources.sort();
    sources
}

/// The character literal opening at `quote`, and the index just past it.
///
/// A leading quote opens one of three things: an escaped character literal, a
/// plain one, or a lifetime. Only the first two close on a second quote, and
/// stepping over them is what keeps a `'"'` from opening a string that runs to
/// the end of the file. A lifetime yields no character and advances by one,
/// leaving the name to be read as ordinary code.
///
/// The character comes back because `'-'` holds text exactly as `"-"` does, and
/// the ASCII rule is about the text rather than about which quote encloses it.
fn character_literal(chars: &[char], quote: usize) -> (Option<String>, usize) {
    if chars.get(quote + 1) == Some(&'\\') {
        // Run to the closing quote rather than counting, which is what carries
        // the braces of `'\u{2014}'` without a second case for them.
        let mut cursor = quote + 3;
        while cursor < chars.len() && chars[cursor] != '\'' {
            cursor += 1;
        }
        // Every escape but `\u{...}` denotes an ASCII character, so spelling
        // the rest out verbatim reads the same to the check that follows.
        let content = match unicode_escape(chars, quote + 1) {
            Some((decoded, _)) => decoded.to_string(),
            None => chars[quote + 1..cursor.min(chars.len())].iter().collect(),
        };
        return (Some(content), (cursor + 1).min(chars.len()));
    }
    if chars.get(quote + 2) == Some(&'\'') {
        return (Some(chars[quote + 1].to_string()), quote + 3);
    }
    (None, quote + 1)
}

/// The character a `\u{...}` escape at `backslash` denotes, and the index past
/// it.
///
/// Returns `None` for every other escape and for a malformed one, leaving the
/// caller's plain-escape path to step over it.
fn unicode_escape(chars: &[char], backslash: usize) -> Option<(char, usize)> {
    if chars.get(backslash + 1) != Some(&'u') || chars.get(backslash + 2) != Some(&'{') {
        return None;
    }
    let mut cursor = backslash + 3;
    let mut digits = String::new();
    while chars.get(cursor).is_some_and(|c| c.is_ascii_hexdigit()) {
        digits.push(chars[cursor]);
        cursor += 1;
    }
    if digits.is_empty() || chars.get(cursor) != Some(&'}') {
        return None;
    }
    let code = u32::from_str_radix(&digits, 16).ok()?;
    Some((char::from_u32(code)?, cursor + 1))
}

/// What a single quote opens, which is what a derailing scan gets wrong.
///
/// `Literal` is the reading that keeps the quote inside `'"'` from opening a
/// string that runs on. `Nothing` does not step over character literals. A test
/// runs it over this file and expects the self-scan to refuse it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SingleQuote {
    /// A character literal, whose text the scan reports and steps over.
    Literal,
    /// Nothing, so the quote inside `'"'` opens a string.
    Nothing,
}

/// The string and character literals in one Rust source, each with the line
/// it opens on.
fn text_literals(source: &str) -> Vec<(usize, String)> {
    scan(source, SingleQuote::Literal)
}

/// The literals `single_quote` leaves the scan able to see.
///
/// A hand-rolled scanner rather than a parser. It tracks the three contexts a
/// quote can sit in and be inert (a line comment, a block comment, and the body
/// of a raw string), so a `//` inside a literal and a quote inside either a
/// comment or a `'"'` both read correctly. A lifetime is told from a character
/// literal by what follows it, and yields nothing.
///
/// Both quote characters enclose text, so both kinds come back: `'-'` can carry
/// a long dash exactly as `"-"` can. Escapes are dropped rather than resolved,
/// which loses nothing for an ASCII check because every escape but one denotes
/// an ASCII character. The exception is `\u{...}`, decoded here so a long dash
/// written that way is still seen, in either kind of literal.
///
/// The one blind spot left is nesting depth: a scan that derails reports Rust
/// code as literal content, and that content is ASCII, so it passes quietly.
/// `the_scanner_reads_its_own_file` is what closes that off, since this file
/// holds the character literals a derailing scan trips over.
fn scan(source: &str, single_quote: SingleQuote) -> Vec<(usize, String)> {
    let chars: Vec<char> = source.chars().collect();
    let mut literals = Vec::new();
    let mut index = 0;
    let mut line = 1;

    while index < chars.len() {
        match chars[index] {
            '\n' => {
                line += 1;
                index += 1;
            }
            '/' if chars.get(index + 1) == Some(&'/') => {
                while index < chars.len() && chars[index] != '\n' {
                    index += 1;
                }
            }
            '/' if chars.get(index + 1) == Some(&'*') => {
                let mut depth = 1;
                index += 2;
                while index < chars.len() && depth > 0 {
                    if chars[index] == '\n' {
                        line += 1;
                        index += 1;
                    } else if chars[index] == '/' && chars.get(index + 1) == Some(&'*') {
                        depth += 1;
                        index += 2;
                    } else if chars[index] == '*' && chars.get(index + 1) == Some(&'/') {
                        depth -= 1;
                        index += 2;
                    } else {
                        index += 1;
                    }
                }
            }
            '\'' if single_quote == SingleQuote::Literal => {
                let (content, next) = character_literal(&chars, index);
                if let Some(content) = content {
                    literals.push((line, content));
                }
                index = next;
            }
            'r' if matches!(chars.get(index + 1), Some('"') | Some('#')) => {
                let mut cursor = index + 1;
                let mut hashes = 0;
                while chars.get(cursor) == Some(&'#') {
                    hashes += 1;
                    cursor += 1;
                }
                if chars.get(cursor) != Some(&'"') {
                    index += 1;
                    continue;
                }
                let opened_on = line;
                cursor += 1;
                let mut content = String::new();
                while cursor < chars.len() {
                    if chars[cursor] == '"' {
                        let mut closing = cursor + 1;
                        let mut seen = 0;
                        while seen < hashes && chars.get(closing) == Some(&'#') {
                            seen += 1;
                            closing += 1;
                        }
                        if seen == hashes {
                            cursor = closing;
                            break;
                        }
                    }
                    if chars[cursor] == '\n' {
                        line += 1;
                    }
                    content.push(chars[cursor]);
                    cursor += 1;
                }
                literals.push((opened_on, content));
                index = cursor;
            }
            '"' => {
                let opened_on = line;
                let mut cursor = index + 1;
                let mut content = String::new();
                while cursor < chars.len() && chars[cursor] != '"' {
                    if chars[cursor] == '\\' {
                        if let Some((decoded, after)) = unicode_escape(&chars, cursor) {
                            content.push(decoded);
                            cursor = after;
                            continue;
                        }
                        cursor += 1;
                        if chars.get(cursor) == Some(&'\n') {
                            line += 1;
                        }
                        cursor += 1;
                        continue;
                    }
                    if chars[cursor] == '\n' {
                        line += 1;
                    }
                    content.push(chars[cursor]);
                    cursor += 1;
                }
                literals.push((opened_on, content));
                index = cursor + 1;
            }
            _ => index += 1,
        }
    }

    literals
}

/// No literal in the crate carries a non-ASCII character.
///
/// Literals are the half of the ASCII rule with a user-visible consequence:
/// an error message, a panic message and a generated doc string all reach
/// somebody's terminal, and a long dash or a typographic quote lands there
/// with them. Scanning the source rather than the messages a test happens to
/// provoke is what makes this a rule instead of a list, so a message added
/// tomorrow is covered without anyone remembering to add it.
#[test]
fn every_literal_is_ascii() {
    let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut offenders = Vec::new();

    for directory in ["src", "tests"] {
        for path in rust_sources(&crate_root.join(directory)) {
            let source = fs::read_to_string(&path).expect("readable source file");
            let lines: Vec<&str> = source.lines().collect();
            for (line, literal) in text_literals(&source) {
                if literal.is_ascii() {
                    continue;
                }
                if lines[line - 1].contains(DELIBERATE) {
                    continue;
                }
                let relative = path.strip_prefix(crate_root).unwrap_or(&path);
                offenders.push(format!("{}:{line}: {literal}", relative.display()));
            }
        }
    }

    assert!(
        offenders.is_empty(),
        "non-ASCII literals (mark a deliberate one with \"{DELIBERATE}\"):\n{}",
        offenders.join("\n")
    );
}

/// This file's own text.
fn self_source() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/source_text.rs");
    fs::read_to_string(&path).expect("readable source file")
}

/// What a scan of this file got wrong about the canary, empty when it held.
///
/// The canary has to come back once and last. A literal reported after it is
/// either one declared below the canary, which leaves it and everything under
/// it unguarded, or content a lost scan invented there.
fn canary_complaints(literals: &[(usize, String)]) -> Vec<String> {
    let found: Vec<usize> = literals
        .iter()
        .enumerate()
        .filter(|(_, (_, content))| content == SELF_SCAN_CANARY)
        .map(|(position, _)| position)
        .collect();
    let mut complaints = Vec::new();
    if found.len() != 1 {
        complaints.push(format!(
            "expected the canary once, found it {} times in {} literals",
            found.len(),
            literals.len()
        ));
    }
    let below = found.last().and_then(|last| literals.get(last + 1));
    if let Some((line, _)) = below {
        complaints.push(format!(
            "a literal on line {line} follows the canary; declare the canary below it"
        ));
    }
    complaints
}

/// The spans in a scan of this file that ran past their own closing quote.
fn run_on_complaints(literals: &[(usize, String)], lines: &[&str]) -> Vec<String> {
    let declared_multiline = |line: &usize| {
        [line.saturating_sub(1), line.saturating_sub(2)]
            .iter()
            .filter_map(|index| lines.get(*index))
            .any(|text| text.contains(MULTILINE))
    };
    literals
        .iter()
        .filter(|(line, content)| content.contains('\n') && !declared_multiline(line))
        .map(|(line, content)| format!("line {line}: a span of {} chars ran on", content.len()))
        .collect()
}

/// Both readings of a scan of this file's text, empty when it read the file
/// whole.
fn self_scan_complaints(source: &str, single_quote: SingleQuote) -> Vec<String> {
    let literals = scan(source, single_quote);
    let lines: Vec<&str> = source.lines().collect();
    canary_complaints(&literals)
        .into_iter()
        .chain(run_on_complaints(&literals, &lines))
        .collect()
}

/// The scanner reads its own file, which is the hardest one it has.
///
/// A scan that loses its place reports the code it skidded through as literal
/// content, and Rust code is ASCII, so `every_literal_is_ascii` passes
/// on a file it stopped reading. This file is where that would happen first:
/// it holds the crate's only `'"'` character literals, and each one is a quote
/// the scanner has to decline to open.
///
/// The run-on reading is the load-bearing one: every literal here is written
/// on one line unless it is marked with `MULTILINE`, so a span carrying an
/// unmarked newline is a span that ran past its own closing quote.
///
/// The canary is the backstop for the case the run-on reading cannot see: a
/// scan that loses its place and finds it again would leave spans that each
/// look ordinary, and swallowing the canary is what shows the text between them
/// went unread.
#[test]
fn the_scanner_reads_its_own_file() {
    let complaints = self_scan_complaints(&self_source(), SingleQuote::Literal);
    assert!(
        complaints.is_empty(),
        "the scan of this file lost its place:\n{}",
        complaints.join("\n")
    );
}

/// With `SingleQuote::Nothing` the scan does not step over character literals.
/// The quote inside `'"'` opens a string and the text behind it goes unread. The
/// stray quotes re-pair before the end of this file. The canary still comes back
/// once and last, and the run-on spans show the mistake.
#[test]
fn a_scan_that_does_not_read_character_literals_is_refused() {
    let complaints = self_scan_complaints(&self_source(), SingleQuote::Nothing);
    assert!(
        !complaints.is_empty(),
        "a scan that opened the quote inside a character literal read this file clean"
    );
}

/// The canary reading refuses a scan that never reached the canary.
#[test]
fn a_scan_missing_the_canary_is_refused() {
    let swallowed = [(1, "everything the scan did reach".to_string())];
    assert!(!canary_complaints(&swallowed).is_empty());
}

/// The canary reading refuses a literal declared below the canary.
#[test]
fn a_literal_below_the_canary_is_refused() {
    let trailing = [
        (1, SELF_SCAN_CANARY.to_string()),
        (2, "declared below the canary".to_string()),
    ];
    assert!(!canary_complaints(&trailing).is_empty());
}

/// The canary reading accepts the shape this file is written in.
#[test]
fn a_scan_ending_on_the_canary_is_accepted() {
    let ending_on_it = [
        (1, "declared above the canary".to_string()),
        (2, SELF_SCAN_CANARY.to_string()),
    ];
    assert!(canary_complaints(&ending_on_it).is_empty());
}

/// Unit cases for the scanner, whose helpers the readings above rest on.
///
/// Every function in this file is a test already, so the module carries no
/// `cfg` of its own.
mod scanner_tests {
    use super::{text_literals, unicode_escape};

    #[test]
    fn a_quote_inside_a_comment_opens_nothing() {
        let literals = text_literals("// a \" quote\nlet x = \"kept\";\n");
        assert_eq!(literals, vec![(2, "kept".to_string())]);
    }

    #[test]
    fn a_comment_marker_inside_a_literal_is_content() {
        let literals = text_literals("let x = \"http://example\";\n");
        assert_eq!(literals, vec![(1, "http://example".to_string())]);
    }

    #[test]
    fn an_escaped_quote_does_not_close_a_literal() {
        let literals = text_literals("let x = \"a\\\"b\";\n");
        assert_eq!(literals, vec![(1, "ab".to_string())]);
    }

    #[test]
    fn a_raw_literal_keeps_its_backslashes_and_quotes() {
        let literals = text_literals("let x = r#\"a\\\"b\"#;\n");
        assert_eq!(literals, vec![(1, "a\\\"b".to_string())]);
    }

    #[test]
    fn a_block_comment_hides_its_literals() {
        let literals = text_literals("/* \"hidden\" */ let x = \"seen\";\n");
        assert_eq!(literals, vec![(1, "seen".to_string())]);
    }

    #[test]
    fn a_continued_literal_reports_the_line_it_opened_on() {
        let literals = text_literals("\n\nlet x = \"first \\\n    second\";\n");
        assert_eq!(literals, vec![(3, "first     second".to_string())]);
    }

    #[test]
    fn a_character_literal_holding_a_quote_opens_nothing() {
        let literals = text_literals("if c == '\"' { }\nlet x = \"kept\";\n");
        assert_eq!(
            literals,
            vec![(1, "\"".to_string()), (2, "kept".to_string())]
        );
    }

    #[test]
    fn an_escaped_character_literal_is_read_whole() {
        let literals = text_literals("if c == '\\'' { }\nlet x = \"kept\";\n");
        assert_eq!(
            literals,
            vec![(1, "\\'".to_string()), (2, "kept".to_string())]
        );
    }

    /// A long dash spelled as an escape inside single quotes, which is the
    /// other half of the route the string-side decoding closes.
    #[test]
    fn a_braced_escape_in_a_character_literal_is_decoded() {
        let literals = text_literals("if c == '\\u{2014}' { }\nlet x = \"kept\";\n");
        assert_eq!(
            literals,
            vec![
                (1, "\u{2014}".to_string()), // non-ASCII on purpose
                (2, "kept".to_string())
            ]
        );
    }

    /// The three forms in which Rust source has a long dash in single quotes.
    #[test]
    fn a_character_literal_carries_its_text_to_the_check() {
        for source in [
            "let dash = '\u{2014}';", // non-ASCII on purpose
            "let dash = '\\u{2014}';",
            "s.split('\u{2014}').count();", // non-ASCII on purpose
        ] {
            let literals = text_literals(source);
            assert_eq!(literals.len(), 1, "in {source}");
            assert!(!literals[0].1.is_ascii(), "in {source}");
        }
    }

    #[test]
    fn an_ascii_character_literal_stays_ascii() {
        let literals = text_literals("if c == 'x' { }\n");
        assert_eq!(literals, vec![(1, "x".to_string())]);
    }

    /// A literal written across source lines, which is how the config fixtures
    /// elsewhere in these tests are shaped.
    ///
    /// The source under test spans lines itself, so it is also what proves the
    /// `MULTILINE` declaration keeps `the_scanner_reads_its_own_file` honest
    /// rather than being weakened by the first fixture of this shape.
    #[test]
    fn a_literal_spanning_source_lines_is_read_whole() {
        // spans lines on purpose
        let source = "let x = \"first
second\";";
        assert_eq!(
            text_literals(source),
            vec![(1, "first\nsecond".to_string())]
        );
    }

    #[test]
    fn a_lifetime_does_not_swallow_the_literal_after_it() {
        let literals = text_literals("fn f<'a>(x: &'a str) { let y = \"kept\"; }\n");
        assert_eq!(literals, vec![(1, "kept".to_string())]);
    }

    /// The escape a long dash would be smuggled in as, decoded and seen.
    ///
    /// The expected value spells the same escape and the check decodes it, so
    /// that line carries `DELIBERATE`: the non-ASCII text is the point there
    /// rather than a lapse.
    #[test]
    fn a_braced_escape_in_a_string_is_decoded() {
        let literals = text_literals("let x = \"a\\u{2014}b\";\n");
        assert_eq!(literals, vec![(1, "a\u{2014}b".to_string())]); // non-ASCII on purpose
        assert!(!literals[0].1.is_ascii());
    }

    #[test]
    fn an_escape_that_is_not_a_codepoint_is_left_to_the_plain_path() {
        let chars: Vec<char> = "\\u{}".chars().collect();
        assert_eq!(unicode_escape(&chars, 0), None);
        let chars: Vec<char> = "\\next".chars().collect();
        assert_eq!(unicode_escape(&chars, 0), None);
    }
}

/// Text the scan of this file must come back with, and the last literal it
/// reports.
///
/// The declaration closes the file so that every literal above it, character
/// literals included, is one a scan has to get past to reach it.
/// `the_scanner_reads_its_own_file` holds it there rather than trusting the
/// layout: a literal declared below this one fails that test, and moving the
/// declaration down again is the fix.
const SELF_SCAN_CANARY: &str = "the scan reached the end of the scanner";
