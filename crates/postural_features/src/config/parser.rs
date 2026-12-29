//! Thin wrapper around rustpython-parser.

use rustpython_parser::Parse;
use rustpython_parser::ast::{self, Ranged};
use rustpython_parser::text_size::{TextLen, TextSize};

use super::error::ConfigError;

/// The error of the parser for a string without a closing quote. Its position is
/// behind the line break.
const OPEN_STRING: &str = "EOL while scanning string literal";

/// Parse a Python source string into a list of statements.
pub fn parse_source(source: &str, source_name: &str) -> Result<Vec<ast::Stmt>, ConfigError> {
    ast::Suite::parse(source, source_name).map_err(|e| {
        let message = e.error.to_string();
        let behind = u32::from(message == OPEN_STRING);
        // The end of the file is behind the line break of the last line.
        let offset = u32::from(e.offset)
            .saturating_sub(behind)
            .min(source.trim_end().len() as u32);
        let (line, column) = offset_to_line_col(source, offset);
        ConfigError::parse(message, source_name).with_location(line, column)
    })
}

/// A node of the source that an error can point to.
pub(crate) trait ErrorSite: Ranged {
    /// The position that an error about this node names.
    fn error_offset(&self) -> TextSize {
        self.range().start()
    }
}

impl ErrorSite for ast::Expr {}
impl ErrorSite for ast::ExprConstant {}
impl ErrorSite for ast::ExprName {}
impl ErrorSite for ast::ExprUnaryOp {}
impl ErrorSite for ast::Keyword {}
impl ErrorSite for ast::Stmt {}
impl ErrorSite for ast::StmtImport {}

impl ErrorSite for ast::ExprAttribute {
    /// The start of the name behind the dot. In a chain over several lines, the start
    /// of the node is in the first line of the chain.
    fn error_offset(&self) -> TextSize {
        self.range().end() - self.attr.as_str().text_len()
    }
}

impl ErrorSite for ast::ExprCall {
    fn error_offset(&self) -> TextSize {
        match self.func.as_ref() {
            ast::Expr::Attribute(method) => method.error_offset(),
            function => function.error_offset(),
        }
    }
}

/// Convert a byte offset in the source to a 1-based (line, column) pair.
pub fn offset_to_line_col(source: &str, offset: u32) -> (usize, usize) {
    let offset = offset as usize;
    let mut line = 1;
    let mut col = 1;
    for (i, ch) in source.char_indices() {
        if i >= offset {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_valid_source() {
        let source = "x = 1\ny = 2\n";
        let stmts = parse_source(source, "<test>").unwrap();
        assert_eq!(stmts.len(), 2);
    }

    #[test]
    fn test_parse_invalid_source() {
        let result = parse_source("def :", "<test>");
        assert!(result.is_err());
    }

    #[test]
    fn test_offset_to_line_col() {
        let source = "abc\ndef\nghi";
        assert_eq!(offset_to_line_col(source, 0), (1, 1));
        assert_eq!(offset_to_line_col(source, 3), (1, 4)); // newline char
        assert_eq!(offset_to_line_col(source, 4), (2, 1)); // 'd'
        assert_eq!(offset_to_line_col(source, 8), (3, 1)); // 'g'
    }
}
