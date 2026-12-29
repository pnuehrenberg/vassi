//! The errors of a config file.

use std::fmt;

/// Source location in a config file (1-based line and column).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLocation {
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug)]
pub enum ConfigErrorKind {
    Io(String),
    /// The file is not valid Python.
    Parse(String),
    /// An import is missing or not allowed.
    ImportValidation(String),
    /// Python syntax a config cannot use, such as control flow and operators.
    UnsupportedSyntax(String),
    UndefinedVariable {
        name: String,
        /// What to do about it.
        hint: Option<String>,
    },
    /// Type mismatch (e.g., calling magnitude() on a Point).
    TypeMismatch(String),
    ArgumentError(String),
    /// The numbers of features of two operands do not match.
    CardinalityMismatch(String),
    Compilation(String),
    MissingCompile,
    MultipleCompile {
        lines: Vec<usize>,
    },
    /// An assignment to a reserved name.
    BuiltinReassignment(String),
}

#[derive(Clone, Debug)]
pub struct ConfigError {
    pub kind: ConfigErrorKind,
    pub location: Option<SourceLocation>,
    pub source_name: String,
}

impl ConfigError {
    pub fn new(kind: ConfigErrorKind, source_name: impl Into<String>) -> Self {
        Self {
            kind,
            location: None,
            source_name: source_name.into(),
        }
    }

    pub fn with_location(mut self, line: usize, column: usize) -> Self {
        self.location = Some(SourceLocation { line, column });
        self
    }

    pub fn io(path: &std::path::Path, err: std::io::Error) -> Self {
        Self {
            kind: ConfigErrorKind::Io(err.to_string()),
            location: None,
            source_name: path.display().to_string(),
        }
    }

    pub fn parse(msg: impl Into<String>, source_name: impl Into<String>) -> Self {
        Self::new(ConfigErrorKind::Parse(msg.into()), source_name)
    }

    pub fn unsupported(
        msg: impl Into<String>,
        source_name: impl Into<String>,
        line: usize,
        column: usize,
    ) -> Self {
        Self::new(ConfigErrorKind::UnsupportedSyntax(msg.into()), source_name)
            .with_location(line, column)
    }

    pub fn type_mismatch(
        msg: impl Into<String>,
        source_name: impl Into<String>,
        line: usize,
        column: usize,
    ) -> Self {
        Self::new(ConfigErrorKind::TypeMismatch(msg.into()), source_name)
            .with_location(line, column)
    }

    pub fn argument_error(
        msg: impl Into<String>,
        source_name: impl Into<String>,
        line: usize,
        column: usize,
    ) -> Self {
        Self::new(ConfigErrorKind::ArgumentError(msg.into()), source_name)
            .with_location(line, column)
    }

    pub fn compile_error(
        msg: impl Into<String>,
        source_name: impl Into<String>,
        line: usize,
        column: usize,
    ) -> Self {
        Self::new(ConfigErrorKind::Compilation(msg.into()), source_name).with_location(line, column)
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ConfigError")?;
        if !self.source_name.is_empty() {
            write!(f, " in \"{}\"", self.source_name)?;
        }
        if let Some(loc) = &self.location {
            write!(f, " at line {}", loc.line)?;
        }
        write!(f, ": ")?;

        match &self.kind {
            ConfigErrorKind::Io(msg) => write!(f, "{msg}"),
            ConfigErrorKind::Parse(msg) => write!(f, "{msg}"),
            ConfigErrorKind::ImportValidation(msg) => write!(f, "{msg}"),
            ConfigErrorKind::UnsupportedSyntax(msg) => write!(f, "{msg}"),
            ConfigErrorKind::UndefinedVariable { name, hint } => {
                write!(f, "undefined variable '{name}'")?;
                if let Some(hint) = hint {
                    write!(f, " ({hint})")?;
                }
                Ok(())
            }
            ConfigErrorKind::TypeMismatch(msg) => write!(f, "{msg}"),
            ConfigErrorKind::ArgumentError(msg) => write!(f, "{msg}"),
            ConfigErrorKind::CardinalityMismatch(msg) => write!(f, "{msg}"),
            ConfigErrorKind::Compilation(msg) => write!(f, "{msg}"),
            ConfigErrorKind::MissingCompile => {
                write!(
                    f,
                    "no .compile() call found; call .compile() on the expression that contains \
                     all features"
                )
            }
            ConfigErrorKind::MultipleCompile { lines } => {
                write!(
                    f,
                    "multiple .compile() calls found (lines {}); a config must produce exactly one kernel",
                    lines
                        .iter()
                        .map(|l| l.to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
            ConfigErrorKind::BuiltinReassignment(name) => {
                write!(
                    f,
                    "'{name}' is the name of a function or class that a config can use; \
                     choose another name for the variable"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

/// The closest name with at most three edits, which must be fewer than its length.
pub fn suggest_name<'a>(name: &str, candidates: impl Iterator<Item = &'a str>) -> Option<String> {
    // Among equally close names, the first in alphabetical order.
    candidates
        .map(|candidate| (edit_distance(name, candidate), candidate))
        .filter(|(distance, _)| *distance <= 3 && *distance < name.len())
        .min()
        .map(|(_, candidate)| candidate.to_string())
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let n = a.len();
    let m = b.len();
    let mut dp = vec![vec![0usize; m + 1]; n + 1];
    for (i, row) in dp.iter_mut().enumerate().take(n + 1) {
        row[0] = i;
    }
    for (j, cell) in dp[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            dp[i][j] = (dp[i - 1][j] + 1)
                .min(dp[i][j - 1] + 1)
                .min(dp[i - 1][j - 1] + cost);
        }
    }
    dp[n][m]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_suggest_name() {
        let candidates = ["Point", "StaticPoint", "Scalar", "Layout"];
        assert_eq!(
            suggest_name("Pont", candidates.iter().copied()),
            Some("Point".to_string())
        );
        assert_eq!(
            suggest_name("pont", candidates.iter().copied()),
            Some("Point".to_string())
        );
        assert_eq!(suggest_name("xyzabc", candidates.iter().copied()), None);
    }

    #[test]
    fn test_config_error_display() {
        let err = ConfigError::new(ConfigErrorKind::MissingCompile, "test.py");
        assert!(err.to_string().contains("no .compile() call found"));

        let err = ConfigError::unsupported("if statements not allowed", "test.py", 5, 1);
        let msg = err.to_string();
        assert!(msg.contains("line 5"));
        assert!(msg.contains("if statements not allowed"));
    }
}
