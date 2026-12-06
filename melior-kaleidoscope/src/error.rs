use crate::location::Location;
use core::str::Utf8Error;
use thiserror::Error;

/// A compilation error.
#[derive(Debug, Error)]
pub enum Error {
    /// A mismatched number of function arguments.
    #[error("function '{function}' expects {expected} arguments but got {actual}")]
    ArgumentCount {
        /// A function name.
        function: String,
        /// An expected count.
        expected: usize,
        /// An actual count.
        actual: usize,
    },
    /// A failure of MLIR generation.
    #[error("{location}: {message}")]
    CodeGeneration {
        /// A location of an AST node.
        location: Location,
        /// A message.
        message: String,
    },
    /// A function not found.
    #[error("unknown function '{0}'")]
    FunctionNotFound(String),
    /// A function without a body block or a return operation.
    #[error("function '{0}' is invalid")]
    InvalidFunction(String),
    /// A failure to lower an operation.
    #[error("failed to lower operation: {0}")]
    Lowering(String),
    /// A Melior error.
    #[error(transparent)]
    Melior(#[from] melior::Error),
    /// A failure to parse an MLIR module.
    #[error("failed to parse MLIR module")]
    ModuleParse,
    /// A recursive function that cannot be inlined.
    #[error("recursive function '{0}' cannot be inlined")]
    RecursiveFunction(String),
    /// A mismatched number of function results.
    #[error("call to function '{function}' expects {expected} results but got {actual}")]
    ResultCount {
        /// A function name.
        function: String,
        /// An expected count.
        expected: usize,
        /// An actual count.
        actual: usize,
    },
    /// A failure of shape inference.
    #[error("failed to infer shapes: {0}")]
    ShapeInference(String),
    /// A syntax error.
    #[error("{location}: {message}")]
    Syntax {
        /// A location of a token.
        location: Location,
        /// A message.
        message: String,
    },
    /// A failure of module verification.
    #[error("failed to verify module")]
    Verification,
}

impl From<Utf8Error> for Error {
    fn from(error: Utf8Error) -> Self {
        Self::Melior(error.into())
    }
}
