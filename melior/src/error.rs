use core::{convert::Infallible, str::Utf8Error};
use thiserror::Error;

/// A Melior error.
#[derive(Debug, Eq, Error, PartialEq)]
pub enum Error {
    /// A failure of pattern application.
    #[error("failed to apply patterns")]
    ApplyPatterns,
    /// An attribute of a type expected.
    #[error("{0} attribute expected: {1}")]
    AttributeExpected(&'static str, String),
    /// An attribute not found.
    #[error("attribute {0} not found")]
    AttributeNotFound(String),
    /// A failure of attribute parsing.
    #[error("failed to parse attribute: {0}")]
    AttributeParse(String),
    /// A block argument expected.
    #[error("block argument expected: {0}")]
    BlockArgumentExpected(String),
    /// Mismatched numbers of items.
    #[error("{name} count mismatch: {expected} expected, {actual} given")]
    CountMismatch {
        /// A name of items.
        name: &'static str,
        /// An expected number of items.
        expected: usize,
        /// An actual number of items.
        actual: usize,
    },
    /// A dialect namespace expected.
    #[error("dialect namespace expected: {0}")]
    DialectNamespaceExpected(String),
    /// An element of a type expected.
    #[error("element of {type} type expected: {value}")]
    ElementExpected {
        /// A type name.
        r#type: &'static str,
        /// A value.
        value: String,
    },
    /// A failure of execution engine creation.
    #[error("failed to create execution engine")]
    ExecutionEngineCreation,
    /// A failure of function invocation.
    #[error("failed to invoke JIT-compiled function")]
    InvokeFunction,
    /// Mismatched numbers of types and locations.
    #[error("location count mismatch: {types} types, {locations} locations")]
    LocationCountMismatch {
        /// A number of types.
        types: usize,
        /// A number of locations.
        locations: usize,
    },
    /// A failure of operation build.
    #[error("operation build failed")]
    OperationBuild,
    /// An operand not found.
    #[error("operand {0} not found")]
    OperandNotFound(&'static str),
    /// An operation result expected.
    #[error("operation result expected: {0}")]
    OperationResultExpected(String),
    /// A failure of pass pipeline parsing.
    #[error("failed to parse pass pipeline:\n{0}")]
    ParsePassPipeline(String),
    /// A pattern benefit out of bounds.
    #[error("pattern benefit out of bounds: {0}")]
    PatternBenefitOutOfBounds(u16),
    /// A permutation expected.
    #[error("permutation expected: {0}")]
    PermutationExpected(String),
    /// A position out of bounds.
    #[error("{name} position {index} out of bounds: {value}")]
    PositionOutOfBounds {
        /// A name of positioned elements.
        name: &'static str,
        /// A value containing the elements.
        value: String,
        /// An index.
        index: usize,
    },
    /// A failure of symbol use replacement.
    #[error("failed to replace symbol uses")]
    ReplaceSymbolUses,
    /// A result not found.
    #[error("result {0} not found")]
    ResultNotFound(&'static str),
    /// A failure of a pass run.
    #[error("failed to run pass")]
    RunPass,
    /// A symbol expected.
    #[error("symbol expected: {0}")]
    SymbolExpected(String),
    /// A symbol not found.
    #[error("symbol {0} not found")]
    SymbolNotFound(String),
    /// A symbol table expected.
    #[error("symbol table expected: {0}")]
    SymbolTableExpected(String),
    /// A failure of module translation into LLVM IR.
    #[error("failed to translate module into LLVM IR")]
    TranslateToLlvmIr,
    /// A type expected.
    #[error("{0} type expected: {1}")]
    TypeExpected(&'static str, String),
    /// An unknown diagnostic severity.
    #[error("unknown diagnostic severity: {0}")]
    UnknownDiagnosticSeverity(u32),
    /// Unregistered dialects not allowed.
    #[error("unregistered dialects not allowed")]
    UnregisteredDialectsNotAllowed,
    /// A UTF-8 error.
    #[error(transparent)]
    Utf8(#[from] Utf8Error),
    /// Mismatched numbers of values.
    #[error("value count mismatch: {from} from values, {to} to values")]
    ValueCountMismatch {
        /// A number of values to replace.
        from: usize,
        /// A number of replacement values.
        to: usize,
    },
    /// A failure of bytecode writing.
    #[error("failed to write bytecode")]
    WriteBytecode,
}

impl From<Infallible> for Error {
    fn from(_: Infallible) -> Self {
        unreachable!()
    }
}
