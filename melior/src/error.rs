use core::{
    convert::Infallible,
    error,
    fmt::{self, Display, Formatter},
    str::Utf8Error,
};

/// A Melior error.
#[derive(Debug, Eq, PartialEq)]
pub enum Error {
    /// A failure of pattern application.
    ApplyPatterns,
    /// An attribute of a type expected.
    AttributeExpected(&'static str, String),
    /// An attribute not found.
    AttributeNotFound(String),
    /// A failure of attribute parsing.
    AttributeParse(String),
    /// A block argument expected.
    BlockArgumentExpected(String),
    /// Mismatched numbers of items.
    CountMismatch {
        /// A name of items.
        name: &'static str,
        /// An expected number of items.
        expected: usize,
        /// An actual number of items.
        actual: usize,
    },
    /// A number of items out of bounds.
    CountOutOfBounds {
        /// A name of items.
        name: &'static str,
        /// A number of items.
        count: usize,
    },
    /// A dialect namespace expected.
    DialectNamespaceExpected(String),
    /// An element of a type expected.
    ElementExpected {
        /// A type name.
        r#type: &'static str,
        /// A value.
        value: String,
    },
    /// A failure of execution engine creation.
    ExecutionEngineCreation,
    /// A failure of function invocation.
    InvokeFunction,
    /// Mismatched numbers of types and locations.
    LocationCountMismatch {
        /// A number of types.
        types: usize,
        /// A number of locations.
        locations: usize,
    },
    /// A failure of operation build.
    OperationBuild,
    /// An operand not found.
    OperandNotFound(&'static str),
    /// An operation of a name expected.
    OperationExpected(&'static str, String),
    /// An operation result expected.
    OperationResultExpected(String),
    /// A failure of pass pipeline parsing.
    ParsePassPipeline(String),
    /// A pattern benefit out of bounds.
    PatternBenefitOutOfBounds(u16),
    /// A permutation expected.
    PermutationExpected(String),
    /// A position out of bounds.
    PositionOutOfBounds {
        /// A name of positioned elements.
        name: &'static str,
        /// A value containing the elements.
        value: String,
        /// An index.
        index: usize,
    },
    /// A failure of symbol use replacement.
    ReplaceSymbolUses,
    /// A result not found.
    ResultNotFound(&'static str),
    /// A failure of a pass run.
    RunPass,
    /// A symbol expected.
    SymbolExpected(String),
    /// A symbol not found.
    SymbolNotFound(String),
    /// A symbol table expected.
    SymbolTableExpected(String),
    /// A failure of module translation into LLVM IR.
    TranslateToLlvmIr,
    /// A type expected.
    TypeExpected(&'static str, String),
    /// An unknown diagnostic severity.
    UnknownDiagnosticSeverity(u32),
    /// Unregistered dialects not allowed.
    UnregisteredDialectsNotAllowed,
    /// A UTF-8 error.
    Utf8(Utf8Error),
    /// Mismatched numbers of values.
    ValueCountMismatch {
        /// A number of values to replace.
        from: usize,
        /// A number of replacement values.
        to: usize,
    },
    /// A failure of bytecode writing.
    WriteBytecode,
}

impl Display for Error {
    fn fmt(&self, formatter: &mut Formatter) -> fmt::Result {
        match self {
            Self::ApplyPatterns => write!(formatter, "failed to apply patterns"),
            Self::AttributeExpected(r#type, attribute) => {
                write!(formatter, "{type} attribute expected: {attribute}")
            }
            Self::AttributeNotFound(name) => {
                write!(formatter, "attribute {name} not found")
            }
            Self::AttributeParse(string) => {
                write!(formatter, "failed to parse attribute: {string}")
            }
            Self::BlockArgumentExpected(value) => {
                write!(formatter, "block argument expected: {value}")
            }
            Self::CountMismatch {
                name,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "{name} count mismatch: {expected} expected, {actual} given"
                )
            }
            Self::CountOutOfBounds { name, count } => {
                write!(formatter, "{name} count {count} out of bounds")
            }
            Self::DialectNamespaceExpected(namespace) => {
                write!(formatter, "dialect namespace expected: {namespace}")
            }
            Self::ElementExpected { r#type, value } => {
                write!(formatter, "element of {type} type expected: {value}")
            }
            Self::ExecutionEngineCreation => write!(formatter, "failed to create execution engine"),
            Self::InvokeFunction => write!(formatter, "failed to invoke JIT-compiled function"),
            Self::LocationCountMismatch { types, locations } => {
                write!(
                    formatter,
                    "location count mismatch: {types} types, {locations} locations"
                )
            }
            Self::OperationBuild => {
                write!(formatter, "operation build failed")
            }
            Self::OperandNotFound(name) => {
                write!(formatter, "operand {name} not found")
            }
            Self::OperationExpected(name, operation) => {
                write!(formatter, "{name} operation expected: {operation}")
            }
            Self::OperationResultExpected(value) => {
                write!(formatter, "operation result expected: {value}")
            }
            Self::ParsePassPipeline(message) => {
                write!(formatter, "failed to parse pass pipeline:\n{message}")
            }
            Self::PatternBenefitOutOfBounds(benefit) => {
                write!(formatter, "pattern benefit out of bounds: {benefit}")
            }
            Self::PermutationExpected(value) => {
                write!(formatter, "permutation expected: {value}")
            }
            Self::PositionOutOfBounds { name, value, index } => {
                write!(formatter, "{name} position {index} out of bounds: {value}")
            }
            Self::ReplaceSymbolUses => write!(formatter, "failed to replace symbol uses"),
            Self::ResultNotFound(name) => {
                write!(formatter, "result {name} not found")
            }
            Self::RunPass => write!(formatter, "failed to run pass"),
            Self::SymbolExpected(operation) => {
                write!(formatter, "symbol expected: {operation}")
            }
            Self::SymbolNotFound(name) => {
                write!(formatter, "symbol {name} not found")
            }
            Self::SymbolTableExpected(operation) => {
                write!(formatter, "symbol table expected: {operation}")
            }
            Self::TranslateToLlvmIr => {
                write!(formatter, "failed to translate module into LLVM IR")
            }
            Self::TypeExpected(r#type, actual) => {
                write!(formatter, "{type} type expected: {actual}")
            }
            Self::UnknownDiagnosticSeverity(severity) => {
                write!(formatter, "unknown diagnostic severity: {severity}")
            }
            Self::UnregisteredDialectsNotAllowed => {
                write!(formatter, "unregistered dialects not allowed")
            }
            Self::Utf8(error) => {
                write!(formatter, "{error}")
            }
            Self::ValueCountMismatch { from, to } => {
                write!(
                    formatter,
                    "value count mismatch: {from} from values, {to} to values"
                )
            }
            Self::WriteBytecode => write!(formatter, "failed to write bytecode"),
        }
    }
}

impl error::Error for Error {}

impl From<Utf8Error> for Error {
    fn from(error: Utf8Error) -> Self {
        Self::Utf8(error)
    }
}

impl From<Infallible> for Error {
    fn from(_: Infallible) -> Self {
        unreachable!()
    }
}
