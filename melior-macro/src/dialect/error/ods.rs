use thiserror::Error;

#[derive(Debug, Error)]
pub enum OdsError {
    #[error("record should be a sub-class of {0}")]
    ExpectedSuperClass(&'static str),
    #[error("record is not a supported trait")]
    InvalidTrait,
    #[error(
        "multiple variadic operands/results require SameVariadicOperandSize, \
        SameVariadicResultSize, or AttrSizedOperandSegments/AttrSizedResultSegments trait"
    )]
    MissingVariadicSizeTrait,
    #[error("record should not be a sub-class of {0}")]
    UnexpectedSuperClass(&'static str),
    #[error("unnamed argument in {0} DAG")]
    UnnamedDagArg(&'static str),
}
