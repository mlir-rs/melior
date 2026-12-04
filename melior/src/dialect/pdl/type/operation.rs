use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A PDL operation type.
    OperationType,
    // spell-checker: disable-next-line
    mlirTypeIsAPDLOperationType,
    "PDL operation",
    mlirPDLOperationTypeGetName,
    mlirPDLOperationTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(OperationType::name().as_str(), Ok("pdl.operation"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            OperationType::try_from(Type::parse(&context, "!pdl.operation").unwrap())
                .unwrap()
                .id(),
            OperationType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!pdl.value").unwrap().id(),
            OperationType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(OperationType::try_from(Type::parse(&context, "!pdl.operation").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(OperationType::try_from(Type::parse(&context, "!pdl.value").unwrap()).is_err());
    }
}
