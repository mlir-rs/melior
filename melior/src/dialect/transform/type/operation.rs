use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A transform operation type.
    OperationType,
    mlirTypeIsATransformOperationType,
    "transform operation",
    mlirTransformOperationTypeGetName,
    mlirTransformOperationTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(OperationType::name().as_str(), Ok("transform.op"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            OperationType::try_from(Type::parse(&context, "!transform.op<\"func.func\">").unwrap())
                .unwrap()
                .id(),
            OperationType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!transform.any_op").unwrap().id(),
            OperationType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            OperationType::try_from(Type::parse(&context, "!transform.op<\"func.func\">").unwrap())
                .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            OperationType::try_from(Type::parse(&context, "!transform.any_op").unwrap()).is_err()
        );
    }
}
