use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A transform any value type.
    AnyValueType,
    mlirTypeIsATransformAnyValueType,
    "transform any value",
    mlirTransformAnyValueTypeGetName,
    mlirTransformAnyValueTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(AnyValueType::name().as_str(), Ok("transform.any_value"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            AnyValueType::try_from(Type::parse(&context, "!transform.any_value").unwrap())
                .unwrap()
                .id(),
            AnyValueType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!transform.any_op").unwrap().id(),
            AnyValueType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            AnyValueType::try_from(Type::parse(&context, "!transform.any_value").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            AnyValueType::try_from(Type::parse(&context, "!transform.any_op").unwrap()).is_err()
        );
    }
}
