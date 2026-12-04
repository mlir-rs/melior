use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A transform any param type.
    AnyParamType,
    mlirTypeIsATransformAnyParamType,
    "transform any param",
    mlirTransformAnyParamTypeGetName,
    mlirTransformAnyParamTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(AnyParamType::name().as_str(), Ok("transform.any_param"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            AnyParamType::try_from(Type::parse(&context, "!transform.any_param").unwrap())
                .unwrap()
                .id(),
            AnyParamType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!transform.param<i64>").unwrap().id(),
            AnyParamType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            AnyParamType::try_from(Type::parse(&context, "!transform.any_param").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            AnyParamType::try_from(Type::parse(&context, "!transform.param<i64>").unwrap())
                .is_err()
        );
    }
}
