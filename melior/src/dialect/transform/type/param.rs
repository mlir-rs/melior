use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A transform param type.
    ParamType,
    mlirTypeIsATransformParamType,
    "transform param",
    mlirTransformParamTypeGetName,
    mlirTransformParamTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(ParamType::name().as_str(), Ok("transform.param"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            ParamType::try_from(Type::parse(&context, "!transform.param<i64>").unwrap())
                .unwrap()
                .id(),
            ParamType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!transform.any_param").unwrap().id(),
            ParamType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            ParamType::try_from(Type::parse(&context, "!transform.param<i64>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            ParamType::try_from(Type::parse(&context, "!transform.any_param").unwrap()).is_err()
        );
    }
}
