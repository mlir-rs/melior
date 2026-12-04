use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An EmitC lvalue type.
    LValueType,
    mlirTypeIsAEmitCLValueType,
    "EmitC lvalue",
    mlirEmitCLValueTypeGetName,
    mlirEmitCLValueTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(LValueType::name().as_str(), Ok("emitc.lvalue"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            LValueType::try_from(Type::parse(&context, "!emitc.lvalue<i32>").unwrap())
                .unwrap()
                .id(),
            LValueType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!emitc.ptr<i32>").unwrap().id(),
            LValueType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(LValueType::try_from(Type::parse(&context, "!emitc.lvalue<i32>").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(LValueType::try_from(Type::parse(&context, "!emitc.ptr<i32>").unwrap()).is_err());
    }
}
