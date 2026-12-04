use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An EmitC array type.
    ArrayType,
    mlirTypeIsAEmitCArrayType,
    "EmitC array",
    mlirEmitCArrayTypeGetName,
    mlirEmitCArrayTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(ArrayType::name().as_str(), Ok("emitc.array"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            ArrayType::try_from(Type::parse(&context, "!emitc.array<2xi32>").unwrap())
                .unwrap()
                .id(),
            ArrayType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!emitc.ptr<i32>").unwrap().id(),
            ArrayType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(ArrayType::try_from(Type::parse(&context, "!emitc.array<2xi32>").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(ArrayType::try_from(Type::parse(&context, "!emitc.ptr<i32>").unwrap()).is_err());
    }
}
