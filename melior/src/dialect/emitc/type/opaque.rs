use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An EmitC opaque type.
    OpaqueType,
    mlirTypeIsAEmitCOpaqueType,
    "EmitC opaque",
    mlirEmitCOpaqueTypeGetName,
    mlirEmitCOpaqueTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(OpaqueType::name().as_str(), Ok("emitc.opaque"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            OpaqueType::try_from(Type::parse(&context, "!emitc.opaque<\"char\">").unwrap())
                .unwrap()
                .id(),
            OpaqueType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!emitc.ptr<i32>").unwrap().id(),
            OpaqueType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            OpaqueType::try_from(Type::parse(&context, "!emitc.opaque<\"char\">").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(OpaqueType::try_from(Type::parse(&context, "!emitc.ptr<i32>").unwrap()).is_err());
    }
}
