use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An EmitC `size_t` type.
    SizeTType,
    mlirTypeIsAEmitCSizeTType,
    "EmitC size_t",
    mlirEmitCSizeTTypeGetName,
    mlirEmitCSizeTTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(SizeTType::name().as_str(), Ok("emitc.size_t"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            SizeTType::try_from(Type::parse(&context, "!emitc.size_t").unwrap())
                .unwrap()
                .id(),
            SizeTType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!emitc.ssize_t").unwrap().id(),
            SizeTType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(SizeTType::try_from(Type::parse(&context, "!emitc.size_t").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(SizeTType::try_from(Type::parse(&context, "!emitc.ssize_t").unwrap()).is_err());
    }
}
