use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An EmitC `ssize_t` type.
    SignedSizeTType,
    mlirTypeIsAEmitCSignedSizeTType,
    "EmitC ssize_t",
    mlirEmitCSignedSizeTTypeGetName,
    mlirEmitCSignedSizeTTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(SignedSizeTType::name().as_str(), Ok("emitc.ssize_t"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            SignedSizeTType::try_from(Type::parse(&context, "!emitc.ssize_t").unwrap())
                .unwrap()
                .id(),
            SignedSizeTType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!emitc.size_t").unwrap().id(),
            SignedSizeTType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            SignedSizeTType::try_from(Type::parse(&context, "!emitc.ssize_t").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            SignedSizeTType::try_from(Type::parse(&context, "!emitc.size_t").unwrap()).is_err()
        );
    }
}
