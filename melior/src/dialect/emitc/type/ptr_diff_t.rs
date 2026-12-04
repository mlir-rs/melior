use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An EmitC `ptrdiff_t` type.
    PtrDiffTType,
    mlirTypeIsAEmitCPtrDiffTType,
    "EmitC ptrdiff_t",
    mlirEmitCPtrDiffTTypeGetName,
    mlirEmitCPtrDiffTTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(PtrDiffTType::name().as_str(), Ok("emitc.ptrdiff_t"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            PtrDiffTType::try_from(Type::parse(&context, "!emitc.ptrdiff_t").unwrap())
                .unwrap()
                .id(),
            PtrDiffTType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!emitc.ssize_t").unwrap().id(),
            PtrDiffTType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(PtrDiffTType::try_from(Type::parse(&context, "!emitc.ptrdiff_t").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(PtrDiffTType::try_from(Type::parse(&context, "!emitc.ssize_t").unwrap()).is_err());
    }
}
