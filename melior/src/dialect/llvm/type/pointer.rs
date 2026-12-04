use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An LLVM pointer type.
    PointerType,
    // spell-checker: disable-next-line
    mlirTypeIsALLVMPointerType,
    "LLVM pointer",
    mlirLLVMPointerTypeGetName,
    mlirLLVMPointerTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(PointerType::name().as_str(), Ok("llvm.ptr"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            PointerType::try_from(Type::parse(&context, "!llvm.ptr").unwrap())
                .unwrap()
                .id(),
            PointerType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!llvm.array<4 x i32>").unwrap().id(),
            PointerType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(PointerType::try_from(Type::parse(&context, "!llvm.ptr").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            PointerType::try_from(Type::parse(&context, "!llvm.array<4 x i32>").unwrap()).is_err()
        );
    }
}
