use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An LLVM function type.
    FunctionType,
    // spell-checker: disable-next-line
    mlirTypeIsALLVMFunctionType,
    "LLVM function",
    mlirLLVMFunctionTypeGetName,
    mlirLLVMFunctionTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(FunctionType::name().as_str(), Ok("llvm.func"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            FunctionType::try_from(Type::parse(&context, "!llvm.func<i8 (i32)>").unwrap())
                .unwrap()
                .id(),
            FunctionType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!llvm.ptr").unwrap().id(),
            FunctionType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            FunctionType::try_from(Type::parse(&context, "!llvm.func<i8 (i32)>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(FunctionType::try_from(Type::parse(&context, "!llvm.ptr").unwrap()).is_err());
    }
}
