use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An LLVM array type.
    ArrayType,
    // spell-checker: disable-next-line
    mlirTypeIsALLVMArrayType,
    "LLVM array",
    mlirLLVMArrayTypeGetName,
    mlirLLVMArrayTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(ArrayType::name().as_str(), Ok("llvm.array"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            ArrayType::try_from(Type::parse(&context, "!llvm.array<4 x i32>").unwrap())
                .unwrap()
                .id(),
            ArrayType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!llvm.struct<(i32)>").unwrap().id(),
            ArrayType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            ArrayType::try_from(Type::parse(&context, "!llvm.array<4 x i32>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            ArrayType::try_from(Type::parse(&context, "!llvm.struct<(i32)>").unwrap()).is_err()
        );
    }
}
