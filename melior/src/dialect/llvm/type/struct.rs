use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An LLVM struct type.
    StructType,
    // spell-checker: disable-next-line
    mlirTypeIsALLVMStructType,
    "LLVM struct",
    mlirLLVMStructTypeGetName,
    mlirLLVMStructTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(StructType::name().as_str(), Ok("llvm.struct"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            StructType::try_from(Type::parse(&context, "!llvm.struct<(i32)>").unwrap())
                .unwrap()
                .id(),
            StructType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!llvm.array<4 x i32>").unwrap().id(),
            StructType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            StructType::try_from(Type::parse(&context, "!llvm.struct<(i32)>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            StructType::try_from(Type::parse(&context, "!llvm.array<4 x i32>").unwrap()).is_err()
        );
    }
}
