use crate::{
    Error,
    ir::{Attribute, AttributeLike},
};
use mlir_sys::MlirAttribute;

dialect_attribute!(
    /// An LLVM metadata constant attribute.
    MdConstantAttribute,
    mlirLLVMAttrIsAMDConstantAttr,
    "LLVM metadata constant",
    // spell-checker: disable-next-line
    type_id = mlirLLVMMDConstantAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "#llvm.md_const<1 : i32>")
                .unwrap()
                .type_id(),
            MdConstantAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "#llvm.md_string<\"foo\">")
                .unwrap()
                .type_id(),
            MdConstantAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            MdConstantAttribute::try_from(
                Attribute::parse(&context, "#llvm.md_const<1 : i32>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            MdConstantAttribute::try_from(
                Attribute::parse(&context, "#llvm.md_string<\"foo\">").unwrap()
            )
            .is_err()
        );
    }
}
