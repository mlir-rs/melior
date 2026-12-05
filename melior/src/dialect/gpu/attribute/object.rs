use crate::{
    Error,
    ir::{Attribute, AttributeLike},
};
use mlir_sys::MlirAttribute;

dialect_attribute!(
    /// A GPU object attribute.
    ObjectAttribute,
    // spell-checker: disable-next-line
    mlirAttributeIsAGPUObjectAttr,
    "GPU object",
    name = mlirGPUObjectAttrGetName
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(ObjectAttribute::name().as_str(), Ok("gpu.object"));
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            ObjectAttribute::try_from(
                Attribute::parse(&context, "#gpu.object<#nvvm.target, \"\">").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            ObjectAttribute::try_from(Attribute::parse(&context, "#gpu.select_object<0>").unwrap())
                .is_err()
        );
    }
}
