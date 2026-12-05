use crate::{
    Error,
    ir::{Attribute, AttributeLike},
};
use mlir_sys::MlirAttribute;

dialect_attribute!(
    /// A sparse tensor encoding attribute.
    EncodingAttribute,
    mlirAttributeIsASparseTensorEncodingAttr,
    "sparse tensor encoding",
    name = mlirSparseTensorEncodingAttrGetName
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            EncodingAttribute::name().as_str(),
            Ok("sparse_tensor.encoding")
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            EncodingAttribute::try_from(
                Attribute::parse(
                    &context,
                    "#sparse_tensor.encoding<{map = (d0) -> (d0 : compressed)}>"
                )
                .unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            EncodingAttribute::try_from(
                Attribute::parse(&context, "#sparse_tensor<slice(0, 4, 1)>").unwrap()
            )
            .is_err()
        );
    }
}
