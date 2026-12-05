use super::{Attribute, AttributeLike};
use crate::Error;
use mlir_sys::MlirAttribute;

/// A dense resource elements attribute.
#[derive(Clone, Copy, Hash)]
pub struct DenseResourceElementsAttribute<'c> {
    attribute: Attribute<'c>,
}

attribute_traits!(
    DenseResourceElementsAttribute,
    is_dense_resource_elements,
    "dense resource elements"
);

class_functions!(
    DenseResourceElementsAttribute,
    "dense resource elements attribute",
    name = mlirDenseResourceElementsAttrGetName
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            DenseResourceElementsAttribute::name().as_str(),
            Ok("builtin.dense_resource_elements")
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            DenseResourceElementsAttribute::try_from(
                Attribute::parse(&context, "dense_resource<foo> : tensor<4xf16>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_accepts_dense_i32_resource_elements() {
        let context = create_test_context();

        assert!(
            DenseResourceElementsAttribute::try_from(
                Attribute::parse(&context, "dense_resource<foo> : tensor<4xi32>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            DenseResourceElementsAttribute::try_from(
                Attribute::parse(&context, "dense<1> : tensor<4xi32>").unwrap()
            )
            .is_err()
        );
    }
}
