use super::{Attribute, AttributeLike};
use crate::Error;
use mlir_sys::MlirAttribute;

/// A sparse elements attribute.
#[derive(Clone, Copy, Hash)]
pub struct SparseElementsAttribute<'c> {
    attribute: Attribute<'c>,
}

attribute_traits!(
    SparseElementsAttribute,
    is_sparse_elements,
    "sparse elements"
);

class_functions!(
    SparseElementsAttribute,
    "sparse elements attribute",
    type_id = mlirSparseElementsAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "sparse<[[0]], [1]> : tensor<4xi32>")
                .unwrap()
                .type_id(),
            SparseElementsAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "dense<1> : tensor<4xi32>")
                .unwrap()
                .type_id(),
            SparseElementsAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            SparseElementsAttribute::try_from(
                Attribute::parse(&context, "sparse<[[0]], [1]> : tensor<4xi32>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            SparseElementsAttribute::try_from(
                Attribute::parse(&context, "dense<1> : tensor<4xi32>").unwrap()
            )
            .is_err()
        );
    }
}
