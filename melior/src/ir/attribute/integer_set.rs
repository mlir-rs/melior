use super::{Attribute, AttributeLike};
use crate::Error;
use mlir_sys::MlirAttribute;

/// An integer set attribute.
#[derive(Clone, Copy, Hash)]
pub struct IntegerSetAttribute<'c> {
    attribute: Attribute<'c>,
}

attribute_traits!(IntegerSetAttribute, is_integer_set, "integer set");

class_functions!(
    IntegerSetAttribute,
    "integer set attribute",
    name = mlirIntegerSetAttrGetName,
    type_id = mlirIntegerSetAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            IntegerSetAttribute::name().as_str(),
            Ok("builtin.integer_set")
        );
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "affine_set<(d0) : (d0 >= 0)>")
                .unwrap()
                .type_id(),
            IntegerSetAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "affine_map<(d0) -> (d0)>")
                .unwrap()
                .type_id(),
            IntegerSetAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            IntegerSetAttribute::try_from(
                Attribute::parse(&context, "affine_set<(d0) : (d0 >= 0)>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            IntegerSetAttribute::try_from(
                Attribute::parse(&context, "affine_map<(d0) -> (d0)>").unwrap()
            )
            .is_err()
        );
    }
}
