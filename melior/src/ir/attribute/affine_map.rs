use super::{Attribute, AttributeLike};
use crate::Error;
use mlir_sys::MlirAttribute;

/// An affine map attribute.
#[derive(Clone, Copy, Hash)]
pub struct AffineMapAttribute<'c> {
    attribute: Attribute<'c>,
}

attribute_traits!(AffineMapAttribute, is_affine_map, "affine map");

class_functions!(
    AffineMapAttribute,
    "affine map attribute",
    name = mlirAffineMapAttrGetName,
    type_id = mlirAffineMapAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            AffineMapAttribute::name().as_str(),
            Ok("builtin.affine_map")
        );
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "affine_map<(d0) -> (d0)>")
                .unwrap()
                .type_id(),
            AffineMapAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "affine_set<(d0) : (d0 >= 0)>")
                .unwrap()
                .type_id(),
            AffineMapAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            AffineMapAttribute::try_from(
                Attribute::parse(&context, "affine_map<(d0) -> (d0)>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            AffineMapAttribute::try_from(
                Attribute::parse(&context, "affine_set<(d0) : (d0 >= 0)>").unwrap()
            )
            .is_err()
        );
    }
}
