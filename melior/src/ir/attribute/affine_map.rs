use super::{Attribute, AttributeLike};
use crate::{Error, ir::AffineMap};
use mlir_sys::{MlirAttribute, mlirAffineMapAttrGet, mlirAffineMapAttrGetValue};

/// An affine map attribute.
#[derive(Clone, Copy, Hash)]
pub struct AffineMapAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> AffineMapAttribute<'c> {
    /// Creates an affine map attribute.
    pub fn new(map: AffineMap<'c>) -> Self {
        unsafe { Self::from_raw(mlirAffineMapAttrGet(map.to_raw())) }
    }

    /// Returns an affine map value.
    pub fn value(&self) -> AffineMap<'c> {
        unsafe { AffineMap::from_raw(mlirAffineMapAttrGetValue(self.to_raw())) }
    }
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
    use pretty_assertions::{assert_eq, assert_ne};

    #[test]
    fn new() {
        let context = create_test_context();

        assert_eq!(
            Attribute::from(AffineMapAttribute::new(AffineMap::multi_dim_identity(
                &context, 1
            ))),
            Attribute::parse(&context, "affine_map<(d0) -> (d0)>").unwrap()
        );
    }

    #[test]
    fn value() {
        let context = create_test_context();
        let map = AffineMap::multi_dim_identity(&context, 2);

        assert_eq!(AffineMapAttribute::new(map).value(), map);
    }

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
