use super::{Attribute, AttributeLike};
use crate::Error;
use mlir_sys::MlirAttribute;

/// A unit attribute.
#[derive(Clone, Copy, Hash)]
pub struct UnitAttribute<'c> {
    attribute: Attribute<'c>,
}

attribute_traits!(UnitAttribute, is_unit, "unit");

class_functions!(
    UnitAttribute,
    "unit attribute",
    name = mlirUnitAttrGetName,
    type_id = mlirUnitAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir::attribute::BoolAttribute, test::create_test_context};

    #[test]
    fn name() {
        assert_eq!(UnitAttribute::name().as_str(), Ok("builtin.unit"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::unit(&context).type_id(),
            UnitAttribute::static_type_id()
        );
        assert_ne!(
            BoolAttribute::new(&context, true).type_id(),
            UnitAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(UnitAttribute::try_from(Attribute::unit(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            UnitAttribute::try_from(Attribute::from(BoolAttribute::new(&context, true))).is_err()
        );
    }
}
