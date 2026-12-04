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
    mlirUnitAttrGetName,
    mlirUnitAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, ir::attribute::BoolAttribute};

    #[test]
    fn name() {
        assert_eq!(UnitAttribute::name().as_str(), Ok("builtin.unit"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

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
        let context = Context::new();

        assert!(UnitAttribute::try_from(Attribute::unit(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(
            UnitAttribute::try_from(Attribute::from(BoolAttribute::new(&context, true))).is_err()
        );
    }
}
