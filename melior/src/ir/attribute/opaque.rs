use super::{Attribute, AttributeLike};
use crate::Error;
use mlir_sys::MlirAttribute;

/// An opaque attribute.
#[derive(Clone, Copy, Hash)]
pub struct OpaqueAttribute<'c> {
    attribute: Attribute<'c>,
}

attribute_traits!(OpaqueAttribute, is_opaque, "opaque");

class_functions!(
    OpaqueAttribute,
    "opaque attribute",
    name = mlirOpaqueAttrGetName,
    type_id = mlirOpaqueAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(OpaqueAttribute::name().as_str(), Ok("builtin.opaque"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Attribute::parse(&context, "#foo<\"bar\">")
                .unwrap()
                .type_id(),
            OpaqueAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "\"bar\"").unwrap().type_id(),
            OpaqueAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert!(
            OpaqueAttribute::try_from(Attribute::parse(&context, "#foo<\"bar\">").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(OpaqueAttribute::try_from(Attribute::parse(&context, "\"bar\"").unwrap()).is_err());
    }
}
