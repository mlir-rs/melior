use crate::{
    Error,
    ir::{Attribute, AttributeLike},
};
use mlir_sys::MlirAttribute;

dialect_attribute!(
    /// An EmitC opaque attribute.
    OpaqueAttribute,
    mlirAttributeIsAEmitCOpaque,
    "EmitC opaque",
    name = mlirEmitCOpaqueAttrGetName,
    type_id = mlirEmitCOpaqueAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(OpaqueAttribute::name().as_str(), Ok("emitc.opaque"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            Attribute::parse(&context, "#emitc.opaque<\"foo\">")
                .unwrap()
                .type_id(),
            OpaqueAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "\"foo\"").unwrap().type_id(),
            OpaqueAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            OpaqueAttribute::try_from(
                Attribute::parse(&context, "#emitc.opaque<\"foo\">").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(OpaqueAttribute::try_from(Attribute::parse(&context, "\"foo\"").unwrap()).is_err());
    }
}
