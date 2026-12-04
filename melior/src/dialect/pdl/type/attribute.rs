use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A PDL attribute type.
    AttributeType,
    // spell-checker: disable-next-line
    mlirTypeIsAPDLAttributeType,
    "PDL attribute",
    mlirPDLAttributeTypeGetName,
    mlirPDLAttributeTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(AttributeType::name().as_str(), Ok("pdl.attribute"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            AttributeType::try_from(Type::parse(&context, "!pdl.attribute").unwrap())
                .unwrap()
                .id(),
            AttributeType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!pdl.value").unwrap().id(),
            AttributeType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(AttributeType::try_from(Type::parse(&context, "!pdl.attribute").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(AttributeType::try_from(Type::parse(&context, "!pdl.value").unwrap()).is_err());
    }
}
