use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A PDL value type.
    ValueType,
    // spell-checker: disable-next-line
    mlirTypeIsAPDLValueType,
    "PDL value",
    mlirPDLValueTypeGetName,
    mlirPDLValueTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(ValueType::name().as_str(), Ok("pdl.value"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            ValueType::try_from(Type::parse(&context, "!pdl.value").unwrap())
                .unwrap()
                .id(),
            ValueType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!pdl.range<value>").unwrap().id(),
            ValueType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(ValueType::try_from(Type::parse(&context, "!pdl.value").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(ValueType::try_from(Type::parse(&context, "!pdl.range<value>").unwrap()).is_err());
    }
}
