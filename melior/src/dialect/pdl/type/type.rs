use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A PDL type type.
    TypeType,
    // spell-checker: disable-next-line
    mlirTypeIsAPDLTypeType,
    "PDL type",
    mlirPDLTypeTypeGetName,
    mlirPDLTypeTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(TypeType::name().as_str(), Ok("pdl.type"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            TypeType::try_from(Type::parse(&context, "!pdl.type").unwrap())
                .unwrap()
                .id(),
            TypeType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!pdl.value").unwrap().id(),
            TypeType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(TypeType::try_from(Type::parse(&context, "!pdl.type").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(TypeType::try_from(Type::parse(&context, "!pdl.value").unwrap()).is_err());
    }
}
