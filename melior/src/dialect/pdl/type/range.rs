use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A PDL range type.
    RangeType,
    // spell-checker: disable-next-line
    mlirTypeIsAPDLRangeType,
    "PDL range",
    mlirPDLRangeTypeGetName,
    mlirPDLRangeTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(RangeType::name().as_str(), Ok("pdl.range"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            RangeType::try_from(Type::parse(&context, "!pdl.range<value>").unwrap())
                .unwrap()
                .id(),
            RangeType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!pdl.value").unwrap().id(),
            RangeType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(RangeType::try_from(Type::parse(&context, "!pdl.range<value>").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(RangeType::try_from(Type::parse(&context, "!pdl.value").unwrap()).is_err());
    }
}
