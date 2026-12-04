use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An SMT bool type.
    BoolType,
    mlirSMTTypeIsABool,
    "SMT bool",
    mlirSMTBoolTypeGetName,
    mlirSMTBoolTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(BoolType::name().as_str(), Ok("smt.bool"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            BoolType::try_from(Type::parse(&context, "!smt.bool").unwrap())
                .unwrap()
                .id(),
            BoolType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!smt.bv<1>").unwrap().id(),
            BoolType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(BoolType::try_from(Type::parse(&context, "!smt.bool").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(BoolType::try_from(Type::parse(&context, "!smt.bv<1>").unwrap()).is_err());
    }
}
