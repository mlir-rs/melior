use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An SMT int type.
    IntType,
    mlirSMTTypeIsAInt,
    "SMT int",
    mlirSMTIntTypeGetName,
    mlirSMTIntTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(IntType::name().as_str(), Ok("smt.int"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            IntType::try_from(Type::parse(&context, "!smt.int").unwrap())
                .unwrap()
                .id(),
            IntType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!smt.bool").unwrap().id(),
            IntType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(IntType::try_from(Type::parse(&context, "!smt.int").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(IntType::try_from(Type::parse(&context, "!smt.bool").unwrap()).is_err());
    }
}
