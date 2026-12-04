use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An SMT bit vector type.
    BitVectorType,
    mlirSMTTypeIsABitVector,
    "SMT bit vector",
    mlirSMTBitVectorTypeGetName,
    mlirSMTBitVectorTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(BitVectorType::name().as_str(), Ok("smt.bv"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            BitVectorType::try_from(Type::parse(&context, "!smt.bv<32>").unwrap())
                .unwrap()
                .id(),
            BitVectorType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!smt.int").unwrap().id(),
            BitVectorType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(BitVectorType::try_from(Type::parse(&context, "!smt.bv<32>").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(BitVectorType::try_from(Type::parse(&context, "!smt.int").unwrap()).is_err());
    }
}
