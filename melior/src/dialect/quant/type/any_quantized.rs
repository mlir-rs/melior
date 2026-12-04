use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An any quantized type.
    AnyQuantizedType,
    mlirTypeIsAAnyQuantizedType,
    "any quantized",
    mlirAnyQuantizedTypeGetName,
    mlirAnyQuantizedTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(AnyQuantizedType::name().as_str(), Ok("quant.any"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            AnyQuantizedType::try_from(Type::parse(&context, "!quant.any<i8:f32>").unwrap())
                .unwrap()
                .id(),
            AnyQuantizedType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!quant.uniform<i8:f32, 1.0>")
                .unwrap()
                .id(),
            AnyQuantizedType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            AnyQuantizedType::try_from(Type::parse(&context, "!quant.any<i8:f32>").unwrap())
                .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            AnyQuantizedType::try_from(
                Type::parse(&context, "!quant.uniform<i8:f32, 1.0>").unwrap()
            )
            .is_err()
        );
    }
}
