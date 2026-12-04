use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A uniform quantized per-axis type.
    UniformQuantizedPerAxisType,
    mlirTypeIsAUniformQuantizedPerAxisType,
    "uniform quantized per-axis",
    mlirUniformQuantizedPerAxisTypeGetName,
    mlirUniformQuantizedPerAxisTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            UniformQuantizedPerAxisType::name().as_str(),
            Ok("quant.uniform_per_axis")
        );
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            UniformQuantizedPerAxisType::try_from(
                Type::parse(&context, "!quant.uniform<i8:f32:0, {1.0, 2.0}>").unwrap()
            )
            .unwrap()
            .id(),
            UniformQuantizedPerAxisType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!quant.uniform<i8:f32, 1.0>")
                .unwrap()
                .id(),
            UniformQuantizedPerAxisType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            UniformQuantizedPerAxisType::try_from(
                Type::parse(&context, "!quant.uniform<i8:f32:0, {1.0, 2.0}>").unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            UniformQuantizedPerAxisType::try_from(
                Type::parse(&context, "!quant.uniform<i8:f32, 1.0>").unwrap()
            )
            .is_err()
        );
    }
}
