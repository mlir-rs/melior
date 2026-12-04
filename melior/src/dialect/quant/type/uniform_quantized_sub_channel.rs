use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A uniform quantized sub-channel type.
    UniformQuantizedSubChannelType,
    mlirTypeIsAUniformQuantizedSubChannelType,
    "uniform quantized sub-channel",
    mlirUniformQuantizedSubChannelTypeGetName,
    mlirUniformQuantizedSubChannelTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            UniformQuantizedSubChannelType::name().as_str(),
            Ok("quant.uniform_sub_channel")
        );
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();

        assert_eq!(
            UniformQuantizedSubChannelType::try_from(
                Type::parse(
                    &context,
                    "!quant.uniform<i8:f32:{0:1, 1:2}, {{2.0:10, 3.0:20}, {4.0:30, 5.0:40}}>"
                )
                .unwrap()
            )
            .unwrap()
            .id(),
            UniformQuantizedSubChannelType::static_type_id()
        );
        assert_ne!(
            Type::parse(&context, "!quant.uniform<i8:f32:0, {1.0, 2.0}>")
                .unwrap()
                .id(),
            UniformQuantizedSubChannelType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            UniformQuantizedSubChannelType::try_from(
                Type::parse(
                    &context,
                    "!quant.uniform<i8:f32:{0:1, 1:2}, {{2.0:10, 3.0:20}, {4.0:30, 5.0:40}}>"
                )
                .unwrap()
            )
            .is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            UniformQuantizedSubChannelType::try_from(
                Type::parse(&context, "!quant.uniform<i8:f32:0, {1.0, 2.0}>").unwrap()
            )
            .is_err()
        );
    }
}
