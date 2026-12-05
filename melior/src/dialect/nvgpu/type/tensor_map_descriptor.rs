use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// An NVGPU tensor map descriptor type.
    TensorMapDescriptorType,
    // spell-checker: disable-next-line
    mlirTypeIsANVGPUTensorMapDescriptorType,
    "NVGPU tensor map descriptor",
    name = mlirNVGPUTensorMapDescriptorTypeGetName
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(
            TensorMapDescriptorType::name().as_str(),
            // spell-checker: disable-next-line
            Ok("nvgpu.tensormap.descriptor")
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            TensorMapDescriptorType::try_from(
                Type::parse(
                    &context,
                    // spell-checker: disable-next-line
                    "!nvgpu.tensormap.descriptor<tensor = memref<128xf16, 3>, swizzle = none, \
                    l2promo = none, oob = zero, interleave = none>"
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
            TensorMapDescriptorType::try_from(
                // spell-checker: disable-next-line
                Type::parse(&context, "!nvgpu.mbarrier.token").unwrap()
            )
            .is_err()
        );
    }
}
