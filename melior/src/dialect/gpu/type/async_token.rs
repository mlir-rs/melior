use crate::{
    Error,
    ir::{Type, TypeLike},
};
use mlir_sys::MlirType;

dialect_type!(
    /// A GPU async token type.
    AsyncTokenType,
    // spell-checker: disable-next-line
    mlirTypeIsAGPUAsyncTokenType,
    "GPU async token",
    name = mlirGPUAsyncTokenTypeGetName
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;

    #[test]
    fn name() {
        assert_eq!(AsyncTokenType::name().as_str(), Ok("gpu.async_token"));
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();

        assert!(
            AsyncTokenType::try_from(Type::parse(&context, "!gpu.async.token").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(
            AsyncTokenType::try_from(Type::parse(&context, "!nvgpu.device.async.token").unwrap())
                .is_err()
        );
    }
}
