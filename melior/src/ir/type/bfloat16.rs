use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Bfloat16Type,
    is_bf16,
    "bfloat16",
    mlirBF16TypeGetName,
    mlirBFloat16TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Bfloat16Type::name().as_str(), Ok("builtin.bf16"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Bfloat16Type::try_from(Type::bfloat16(&context))
                .unwrap()
                .id(),
            Bfloat16Type::static_type_id()
        );
        assert_ne!(Type::float16(&context).id(), Bfloat16Type::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Bfloat16Type::try_from(Type::bfloat16(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Bfloat16Type::try_from(Type::float16(&context)).is_err());
    }
}
