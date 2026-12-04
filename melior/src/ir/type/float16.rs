use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float16Type,
    is_f16,
    "float16",
    mlirF16TypeGetName,
    mlirFloat16TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float16Type::name().as_str(), Ok("builtin.f16"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float16Type::try_from(Type::float16(&context)).unwrap().id(),
            Float16Type::static_type_id()
        );
        assert_ne!(Type::bfloat16(&context).id(), Float16Type::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float16Type::try_from(Type::float16(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float16Type::try_from(Type::bfloat16(&context)).is_err());
    }
}
