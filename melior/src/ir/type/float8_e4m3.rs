use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E4m3Type,
    is_float8e4m3,
    "float8 E4M3",
    mlirFloat8E4M3TypeGetName,
    mlirFloat8E4M3TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float8E4m3Type::name().as_str(), Ok("builtin.f8E4M3"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E4m3Type::try_from(Type::float8_e4m3(&context))
                .unwrap()
                .id(),
            Float8E4m3Type::static_type_id()
        );
        assert_ne!(
            Type::float8_e4m3fn(&context).id(),
            Float8E4m3Type::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E4m3Type::try_from(Type::float8_e4m3(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E4m3Type::try_from(Type::float8_e4m3fn(&context)).is_err());
    }
}
