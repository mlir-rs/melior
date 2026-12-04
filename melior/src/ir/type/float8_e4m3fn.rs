use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E4m3fnType,
    is_float8e4m3fn,
    "float8 E4M3FN",
    mlirFloat8E4M3FNTypeGetName,
    mlirFloat8E4M3FNTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float8E4m3fnType::name().as_str(), Ok("builtin.f8E4M3FN"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E4m3fnType::try_from(Type::float8_e4m3fn(&context))
                .unwrap()
                .id(),
            Float8E4m3fnType::static_type_id()
        );
        assert_ne!(
            Type::float8_e4m3(&context).id(),
            Float8E4m3fnType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E4m3fnType::try_from(Type::float8_e4m3fn(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E4m3fnType::try_from(Type::float8_e4m3(&context)).is_err());
    }
}
