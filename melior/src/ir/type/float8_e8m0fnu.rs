use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E8m0fnuType,
    is_float8e8m0fnu,
    "float8 E8M0FNU",
    mlirFloat8E8M0FNUTypeGetName,
    mlirFloat8E8M0FNUTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float8E8m0fnuType::name().as_str(), Ok("builtin.f8E8M0FNU"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E8m0fnuType::try_from(Type::float8_e8m0fnu(&context))
                .unwrap()
                .id(),
            Float8E8m0fnuType::static_type_id()
        );
        assert_ne!(
            Type::float8_e5m2(&context).id(),
            Float8E8m0fnuType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E8m0fnuType::try_from(Type::float8_e8m0fnu(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E8m0fnuType::try_from(Type::float8_e5m2(&context)).is_err());
    }
}
