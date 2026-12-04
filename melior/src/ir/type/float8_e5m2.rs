use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E5m2Type,
    is_float8e5m2,
    "float8 E5M2",
    mlirFloat8E5M2TypeGetName,
    mlirFloat8E5M2TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float8E5m2Type::name().as_str(), Ok("builtin.f8E5M2"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E5m2Type::try_from(Type::float8_e5m2(&context))
                .unwrap()
                .id(),
            Float8E5m2Type::static_type_id()
        );
        assert_ne!(
            Type::float8_e5m2fnuz(&context).id(),
            Float8E5m2Type::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E5m2Type::try_from(Type::float8_e5m2(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E5m2Type::try_from(Type::float8_e5m2fnuz(&context)).is_err());
    }
}
