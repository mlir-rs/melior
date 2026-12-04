use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E5m2fnuzType,
    is_float8e5m2fnuz,
    "float8 E5M2FNUZ",
    mlirFloat8E5M2FNUZTypeGetName,
    mlirFloat8E5M2FNUZTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(
            Float8E5m2fnuzType::name().as_str(),
            Ok("builtin.f8E5M2FNUZ")
        );
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E5m2fnuzType::try_from(Type::float8_e5m2fnuz(&context))
                .unwrap()
                .id(),
            Float8E5m2fnuzType::static_type_id()
        );
        assert_ne!(
            Type::float8_e5m2(&context).id(),
            Float8E5m2fnuzType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E5m2fnuzType::try_from(Type::float8_e5m2fnuz(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E5m2fnuzType::try_from(Type::float8_e5m2(&context)).is_err());
    }
}
