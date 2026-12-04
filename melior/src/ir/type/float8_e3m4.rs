use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E3m4Type,
    is_float8e3m4,
    "float8 E3M4",
    mlirFloat8E3M4TypeGetName,
    mlirFloat8E3M4TypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(Float8E3m4Type::name().as_str(), Ok("builtin.f8E3M4"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E3m4Type::try_from(Type::float8_e3m4(&context))
                .unwrap()
                .id(),
            Float8E3m4Type::static_type_id()
        );
        assert_ne!(
            Type::float8_e4m3(&context).id(),
            Float8E3m4Type::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E3m4Type::try_from(Type::float8_e3m4(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E3m4Type::try_from(Type::float8_e4m3(&context)).is_err());
    }
}
