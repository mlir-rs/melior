use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

float_type!(
    Float8E4m3b11fnuzType,
    is_float8e4m3_b_11_fnuz,
    "float8 E4M3B11FNUZ",
    mlirFloat8E4M3B11FNUZTypeGetName,
    mlirFloat8E4M3B11FNUZTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(
            Float8E4m3b11fnuzType::name().as_str(),
            Ok("builtin.f8E4M3B11FNUZ")
        );
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            Float8E4m3b11fnuzType::try_from(Type::float8_e4m3b11fnuz(&context))
                .unwrap()
                .id(),
            Float8E4m3b11fnuzType::static_type_id()
        );
        assert_ne!(
            Type::float8_e4m3fnuz(&context).id(),
            Float8E4m3b11fnuzType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(Float8E4m3b11fnuzType::try_from(Type::float8_e4m3b11fnuz(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(Float8E4m3b11fnuzType::try_from(Type::float8_e4m3fnuz(&context)).is_err());
    }
}
