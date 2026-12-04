use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

/// An index type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct IndexType<'c> {
    r#type: Type<'c>,
}

type_traits!(IndexType, is_index, "index");

class_functions!(
    IndexType,
    "index type",
    mlirIndexTypeGetName,
    mlirIndexTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Context, ir::r#type::IntegerType};

    #[test]
    fn name() {
        assert_eq!(IndexType::name().as_str(), Ok("builtin.index"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            IndexType::try_from(Type::index(&context)).unwrap().id(),
            IndexType::static_type_id()
        );
        assert_ne!(
            IntegerType::new(&context, 64).id(),
            IndexType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(IndexType::try_from(Type::index(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(IndexType::try_from(Type::from(IntegerType::new(&context, 64))).is_err());
    }
}
