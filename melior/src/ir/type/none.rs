use super::TypeLike;
use crate::{Error, ir::Type};
use mlir_sys::MlirType;

/// A none type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct NoneType<'c> {
    r#type: Type<'c>,
}

type_traits!(NoneType, is_none, "none");

class_functions!(
    NoneType,
    "none type",
    mlirNoneTypeGetName,
    mlirNoneTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    #[test]
    fn name() {
        assert_eq!(NoneType::name().as_str(), Ok("builtin.none"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            NoneType::try_from(Type::none(&context)).unwrap().id(),
            NoneType::static_type_id()
        );
        assert_ne!(Type::index(&context).id(), NoneType::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(NoneType::try_from(Type::none(&context)).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(NoneType::try_from(Type::index(&context)).is_err());
    }
}
