use super::TypeLike;
use crate::{
    Error,
    ir::{Attribute, Location, Type, attribute::AttributeLike},
};
use mlir_sys::{
    MlirType, mlirShapedTypeGetElementType, mlirUnrankedMemRefTypeGet,
    mlirUnrankedMemRefTypeGetChecked, mlirUnrankedMemrefGetMemorySpace,
};

/// An unranked mem-ref type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct UnrankedMemRefType<'c> {
    r#type: Type<'c>,
}

impl<'c> UnrankedMemRefType<'c> {
    /// Creates an unranked mem-ref type.
    pub fn new(r#type: Type<'c>, memory_space: Option<Attribute<'c>>) -> Self {
        unsafe {
            Self::from_raw(mlirUnrankedMemRefTypeGet(
                r#type.to_raw(),
                memory_space.unwrap_or_else(|| Attribute::null()).to_raw(),
            ))
        }
    }

    /// Creates an unranked mem-ref type with diagnostics.
    pub fn checked(
        location: Location<'c>,
        r#type: Type<'c>,
        memory_space: Option<Attribute<'c>>,
    ) -> Option<Self> {
        unsafe {
            Type::from_option_raw(mlirUnrankedMemRefTypeGetChecked(
                location.to_raw(),
                r#type.to_raw(),
                memory_space.unwrap_or_else(|| Attribute::null()).to_raw(),
            ))
        }
        .map(|r#type| Self { r#type })
    }

    /// Returns an element type.
    pub fn element(&self) -> Type<'c> {
        unsafe { Type::from_raw(mlirShapedTypeGetElementType(self.r#type.to_raw())) }
    }

    /// Returns a memory space.
    pub fn memory_space(&self) -> Option<Attribute<'c>> {
        unsafe {
            Attribute::from_option_raw(mlirUnrankedMemrefGetMemorySpace(self.r#type.to_raw()))
        }
    }
}

type_traits!(UnrankedMemRefType, is_unranked_mem_ref, "unranked mem ref");

class_functions!(
    UnrankedMemRefType,
    "unranked mem-ref type",
    name = mlirUnrankedMemRefTypeGetName,
    type_id = mlirUnrankedMemRefTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context,
        ir::{
            attribute::IntegerAttribute,
            r#type::{IntegerType, MemRefType},
        },
    };

    #[test]
    fn new() {
        let context = Context::new();

        assert_eq!(
            Type::from(UnrankedMemRefType::new(Type::float32(&context), None)),
            Type::parse(&context, "memref<*xf32>").unwrap()
        );
    }

    #[test]
    fn new_with_memory_space() {
        let context = Context::new();

        assert_eq!(
            Type::from(UnrankedMemRefType::new(
                Type::float32(&context),
                Some(IntegerAttribute::new(IntegerType::new(&context, 64).into(), 1).into()),
            )),
            Type::parse(&context, "memref<*xf32, 1>").unwrap()
        );
    }

    #[test]
    fn checked() {
        let context = Context::new();

        assert_eq!(
            UnrankedMemRefType::checked(
                Location::unknown(&context),
                Type::float32(&context),
                Some(IntegerAttribute::new(IntegerType::new(&context, 64).into(), 1).into()),
            )
            .map(Type::from),
            Type::parse(&context, "memref<*xf32, 1>")
        );
    }

    #[test]
    fn checked_with_zero_memory_space() {
        let context = Context::new();

        assert_eq!(
            UnrankedMemRefType::checked(
                Location::unknown(&context),
                Type::float32(&context),
                Some(IntegerAttribute::new(IntegerType::new(&context, 64).into(), 0).into()),
            )
            .unwrap()
            .memory_space(),
            None
        );
    }

    #[test]
    fn fail_to_create_checked_with_invalid_element() {
        let context = Context::new();

        assert_eq!(
            UnrankedMemRefType::checked(Location::unknown(&context), Type::none(&context), None)
                .map(Type::from),
            None
        );
    }

    #[test]
    fn fail_to_create_checked_with_invalid_memory_space() {
        let context = Context::new();

        assert_eq!(
            UnrankedMemRefType::checked(
                Location::unknown(&context),
                Type::float32(&context),
                Some(Attribute::unit(&context)),
            )
            .map(Type::from),
            None
        );
    }

    #[test]
    fn element() {
        let context = Context::new();
        let r#type = Type::float32(&context);

        assert_eq!(UnrankedMemRefType::new(r#type, None).element(), r#type);
    }

    #[test]
    fn memory_space() {
        let context = Context::new();
        let memory_space = IntegerAttribute::new(IntegerType::new(&context, 64).into(), 1).into();

        assert_eq!(
            UnrankedMemRefType::new(Type::float32(&context), Some(memory_space)).memory_space(),
            Some(memory_space)
        );
    }

    #[test]
    fn default_memory_space() {
        let context = Context::new();
        let r#type = Type::float32(&context);

        assert_eq!(UnrankedMemRefType::new(r#type, None).memory_space(), None);
        assert_eq!(
            UnrankedMemRefType::new(
                r#type,
                Some(IntegerAttribute::new(IntegerType::new(&context, 64).into(), 0).into()),
            )
            .memory_space(),
            None
        );
    }

    #[test]
    fn name() {
        assert_eq!(
            UnrankedMemRefType::name().as_str(),
            Ok("builtin.unranked_memref")
        );
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();

        assert_eq!(
            UnrankedMemRefType::new(Type::float32(&context), None).id(),
            UnrankedMemRefType::static_type_id()
        );
        assert_ne!(
            Type::index(&context).id(),
            UnrankedMemRefType::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();

        assert!(
            UnrankedMemRefType::try_from(Type::parse(&context, "memref<*xf32>").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(
            UnrankedMemRefType::try_from(Type::from(MemRefType::new(
                Type::float32(&context),
                &[2],
                None,
                None
            )))
            .is_err()
        );
    }
}
