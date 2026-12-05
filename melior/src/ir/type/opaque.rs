use super::TypeLike;
use crate::{Context, Error, StringRef, ir::Type};
use core::str::Utf8Error;
use mlir_sys::{
    MlirType, mlirOpaqueTypeGet, mlirOpaqueTypeGetData, mlirOpaqueTypeGetDialectNamespace,
};

/// An opaque type.
#[derive(Clone, Copy, Debug, Hash)]
pub struct OpaqueType<'c> {
    r#type: Type<'c>,
}

impl<'c> OpaqueType<'c> {
    /// Creates an opaque type.
    ///
    /// Its context must allow unregistered dialects. Its data is printed as it
    /// is and must be a well-formed body of a dialect type.
    pub fn new(context: &'c Context, dialect_namespace: &str, data: &str) -> Result<Self, Error> {
        if !(dialect_namespace
            .starts_with(|character: char| character.is_ascii_alphabetic() || character == '_')
            && dialect_namespace.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '_' | '$')
            }))
        {
            Err(Error::DialectNamespaceExpected(dialect_namespace.into()))
        } else if !context.allow_unregistered_dialects() {
            Err(Error::UnregisteredDialectsNotAllowed)
        } else {
            Ok(unsafe {
                Self::from_raw(mlirOpaqueTypeGet(
                    context.to_raw(),
                    StringRef::new(dialect_namespace).to_raw(),
                    StringRef::new(data).to_raw(),
                ))
            })
        }
    }

    /// Returns a dialect namespace.
    pub fn dialect_namespace(&self) -> Result<&'c str, Utf8Error> {
        unsafe { StringRef::from_raw(mlirOpaqueTypeGetDialectNamespace(self.to_raw())) }.as_str()
    }

    /// Returns data.
    pub fn data(&self) -> Result<&'c str, Utf8Error> {
        unsafe { StringRef::from_raw(mlirOpaqueTypeGetData(self.to_raw())) }.as_str()
    }
}

type_traits!(OpaqueType, is_opaque, "opaque");

class_functions!(
    OpaqueType,
    "opaque type",
    name = mlirOpaqueTypeGetName,
    type_id = mlirOpaqueTypeGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Type::from(OpaqueType::new(&context, "foo", "bar").unwrap()),
            Type::parse(&context, "!foo.bar").unwrap()
        );
    }

    #[test]
    fn new_with_non_identifier_data() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Type::from(OpaqueType::new(&context, "foo", "bar baz").unwrap()),
            Type::parse(&context, "!foo<bar baz>").unwrap()
        );
    }

    #[test]
    fn new_with_special_characters_in_namespace() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueType::new(&context, "_foo$1", "bar")
                .unwrap()
                .dialect_namespace(),
            Ok("_foo$1")
        );
    }

    #[test]
    fn fail_to_create_with_invalid_namespace() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        for namespace in ["", "1foo", "$foo", "foo.bar", "foo-bar", "föo", r"foo\bar"] {
            assert_eq!(
                OpaqueType::new(&context, namespace, "bar").unwrap_err(),
                Error::DialectNamespaceExpected(namespace.into())
            );
        }
    }

    #[test]
    fn fail_to_create_without_unregistered_dialects() {
        let context = Context::new();

        assert_eq!(
            OpaqueType::new(&context, "foo", "bar").unwrap_err(),
            Error::UnregisteredDialectsNotAllowed
        );
    }

    #[test]
    fn dialect_namespace() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueType::new(&context, "foo", "bar")
                .unwrap()
                .dialect_namespace(),
            Ok("foo")
        );
    }

    #[test]
    fn data() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueType::new(&context, "foo", "bar").unwrap().data(),
            Ok("bar")
        );
    }

    #[test]
    fn empty_data() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(OpaqueType::new(&context, "foo", "").unwrap().data(), Ok(""));
    }

    #[test]
    fn fail_to_get_non_utf8_data() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);
        let r#type = unsafe {
            OpaqueType::from_raw(mlirOpaqueTypeGet(
                context.to_raw(),
                StringRef::new("foo").to_raw(),
                StringRef::from_c_str(c"\xFF").to_raw(),
            ))
        };

        assert!(r#type.data().is_err());
    }

    #[test]
    fn name() {
        assert_eq!(OpaqueType::name().as_str(), Ok("builtin.opaque"));
    }

    #[test]
    fn static_type_id() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueType::new(&context, "foo", "bar").unwrap().id(),
            OpaqueType::static_type_id()
        );
        assert_ne!(Type::index(&context).id(), OpaqueType::static_type_id());
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = Context::new();
        context.set_allow_unregistered_dialects(true);

        assert!(OpaqueType::try_from(Type::parse(&context, "!foo.bar").unwrap()).is_ok());
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = Context::new();

        assert!(OpaqueType::try_from(Type::float32(&context)).is_err());
    }
}
