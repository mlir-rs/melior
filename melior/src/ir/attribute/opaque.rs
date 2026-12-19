use super::{Attribute, AttributeLike};
use crate::{
    Context, Error, StringRef,
    dialect::Dialect,
    ir::{Type, TypeLike},
};
use core::str::Utf8Error;
use mlir_sys::{
    MlirAttribute, mlirOpaqueAttrGet, mlirOpaqueAttrGetData, mlirOpaqueAttrGetDialectNamespace,
};

/// An opaque attribute.
#[derive(Clone, Copy, Hash)]
pub struct OpaqueAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> OpaqueAttribute<'c> {
    /// Creates an opaque attribute.
    ///
    /// Its context must allow unregistered dialects. Its data is printed as it
    /// is and must be a well-formed body of a dialect attribute.
    pub fn new(
        context: &'c Context,
        dialect_namespace: &str,
        data: &str,
        r#type: Type<'c>,
    ) -> Result<Self, Error> {
        if !Dialect::is_valid_namespace(dialect_namespace) {
            Err(Error::DialectNamespaceExpected(dialect_namespace.into()))
        } else if !context.allow_unregistered_dialects() {
            Err(Error::UnregisteredDialectsNotAllowed)
        } else {
            Ok(unsafe {
                Self::from_raw(mlirOpaqueAttrGet(
                    context.to_raw(),
                    StringRef::new(dialect_namespace).to_raw(),
                    data.len() as isize,
                    data.as_ptr() as *const _,
                    r#type.to_raw(),
                ))
            })
        }
    }

    /// Returns a dialect namespace.
    pub fn dialect_namespace(&self) -> Result<&'c str, Utf8Error> {
        unsafe { StringRef::from_raw(mlirOpaqueAttrGetDialectNamespace(self.to_raw())) }.as_str()
    }

    /// Returns data.
    pub fn data(&self) -> Result<&'c str, Utf8Error> {
        unsafe { StringRef::from_raw(mlirOpaqueAttrGetData(self.to_raw())) }.as_str()
    }
}

attribute_traits!(OpaqueAttribute, is_opaque, "opaque");

class_functions!(
    OpaqueAttribute,
    "opaque attribute",
    name = mlirOpaqueAttrGetName,
    type_id = mlirOpaqueAttrGetTypeID
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test::create_test_context;
    use pretty_assertions::{assert_eq, assert_ne};

    #[test]
    fn new() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Attribute::from(
                OpaqueAttribute::new(&context, "foo", "bar", Type::none(&context)).unwrap()
            ),
            Attribute::parse(&context, "#foo.bar").unwrap()
        );
    }

    #[test]
    fn new_with_non_identifier_data() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Attribute::from(
                OpaqueAttribute::new(&context, "foo", "bar baz", Type::none(&context)).unwrap()
            ),
            Attribute::parse(&context, "#foo<bar baz>").unwrap()
        );
    }

    #[test]
    fn new_with_type() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Attribute::from(
                OpaqueAttribute::new(&context, "foo", "bar", Type::index(&context)).unwrap()
            ),
            Attribute::parse(&context, "#foo.bar : index").unwrap()
        );
    }

    #[test]
    fn new_with_special_characters_in_namespace() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueAttribute::new(&context, "_foo$1", "bar", Type::none(&context))
                .unwrap()
                .dialect_namespace(),
            Ok("_foo$1")
        );
    }

    #[test]
    fn fail_to_create_with_invalid_namespace() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        for namespace in ["", "1foo", "$foo", "foo.bar", "foo-bar", "föo", r"foo\bar"] {
            assert_eq!(
                OpaqueAttribute::new(&context, namespace, "bar", Type::none(&context)).unwrap_err(),
                Error::DialectNamespaceExpected(namespace.into())
            );
        }
    }

    #[test]
    fn fail_to_create_without_unregistered_dialects() {
        let context = create_test_context();

        assert_eq!(
            OpaqueAttribute::new(&context, "foo", "bar", Type::none(&context)).unwrap_err(),
            Error::UnregisteredDialectsNotAllowed
        );
    }

    #[test]
    fn dialect_namespace() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueAttribute::new(&context, "foo", "bar", Type::none(&context))
                .unwrap()
                .dialect_namespace(),
            Ok("foo")
        );
    }

    #[test]
    fn data() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueAttribute::new(&context, "foo", "bar", Type::none(&context))
                .unwrap()
                .data(),
            Ok("bar")
        );
    }

    #[test]
    fn empty_data() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            OpaqueAttribute::new(&context, "foo", "", Type::none(&context))
                .unwrap()
                .data(),
            Ok("")
        );
    }

    #[test]
    fn fail_to_get_non_utf8_data() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let attribute = unsafe {
            OpaqueAttribute::from_raw(mlirOpaqueAttrGet(
                context.to_raw(),
                StringRef::new("foo").to_raw(),
                1,
                c"\xFF".as_ptr(),
                Type::none(&context).to_raw(),
            ))
        };

        assert!(attribute.data().is_err());
    }

    #[test]
    fn name() {
        assert_eq!(OpaqueAttribute::name().as_str(), Ok("builtin.opaque"));
    }

    #[test]
    fn static_type_id() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            Attribute::parse(&context, "#foo<\"bar\">")
                .unwrap()
                .type_id(),
            OpaqueAttribute::static_type_id()
        );
        assert_ne!(
            Attribute::parse(&context, "\"bar\"").unwrap().type_id(),
            OpaqueAttribute::static_type_id()
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert!(
            OpaqueAttribute::try_from(Attribute::parse(&context, "#foo<\"bar\">").unwrap()).is_ok()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();

        assert!(OpaqueAttribute::try_from(Attribute::parse(&context, "\"bar\"").unwrap()).is_err());
    }
}
