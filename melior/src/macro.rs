macro_rules! from_subtypes {
    ($type:ident,) => {};
    ($type:ident, $name:ident $(, $names:ident)* $(,)?) => {
        impl<'c> From<$name<'c>> for $type<'c> {
            fn from(value: $name<'c>) -> Self {
                unsafe { Self::from_raw(value.to_raw()) }
            }
        }

        from_subtypes!($type, $($names,)*);
    };
}

macro_rules! from_borrowed_subtypes {
    ($type:ident,) => {};
    ($type:ident, $name:ident $(, $names:ident)* $(,)?) => {
        impl<'c, 'a> From<$name<'c, 'a>> for $type<'c, 'a> {
            fn from(value: $name<'c, 'a>) -> Self {
                unsafe { Self::from_raw(value.to_raw()) }
            }
        }

        from_borrowed_subtypes!($type, $($names,)*);
    };
}

macro_rules! class_functions {
    ($name:ident, $string:literal, $get_name:ident, $get_type_id:ident) => {
        impl $name<'_> {
            #[doc = concat!(" Returns a name of ", $string, "s.")]
            pub fn name() -> crate::StringRef<'static> {
                unsafe { crate::StringRef::from_raw(mlir_sys::$get_name()) }
            }

            #[doc = concat!(" Returns a type ID of ", $string, "s.")]
            pub fn static_type_id() -> crate::ir::r#type::TypeId<'static> {
                unsafe { crate::ir::r#type::TypeId::from_raw(mlir_sys::$get_type_id()) }
            }
        }
    };
}
