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
    ($name:ident, $string:expr, name = $get_name:ident $(, type_id = $get_type_id:ident)? $(,)?) => {
        impl $name<'_> {
            #[doc = concat!(" Returns a name of ", $string, "s.")]
            pub fn name() -> crate::StringRef<'static> {
                unsafe { crate::StringRef::from_raw(mlir_sys::$get_name()) }
            }

            $(class_functions!(@type_id $string, $get_type_id);)?
        }
    };
    ($name:ident, $string:expr, type_id = $get_type_id:ident $(,)?) => {
        impl $name<'_> {
            class_functions!(@type_id $string, $get_type_id);
        }
    };
    (@type_id $string:expr, $get_type_id:ident) => {
        #[doc = concat!(" Returns a type ID of ", $string, "s.")]
        pub fn static_type_id() -> crate::ir::r#type::TypeId<'static> {
            unsafe { crate::ir::r#type::TypeId::from_raw(mlir_sys::$get_type_id()) }
        }
    };
}

macro_rules! type_traits_without_try_from {
    ($name:ident) => {
        impl<'c> $name<'c> {
            unsafe fn from_raw(raw: MlirType) -> Self {
                Self {
                    r#type: unsafe { Type::from_raw(raw) },
                }
            }
        }

        impl<'c> crate::ir::r#type::TypeLike<'c> for $name<'c> {
            fn to_raw(&self) -> mlir_sys::MlirType {
                self.r#type.to_raw()
            }
        }

        impl<'c> core::fmt::Display for $name<'c> {
            fn fmt(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                core::fmt::Display::fmt(&self.r#type, formatter)
            }
        }
    };
}

macro_rules! attribute_traits_without_try_from {
    ($name:ident) => {
        impl<'c> $name<'c> {
            pub(crate) unsafe fn from_raw(raw: MlirAttribute) -> Self {
                Self {
                    attribute: unsafe { Attribute::from_raw(raw) },
                }
            }
        }

        impl<'c> crate::ir::attribute::AttributeLike<'c> for $name<'c> {
            fn to_raw(&self) -> mlir_sys::MlirAttribute {
                self.attribute.to_raw()
            }
        }

        impl<'c> core::fmt::Display for $name<'c> {
            fn fmt(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                core::fmt::Display::fmt(&self.attribute, formatter)
            }
        }

        impl<'c> core::fmt::Debug for $name<'c> {
            fn fmt(&self, formatter: &mut core::fmt::Formatter) -> core::fmt::Result {
                core::fmt::Display::fmt(self, formatter)
            }
        }
    };
}
