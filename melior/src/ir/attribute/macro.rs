macro_rules! attribute_traits {
    ($name: ident, $is_type: ident, $string: expr) => {
        impl<'c> TryFrom<crate::ir::attribute::Attribute<'c>> for $name<'c> {
            type Error = crate::Error;

            fn try_from(
                attribute: crate::ir::attribute::Attribute<'c>,
            ) -> Result<Self, Self::Error> {
                if attribute.$is_type() {
                    Ok(unsafe { Self::from_raw(attribute.to_raw()) })
                } else {
                    Err(Error::AttributeExpected($string, attribute.to_string()))
                }
            }
        }

        attribute_traits_without_try_from!($name);
    };
}

macro_rules! dense_array_attribute {
    ($name:ident, $type:ident, $create:ident, $get_element:ident, $is_type:ident) => {
        #[doc = concat!(" A dense ", stringify!($type), " array attribute.")]
        #[derive(Clone, Copy, Hash)]
        pub struct $name<'c> {
            attribute: Attribute<'c>,
        }

        impl<'c> $name<'c> {
            #[doc = concat!(" Creates a dense ", stringify!($type), " array attribute.")]
            pub fn new(context: &'c Context, values: &[$type]) -> Self {
                unsafe {
                    Self::from_raw($create(
                        context.to_raw(),
                        values.len() as isize,
                        dense_array_attribute!(@values $type, values).as_ptr(),
                    ))
                }
            }

            /// Returns a length.
            pub fn len(&self) -> usize {
                (unsafe { mlirDenseArrayGetNumElements(self.attribute.to_raw()) }) as usize
            }

            /// Checks if an array is empty.
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// Returns an element.
            pub fn element(&self, index: usize) -> Result<$type, Error> {
                if index < self.len() {
                    Ok(unsafe { $get_element(self.attribute.to_raw(), index as isize) })
                } else {
                    Err(Error::PositionOutOfBounds {
                        name: "array element",
                        value: self.to_string(),
                        index,
                    })
                }
            }
        }

        attribute_traits!(
            $name,
            $is_type,
            concat!("dense ", stringify!($type), " array")
        );
    };
    (@values bool, $values:ident) => {
        $values
            .iter()
            .copied()
            .map(core::ffi::c_int::from)
            .collect::<Vec<_>>()
    };
    (@values $type:ident, $values:ident) => {
        $values
    };
}

macro_rules! elements_attribute_functions {
    ($string:expr) => {
        /// Returns an element at the given multi-dimensional index.
        pub fn element(&self, index: &[u64]) -> Result<Attribute<'c>, Error> {
            DenseElementsAttribute::element_count(self.r#type())?;

            if self.is_valid_index(index) {
                Ok(unsafe {
                    Attribute::from_raw(mlir_sys::mlirElementsAttrGetValue(
                        self.to_raw(),
                        index.len() as isize,
                        index.as_ptr().cast_mut(),
                    ))
                })
            } else {
                let shape = DenseElementsAttribute::static_shape(self.r#type())?;

                Err(if index.len() == shape.len().max(1) {
                    Error::PositionOutOfBounds {
                        name: $string,
                        value: self.to_string(),
                        index: shape
                            .into_iter()
                            .zip(index)
                            .take_while(|&(size, &index)| index < size as u64)
                            .count(),
                    }
                } else {
                    Error::CountMismatch {
                        name: $string,
                        expected: shape.len(),
                        actual: index.len(),
                    }
                })
            }
        }

        /// Checks if a multi-dimensional index is valid.
        pub fn is_valid_index(&self, index: &[u64]) -> bool {
            unsafe {
                mlir_sys::mlirElementsAttrIsValidIndex(
                    self.to_raw(),
                    index.len() as isize,
                    index.as_ptr().cast_mut(),
                )
            }
        }
    };
}
