mod element;

use self::element::DenseElement;
use super::{ArrayAttribute, Attribute, AttributeLike};
use crate::{
    Error, StringRef,
    ir::{
        Type, TypeLike,
        r#type::{IntegerType, TypeId},
    },
};
use mlir_sys::{
    MlirAttribute, MlirStringRef, mlirComplexTypeGetElementType, mlirDenseElementsAttrBFloat16Get,
    mlirDenseElementsAttrBoolGet, mlirDenseElementsAttrBoolSplatGet,
    mlirDenseElementsAttrDoubleGet, mlirDenseElementsAttrDoubleSplatGet,
    mlirDenseElementsAttrFloat16Get, mlirDenseElementsAttrFloatGet,
    mlirDenseElementsAttrFloatSplatGet, mlirDenseElementsAttrGet,
    mlirDenseElementsAttrGetBoolSplatValue, mlirDenseElementsAttrGetBoolValue,
    mlirDenseElementsAttrGetDoubleSplatValue, mlirDenseElementsAttrGetDoubleValue,
    mlirDenseElementsAttrGetFloatSplatValue, mlirDenseElementsAttrGetFloatValue,
    mlirDenseElementsAttrGetIndexValue, mlirDenseElementsAttrGetInt8SplatValue,
    mlirDenseElementsAttrGetInt8Value, mlirDenseElementsAttrGetInt16Value,
    mlirDenseElementsAttrGetInt32SplatValue, mlirDenseElementsAttrGetInt32Value,
    mlirDenseElementsAttrGetInt64SplatValue, mlirDenseElementsAttrGetInt64Value,
    mlirDenseElementsAttrGetRawData, mlirDenseElementsAttrGetSplatValue,
    mlirDenseElementsAttrGetStringSplatValue, mlirDenseElementsAttrGetStringValue,
    mlirDenseElementsAttrGetUInt8SplatValue, mlirDenseElementsAttrGetUInt8Value,
    mlirDenseElementsAttrGetUInt16Value, mlirDenseElementsAttrGetUInt32SplatValue,
    mlirDenseElementsAttrGetUInt32Value, mlirDenseElementsAttrGetUInt64SplatValue,
    mlirDenseElementsAttrGetUInt64Value, mlirDenseElementsAttrInt8Get,
    mlirDenseElementsAttrInt8SplatGet, mlirDenseElementsAttrInt16Get,
    mlirDenseElementsAttrInt32Get, mlirDenseElementsAttrInt32SplatGet,
    mlirDenseElementsAttrInt64Get, mlirDenseElementsAttrInt64SplatGet,
    mlirDenseElementsAttrIsSplat, mlirDenseElementsAttrRawBufferGet,
    mlirDenseElementsAttrReshapeGet, mlirDenseElementsAttrSplatGet, mlirDenseElementsAttrStringGet,
    mlirDenseElementsAttrUInt8Get, mlirDenseElementsAttrUInt8SplatGet,
    mlirDenseElementsAttrUInt16Get, mlirDenseElementsAttrUInt32Get,
    mlirDenseElementsAttrUInt32SplatGet, mlirDenseElementsAttrUInt64Get,
    mlirDenseElementsAttrUInt64SplatGet, mlirDenseTypedElementsAttrGetTypeID,
    mlirElementsAttrGetNumElements, mlirShapedTypeGetDimSize, mlirShapedTypeGetElementType,
    mlirShapedTypeGetRank, mlirShapedTypeHasStaticShape,
};

macro_rules! dense_elements_constructor {
    ($name:ident, $type:ty, $function:ident) => {
        dense_elements_constructor!($name, $type, stringify!($type), <$type>::matches, $function);
    };
    ($name:ident, $type:ty, $type_name:expr, $matches:expr, $function:ident) => {
        #[doc = concat!(" Creates a dense elements attribute from ", $type_name, " values.")]
        pub fn $name(r#type: Type<'c>, values: &[$type]) -> Result<Self, Error> {
            Self::check_values(r#type, $type_name, values.len(), $matches)?;

            Ok(unsafe {
                Self::from_raw($function(
                    r#type.to_raw(),
                    values.len() as isize,
                    values.as_ptr(),
                ))
            })
        }
    };
}

macro_rules! dense_elements_splat_constructor {
    ($name:ident, $type:ty, $function:ident) => {
        #[doc = concat!(" Creates a splat dense elements attribute with the given ", stringify!($type), " value.")]
        pub fn $name(r#type: Type<'c>, value: $type) -> Result<Self, Error> {
            Self::check_values(r#type, stringify!($type), 1, <$type>::matches)?;

            Ok(unsafe { Self::from_raw($function(r#type.to_raw(), value)) })
        }
    };
}

macro_rules! dense_element_accessor {
    ($name:ident, $type:ty, $type_name:expr, $ffi:ident) => {
        #[doc = concat!(" Returns an element of `", stringify!($type), "` at the given index.")]
        pub fn $name(&self, index: usize) -> Result<$type, Error> {
            if !self.has_elements::<$type>() {
                Err(Error::ElementExpected {
                    r#type: $type_name,
                    value: self.to_string(),
                })
            } else if index < self.len() {
                Ok(unsafe { $ffi(self.attribute.to_raw(), index as isize) })
            } else {
                Err(Error::PositionOutOfBounds {
                    name: "dense element",
                    value: self.to_string(),
                    index,
                })
            }
        }
    };
}

macro_rules! dense_elements_splat_accessor {
    ($name:ident, $type:ty, $function:ident) => {
        #[doc = concat!(" Returns the ", stringify!($type), " splat value.")]
        pub fn $name(&self) -> Result<$type, Error> {
            self.check_splat(self.has_elements::<$type>(), stringify!($type))?;

            Ok(unsafe { $function(self.attribute.to_raw()) })
        }
    };
}

/// A dense elements attribute.
#[derive(Clone, Copy, Hash)]
pub struct DenseElementsAttribute<'c> {
    attribute: Attribute<'c>,
}

impl<'c> DenseElementsAttribute<'c> {
    /// Creates a dense elements attribute.
    pub fn new(r#type: Type<'c>, values: &[Attribute<'c>]) -> Result<Self, Error> {
        Self::check_attributes(r#type, values)?;

        unsafe {
            Attribute::from_option_raw(mlirDenseElementsAttrGet(
                r#type.to_raw(),
                values.len() as isize,
                values.as_ptr() as *const _ as *const _,
            ))
        }
        .map(|attribute| Self { attribute })
        .ok_or_else(|| Error::ElementExpected {
            r#type: "string",
            value: r#type.to_string(),
        })
    }

    /// Creates a dense elements attribute from bool values.
    ///
    /// The C API takes `int*`, so values are passed as `&[i32]` where non-zero
    /// means true.
    pub fn bool_values(r#type: Type<'c>, values: &[i32]) -> Result<Self, Error> {
        Self::check_values(r#type, "bool", values.len(), bool::matches)?;

        Ok(unsafe {
            Self::from_raw(mlirDenseElementsAttrBoolGet(
                r#type.to_raw(),
                values.len() as isize,
                values.as_ptr(),
            ))
        })
    }

    dense_elements_constructor!(i8_values, i8, mlirDenseElementsAttrInt8Get);
    dense_elements_constructor!(i16_values, i16, mlirDenseElementsAttrInt16Get);
    dense_elements_constructor!(i32_values, i32, mlirDenseElementsAttrInt32Get);
    dense_elements_constructor!(i64_values, i64, mlirDenseElementsAttrInt64Get);
    dense_elements_constructor!(u8_values, u8, mlirDenseElementsAttrUInt8Get);
    dense_elements_constructor!(u16_values, u16, mlirDenseElementsAttrUInt16Get);
    dense_elements_constructor!(u32_values, u32, mlirDenseElementsAttrUInt32Get);
    dense_elements_constructor!(u64_values, u64, mlirDenseElementsAttrUInt64Get);
    dense_elements_constructor!(
        bf16_values,
        u16,
        "bf16",
        |r#type| r#type.is_bf16(),
        mlirDenseElementsAttrBFloat16Get
    );
    dense_elements_constructor!(
        f16_values,
        u16,
        "f16",
        |r#type| r#type.is_f16(),
        mlirDenseElementsAttrFloat16Get
    );
    dense_elements_constructor!(f32_values, f32, mlirDenseElementsAttrFloatGet);
    dense_elements_constructor!(f64_values, f64, mlirDenseElementsAttrDoubleGet);

    /// Creates a dense elements attribute from string values.
    pub fn string_values(r#type: Type<'c>, values: &[StringRef]) -> Result<Self, Error> {
        Self::check_values(r#type, "string", values.len(), |r#type| {
            Self::storage_size(r#type).is_none()
        })?;

        let mut raws: Vec<MlirStringRef> = values.iter().map(|s| s.to_raw()).collect();

        Ok(unsafe {
            Self::from_raw(mlirDenseElementsAttrStringGet(
                r#type.to_raw(),
                raws.len() as isize,
                raws.as_mut_ptr(),
            ))
        })
    }

    /// Creates a dense elements attribute from a raw buffer of packed element
    /// data, or returns `None` if the buffer does not match the type.
    pub fn raw_buffer(r#type: Type<'c>, buffer: &[u8]) -> Option<Self> {
        let count = Self::element_count(r#type).ok()?;
        let size = Self::storage_size(Self::shaped_element_type(r#type))?;

        if buffer.len() != size && Some(buffer.len()) != count.checked_mul(size) {
            return None;
        }

        unsafe {
            Attribute::from_option_raw(mlirDenseElementsAttrRawBufferGet(
                r#type.to_raw(),
                buffer.len(),
                buffer.as_ptr() as *const _,
            ))
        }
        .map(|attribute| Self { attribute })
    }

    // -------------------------------------------------------------------------
    // Splat constructors
    // -------------------------------------------------------------------------

    /// Creates a splat dense elements attribute with the given element
    /// attribute.
    pub fn splat(r#type: Type<'c>, element: Attribute<'c>) -> Result<Self, Error> {
        Self::check_attributes(r#type, &[element])?;

        unsafe {
            Attribute::from_option_raw(mlirDenseElementsAttrSplatGet(
                r#type.to_raw(),
                element.to_raw(),
            ))
        }
        .map(|attribute| Self { attribute })
        .ok_or_else(|| Error::ElementExpected {
            r#type: "string",
            value: r#type.to_string(),
        })
    }

    dense_elements_splat_constructor!(bool_splat, bool, mlirDenseElementsAttrBoolSplatGet);
    dense_elements_splat_constructor!(i8_splat, i8, mlirDenseElementsAttrInt8SplatGet);
    dense_elements_splat_constructor!(i32_splat, i32, mlirDenseElementsAttrInt32SplatGet);
    dense_elements_splat_constructor!(i64_splat, i64, mlirDenseElementsAttrInt64SplatGet);
    dense_elements_splat_constructor!(u8_splat, u8, mlirDenseElementsAttrUInt8SplatGet);
    dense_elements_splat_constructor!(u32_splat, u32, mlirDenseElementsAttrUInt32SplatGet);
    dense_elements_splat_constructor!(u64_splat, u64, mlirDenseElementsAttrUInt64SplatGet);
    dense_elements_splat_constructor!(f32_splat, f32, mlirDenseElementsAttrFloatSplatGet);
    dense_elements_splat_constructor!(f64_splat, f64, mlirDenseElementsAttrDoubleSplatGet);

    // -------------------------------------------------------------------------
    // Misc
    // -------------------------------------------------------------------------

    /// Returns a length.
    pub fn len(&self) -> usize {
        (unsafe { mlirElementsAttrGetNumElements(self.attribute.to_raw()) }) as usize
    }

    /// Checks if an array is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Checks whether this dense elements attribute is a splat.
    pub fn is_splat(&self) -> bool {
        unsafe { mlirDenseElementsAttrIsSplat(self.attribute.to_raw()) }
    }

    /// Returns a reshaped dense elements attribute with the given shaped type.
    ///
    /// The new type must have the same total number of elements.
    pub fn reshape(&self, r#type: Type<'c>) -> Result<Self, Error> {
        let count = Self::element_count(r#type)?;

        if !self.is_typed() {
            Err(Error::AttributeExpected(
                "numeric dense elements",
                self.to_string(),
            ))
        } else if Self::shaped_element_type(r#type) != self.element_type() {
            Err(Error::ElementExpected {
                r#type: "the same",
                value: r#type.to_string(),
            })
        } else if count == self.len() {
            Ok(unsafe {
                Self::from_raw(mlirDenseElementsAttrReshapeGet(
                    self.attribute.to_raw(),
                    r#type.to_raw(),
                ))
            })
        } else {
            Err(Error::CountMismatch {
                name: "dense element",
                expected: self.len(),
                actual: count,
            })
        }
    }

    /// Returns a raw pointer to the packed element data.
    pub fn raw_data(&self) -> Result<*const core::ffi::c_void, Error> {
        if self.is_typed() {
            Ok(unsafe { mlirDenseElementsAttrGetRawData(self.attribute.to_raw()) })
        } else {
            Err(Error::AttributeExpected(
                "numeric dense elements",
                self.to_string(),
            ))
        }
    }

    // -------------------------------------------------------------------------
    // Element accessors
    // -------------------------------------------------------------------------

    elements_attribute_functions!("dense element index");

    dense_element_accessor!(
        bool_element,
        bool,
        "bool",
        mlirDenseElementsAttrGetBoolValue
    );

    dense_element_accessor!(i8_element, i8, "i8", mlirDenseElementsAttrGetInt8Value);

    dense_element_accessor!(i16_element, i16, "i16", mlirDenseElementsAttrGetInt16Value);

    dense_element_accessor!(i32_element, i32, "i32", mlirDenseElementsAttrGetInt32Value);

    dense_element_accessor!(i64_element, i64, "i64", mlirDenseElementsAttrGetInt64Value);

    dense_element_accessor!(u8_element, u8, "u8", mlirDenseElementsAttrGetUInt8Value);

    dense_element_accessor!(u16_element, u16, "u16", mlirDenseElementsAttrGetUInt16Value);

    dense_element_accessor!(u32_element, u32, "u32", mlirDenseElementsAttrGetUInt32Value);

    dense_element_accessor!(u64_element, u64, "u64", mlirDenseElementsAttrGetUInt64Value);

    dense_element_accessor!(f32_element, f32, "f32", mlirDenseElementsAttrGetFloatValue);

    dense_element_accessor!(f64_element, f64, "f64", mlirDenseElementsAttrGetDoubleValue);

    dense_element_accessor!(
        index_element,
        u64,
        "index",
        mlirDenseElementsAttrGetIndexValue
    );

    /// Returns a string element at the given index.
    pub fn string_element(&self, index: usize) -> Result<&str, Error> {
        if self.is_typed() {
            Err(Error::ElementExpected {
                r#type: "string",
                value: self.to_string(),
            })
        } else if index < self.len() {
            let raw = unsafe {
                mlirDenseElementsAttrGetStringValue(self.attribute.to_raw(), index as isize)
            };

            unsafe { StringRef::from_raw(raw) }
                .as_str()
                .map_err(|_| Error::ElementExpected {
                    r#type: "UTF-8 string",
                    value: self.to_string(),
                })
        } else {
            Err(Error::PositionOutOfBounds {
                name: "dense element",
                value: self.to_string(),
                index,
            })
        }
    }

    // -------------------------------------------------------------------------
    // Splat value accessors
    // -------------------------------------------------------------------------

    /// Returns the splat value as a generic attribute.
    pub fn splat_value(&self) -> Result<Attribute<'c>, Error> {
        if self.is_splat() {
            Ok(unsafe {
                Attribute::from_raw(mlirDenseElementsAttrGetSplatValue(self.attribute.to_raw()))
            })
        } else {
            Err(Error::AttributeExpected(
                "splat dense elements",
                self.to_string(),
            ))
        }
    }

    /// Returns the bool splat value. Non-zero means true.
    pub fn bool_splat_value(&self) -> Result<bool, Error> {
        self.check_splat(self.has_elements::<bool>(), "bool")?;

        Ok(unsafe { mlirDenseElementsAttrGetBoolSplatValue(self.attribute.to_raw()) != 0 })
    }

    dense_elements_splat_accessor!(i8_splat_value, i8, mlirDenseElementsAttrGetInt8SplatValue);
    dense_elements_splat_accessor!(
        i32_splat_value,
        i32,
        mlirDenseElementsAttrGetInt32SplatValue
    );
    dense_elements_splat_accessor!(
        i64_splat_value,
        i64,
        mlirDenseElementsAttrGetInt64SplatValue
    );
    dense_elements_splat_accessor!(u8_splat_value, u8, mlirDenseElementsAttrGetUInt8SplatValue);
    dense_elements_splat_accessor!(
        u32_splat_value,
        u32,
        mlirDenseElementsAttrGetUInt32SplatValue
    );
    dense_elements_splat_accessor!(
        u64_splat_value,
        u64,
        mlirDenseElementsAttrGetUInt64SplatValue
    );
    dense_elements_splat_accessor!(
        f32_splat_value,
        f32,
        mlirDenseElementsAttrGetFloatSplatValue
    );
    dense_elements_splat_accessor!(
        f64_splat_value,
        f64,
        mlirDenseElementsAttrGetDoubleSplatValue
    );

    /// Returns the string splat value.
    pub fn string_splat_value(&self) -> Result<&str, Error> {
        self.check_splat(!self.is_typed(), "string")?;

        let raw = unsafe { mlirDenseElementsAttrGetStringSplatValue(self.attribute.to_raw()) };

        unsafe { StringRef::from_raw(raw) }
            .as_str()
            .map_err(|_| Error::ElementExpected {
                r#type: "UTF-8 string",
                value: self.to_string(),
            })
    }

    fn element_type(&self) -> Type<'c> {
        Self::shaped_element_type(self.attribute.r#type())
    }

    pub(crate) fn is_typed(&self) -> bool {
        self.attribute.type_id()
            == unsafe { TypeId::from_raw(mlirDenseTypedElementsAttrGetTypeID()) }
    }

    fn has_elements<T: DenseElement>(&self) -> bool {
        self.is_typed() && T::matches(self.element_type())
    }

    fn check_splat(&self, matched: bool, name: &'static str) -> Result<(), Error> {
        if !matched {
            return Err(Error::ElementExpected {
                r#type: name,
                value: self.to_string(),
            });
        } else if !self.is_splat() {
            return Err(Error::AttributeExpected(
                "splat dense elements",
                self.to_string(),
            ));
        }

        Ok(())
    }

    pub(crate) fn element_count(r#type: Type<'c>) -> Result<usize, Error> {
        Self::static_shape(r#type)?
            .into_iter()
            .try_fold(1, |count: i64, size| {
                if size < 0 {
                    None
                } else {
                    count.checked_mul(size)
                }
            })
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| Error::TypeExpected("countable", r#type.to_string()))
    }

    pub(crate) fn static_shape(r#type: Type<'c>) -> Result<Vec<i64>, Error> {
        if r#type.is_shaped() && unsafe { mlirShapedTypeHasStaticShape(r#type.to_raw()) } {
            Ok((0..unsafe { mlirShapedTypeGetRank(r#type.to_raw()) })
                .map(|index| unsafe { mlirShapedTypeGetDimSize(r#type.to_raw(), index as isize) })
                .collect())
        } else {
            Err(Error::TypeExpected("statically shaped", r#type.to_string()))
        }
    }

    fn shaped_element_type(r#type: Type<'c>) -> Type<'c> {
        unsafe { Type::from_raw(mlirShapedTypeGetElementType(r#type.to_raw())) }
    }

    fn storage_size(r#type: Type<'c>) -> Option<usize> {
        if r#type.is_index() {
            Some(8)
        } else if let Ok(r#type) = IntegerType::try_from(r#type) {
            Some(r#type.width().div_ceil(8) as usize)
        } else if r#type.is_float() {
            Some(r#type.float_width().div_ceil(8) as usize)
        } else if r#type.is_complex() {
            Self::storage_size(unsafe {
                Type::from_raw(mlirComplexTypeGetElementType(r#type.to_raw()))
            })
            .map(|size| 2 * size)
        } else {
            None
        }
    }

    const fn check_count(expected: usize, actual: usize) -> Result<(), Error> {
        if actual != 1 && actual != expected {
            return Err(Error::CountMismatch {
                name: "dense element",
                expected,
                actual,
            });
        }

        Ok(())
    }

    fn check_values(
        r#type: Type<'c>,
        name: &'static str,
        len: usize,
        matches: fn(Type<'c>) -> bool,
    ) -> Result<(), Error> {
        let count = Self::element_count(r#type)?;

        if !matches(Self::shaped_element_type(r#type)) {
            return Err(Error::ElementExpected {
                r#type: name,
                value: r#type.to_string(),
            });
        }

        Self::check_count(count, len)
    }

    fn check_attributes(r#type: Type<'c>, values: &[Attribute<'c>]) -> Result<(), Error> {
        Self::check_count(Self::element_count(r#type)?, values.len())?;

        let element_type = Self::shaped_element_type(r#type);

        if let Some(value) = values
            .iter()
            .find(|value| !Self::is_element(element_type, **value))
        {
            return Err(Error::AttributeExpected("dense element", value.to_string()));
        }

        Ok(())
    }

    fn is_element(r#type: Type<'c>, value: Attribute<'c>) -> bool {
        if r#type.is_integer() || r#type.is_index() {
            value.is_integer() && value.r#type() == r#type
        } else if r#type.is_float() {
            value.is_float() && value.r#type() == r#type
        } else if r#type.is_complex() {
            let r#type = unsafe { Type::from_raw(mlirComplexTypeGetElementType(r#type.to_raw())) };

            ArrayAttribute::try_from(value).is_ok_and(|array| {
                array.len() == 2
                    && (0..2).all(|index| {
                        array
                            .element(index)
                            .is_ok_and(|value| Self::is_element(r#type, value))
                    })
            })
        } else {
            value.is_string()
        }
    }
}

attribute_traits_without_try_from!(DenseElementsAttribute);

impl<'c> TryFrom<Attribute<'c>> for DenseElementsAttribute<'c> {
    type Error = Error;

    fn try_from(attribute: Attribute<'c>) -> Result<Self, Self::Error> {
        if !attribute.is_dense_elements() {
            return Err(Error::AttributeExpected(
                "dense elements",
                attribute.to_string(),
            ));
        }

        let attribute = Self { attribute };
        let count = Self::element_count(attribute.r#type())?;

        if !attribute.is_splat()
            && Self::storage_size(attribute.element_type())
                .is_some_and(|size| count.checked_mul(8 * size).is_none())
        {
            return Err(Error::TypeExpected(
                "countable",
                attribute.r#type().to_string(),
            ));
        }

        Ok(attribute)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context,
        ir::{
            attribute::{IntegerAttribute, StringAttribute},
            r#type::{IntegerType, MemRefType, RankedTensorType},
        },
        test::create_test_context,
    };

    fn i32_tensor_type<'c>(context: &'c crate::Context, len: u64) -> Type<'c> {
        let element = IntegerType::new(context, 32).into();
        RankedTensorType::new(&[len], element, None).into()
    }

    fn i64_tensor_type<'c>(context: &'c crate::Context, len: u64) -> Type<'c> {
        let element = IntegerType::new(context, 64).into();
        RankedTensorType::new(&[len], element, None).into()
    }

    fn f32_tensor_type<'c>(context: &'c crate::Context, len: u64) -> Type<'c> {
        let element = Type::float32(context);
        RankedTensorType::new(&[len], element, None).into()
    }

    fn f64_tensor_type<'c>(context: &'c crate::Context, len: u64) -> Type<'c> {
        let element = Type::float64(context);
        RankedTensorType::new(&[len], element, None).into()
    }

    fn mxint8_elements<'c>(context: &'c Context) -> DenseElementsAttribute<'c> {
        Attribute::parse(
            context,
            "dense<tensor<4x!tosa.mxint8> : [1 : i8, 2 : i8, 3 : i8, 4 : i8]>",
        )
        .unwrap()
        .try_into()
        .unwrap()
    }

    #[test]
    fn i32_element() {
        let context = create_test_context();
        let integer_type = IntegerType::new(&context, 32).into();
        let attribute = DenseElementsAttribute::new(
            MemRefType::new(integer_type, &[3], None, None).into(),
            &[IntegerAttribute::new(integer_type, 42).into()],
        )
        .unwrap();

        assert_eq!(attribute.i32_element(0), Ok(42));
        assert_eq!(attribute.i32_element(1), Ok(42));
        assert_eq!(attribute.i32_element(2), Ok(42));
        assert_eq!(
            attribute.i32_element(3),
            Err(Error::PositionOutOfBounds {
                name: "dense element",
                value: attribute.to_string(),
                index: 3,
            })
        );
    }

    #[test]
    fn i64_element() {
        let context = create_test_context();
        let integer_type = IntegerType::new(&context, 64).into();
        let attribute = DenseElementsAttribute::new(
            MemRefType::new(integer_type, &[3], None, None).into(),
            &[IntegerAttribute::new(integer_type, 42).into()],
        )
        .unwrap();

        assert_eq!(attribute.i64_element(0), Ok(42));
        assert_eq!(attribute.i64_element(1), Ok(42));
        assert_eq!(attribute.i64_element(2), Ok(42));
        assert_eq!(
            attribute.i64_element(3),
            Err(Error::PositionOutOfBounds {
                name: "dense element",
                value: attribute.to_string(),
                index: 3,
            })
        );
    }

    #[test]
    fn len() {
        let context = create_test_context();
        let integer_type = IntegerType::new(&context, 64).into();
        let attribute = DenseElementsAttribute::new(
            MemRefType::new(integer_type, &[3], None, None).into(),
            &[IntegerAttribute::new(integer_type, 0).into()],
        )
        .unwrap();

        assert_eq!(attribute.len(), 3);
    }

    #[test]
    fn i32_values_and_elements() {
        let context = create_test_context();
        let attr = DenseElementsAttribute::i32_values(i32_tensor_type(&context, 3), &[10, 20, 30])
            .unwrap();
        assert_eq!(attr.i32_element(0), Ok(10));
        assert_eq!(attr.i32_element(1), Ok(20));
        assert_eq!(attr.i32_element(2), Ok(30));
    }

    #[test]
    fn i64_values_and_elements() {
        let context = create_test_context();
        let attr =
            DenseElementsAttribute::i64_values(i64_tensor_type(&context, 2), &[100i64, 200i64])
                .unwrap();
        assert_eq!(attr.i64_element(0), Ok(100));
        assert_eq!(attr.i64_element(1), Ok(200));
    }

    #[test]
    fn i8_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 8).into();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let attr = DenseElementsAttribute::i8_values(ty, &[1i8, -1i8]).unwrap();
        assert_eq!(attr.i8_element(0), Ok(1));
        assert_eq!(attr.i8_element(1), Ok(-1));
    }

    #[test]
    fn i16_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 16).into();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let attr = DenseElementsAttribute::i16_values(ty, &[300i16, -300i16]).unwrap();
        assert_eq!(attr.i16_element(0), Ok(300));
        assert_eq!(attr.i16_element(1), Ok(-300));
    }

    #[test]
    fn u8_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 8).into();
        let ty = RankedTensorType::new(&[3], element, None).into();
        let attr = DenseElementsAttribute::u8_values(ty, &[0u8, 128u8, 255u8]).unwrap();
        assert_eq!(attr.u8_element(0), Ok(0));
        assert_eq!(attr.u8_element(1), Ok(128));
        assert_eq!(attr.u8_element(2), Ok(255));
    }

    #[test]
    fn u16_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 16).into();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let attr = DenseElementsAttribute::u16_values(ty, &[1000u16, 2000u16]).unwrap();
        assert_eq!(attr.u16_element(0), Ok(1000));
        assert_eq!(attr.u16_element(1), Ok(2000));
    }

    #[test]
    fn u32_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 32).into();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let attr = DenseElementsAttribute::u32_values(ty, &[7u32, 42u32]).unwrap();
        assert_eq!(attr.u32_element(0), Ok(7));
        assert_eq!(attr.u32_element(1), Ok(42));
    }

    #[test]
    fn u64_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 64).into();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let attr = DenseElementsAttribute::u64_values(ty, &[999u64, 1000u64]).unwrap();
        assert_eq!(attr.u64_element(0), Ok(999));
        assert_eq!(attr.u64_element(1), Ok(1000));
    }

    #[test]
    fn bf16_values() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::bf16_values(
                Type::parse(&context, "tensor<2xbf16>").unwrap(),
                &[0x3f80, 0xc000]
            )
            .unwrap()
            .to_string(),
            "dense<[1.000000e+00, -2.000000e+00]> : tensor<2xbf16>"
        );
    }

    #[test]
    fn bf16_values_splat() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::bf16_values(
                Type::parse(&context, "tensor<4xbf16>").unwrap(),
                &[0x3f80]
            )
            .unwrap()
            .to_string(),
            "dense<1.000000e+00> : tensor<4xbf16>"
        );
    }

    #[test]
    fn f16_values() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::f16_values(
                Type::parse(&context, "tensor<2xf16>").unwrap(),
                &[0x3c00, 0xc000]
            )
            .unwrap()
            .to_string(),
            "dense<[1.000000e+00, -2.000000e+00]> : tensor<2xf16>"
        );
    }

    #[test]
    fn f16_values_splat() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::f16_values(
                Type::parse(&context, "tensor<4xf16>").unwrap(),
                &[0x3c00]
            )
            .unwrap()
            .to_string(),
            "dense<1.000000e+00> : tensor<4xf16>"
        );
    }

    #[test]
    fn f32_values_and_elements() {
        let context = create_test_context();
        let attr =
            DenseElementsAttribute::f32_values(f32_tensor_type(&context, 2), &[1.5f32, -2.5f32])
                .unwrap();
        assert_eq!(attr.f32_element(0), Ok(1.5f32));
        assert_eq!(attr.f32_element(1), Ok(-2.5f32));
    }

    #[test]
    fn f64_values_and_elements() {
        let context = create_test_context();
        let attr =
            DenseElementsAttribute::f64_values(f64_tensor_type(&context, 2), &[1.25f64, -2.72f64])
                .unwrap();
        assert_eq!(attr.f64_element(0), Ok(1.25f64));
        assert_eq!(attr.f64_element(1), Ok(-2.72f64));
    }

    #[test]
    fn bool_values_and_elements() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 1).into();
        let ty = RankedTensorType::new(&[3], element, None).into();
        // Non-zero = true, 0 = false
        let attr = DenseElementsAttribute::bool_values(ty, &[1, 0, 1]).unwrap();
        assert_eq!(attr.bool_element(0), Ok(true));
        assert_eq!(attr.bool_element(1), Ok(false));
        assert_eq!(attr.bool_element(2), Ok(true));
    }

    #[test]
    fn string_values_and_elements() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let element = Type::parse(&context, "!foo.string").unwrap();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let strings = [StringRef::new("hello"), StringRef::new("world")];
        let attr = DenseElementsAttribute::string_values(ty, &strings).unwrap();
        assert_eq!(attr.string_element(0), Ok("hello"));
        assert_eq!(attr.string_element(1), Ok("world"));
    }

    #[test]
    fn string_values_with_dialect_element_type() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::string_values(
            Type::parse(&context, "tensor<1x!tosa.mxint8>").unwrap(),
            &[StringRef::new("foo")],
        )
        .unwrap();

        assert_eq!(attribute.string_element(0), Ok("foo"));
        assert_eq!(attribute.string_splat_value(), Ok("foo"));
    }

    #[test]
    fn splat_i32() {
        let context = create_test_context();
        let attr = DenseElementsAttribute::i32_splat(i32_tensor_type(&context, 4), 77).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.i32_splat_value(), Ok(77));
        assert_eq!(attr.i32_element(0), Ok(77));
        assert_eq!(attr.i32_element(3), Ok(77));
    }

    #[test]
    fn splat_i64() {
        let context = create_test_context();
        let attr = DenseElementsAttribute::i64_splat(i64_tensor_type(&context, 3), 999i64).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.i64_splat_value(), Ok(999));
    }

    #[test]
    fn splat_u32() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 32).into();
        let ty = RankedTensorType::new(&[5], element, None).into();
        let attr = DenseElementsAttribute::u32_splat(ty, 42u32).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.u32_splat_value(), Ok(42));
    }

    #[test]
    fn splat_u64() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 64).into();
        let ty = RankedTensorType::new(&[2], element, None).into();
        let attr = DenseElementsAttribute::u64_splat(ty, 12345u64).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.u64_splat_value(), Ok(12345));
    }

    #[test]
    fn splat_f32() {
        let context = create_test_context();
        let attr =
            DenseElementsAttribute::f32_splat(f32_tensor_type(&context, 4), 1.25f32).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.f32_splat_value(), Ok(1.25f32));
    }

    #[test]
    fn splat_f64() {
        let context = create_test_context();
        let attr =
            DenseElementsAttribute::f64_splat(f64_tensor_type(&context, 2), 2.72f64).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.f64_splat_value(), Ok(2.72f64));
    }

    #[test]
    fn splat_bool() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 1).into();
        let ty = RankedTensorType::new(&[3], element, None).into();
        let attr = DenseElementsAttribute::bool_splat(ty, true).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.bool_splat_value(), Ok(true));
    }

    #[test]
    fn splat_i8() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 8).into();
        let ty = RankedTensorType::new(&[4], element, None).into();
        let attr = DenseElementsAttribute::i8_splat(ty, -5i8).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.i8_splat_value(), Ok(-5));
    }

    #[test]
    fn splat_u8() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::u8_splat(Type::parse(&context, "tensor<4xui8>").unwrap(), 200)
                .unwrap();

        assert!(attribute.is_splat());
        assert_eq!(attribute.u8_splat_value(), Ok(200));
        assert_eq!(attribute.to_string(), "dense<200> : tensor<4xui8>");
    }

    #[test]
    fn splat_u8_of_signless_integers() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::u8_splat(Type::parse(&context, "tensor<4xi8>").unwrap(), 255)
                .unwrap();

        assert_eq!(attribute.u8_splat_value(), Ok(255));
        assert_eq!(attribute.to_string(), "dense<-1> : tensor<4xi8>");
    }

    #[test]
    fn splat_attribute() {
        let context = create_test_context();
        let integer_type = IntegerType::new(&context, 32);
        let ty = i32_tensor_type(&context, 3);
        let elem = IntegerAttribute::new(integer_type.into(), 55).into();
        let attr = DenseElementsAttribute::splat(ty, elem).unwrap();
        assert!(attr.is_splat());
        assert_eq!(attr.i32_element(0), Ok(55));
    }

    #[test]
    fn splat_largest_shape() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::i32_splat(i32_tensor_type(&context, i64::MAX as u64), 1)
                .unwrap()
                .len(),
            i64::MAX as usize
        );
    }

    #[test]
    fn raw_buffer_round_trip() {
        let context = create_test_context();
        // Build a tensor of 4 x i32 from a raw byte buffer
        let values: [i32; 4] = [1, 2, 3, 4];
        let bytes: &[u8] =
            unsafe { core::slice::from_raw_parts(values.as_ptr() as *const u8, values.len() * 4) };
        let ty = i32_tensor_type(&context, 4);
        let attr = DenseElementsAttribute::raw_buffer(ty, bytes).unwrap();
        assert_eq!(attr.len(), 4);
        assert!(!attr.raw_data().unwrap().is_null());
    }

    #[test]
    fn raw_buffer_splat() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::raw_buffer(i32_tensor_type(&context, 4), &42i32.to_ne_bytes())
                .unwrap();

        assert!(attribute.is_splat());
        assert_eq!(attribute.i32_element(0), Ok(42));
        assert_eq!(attribute.i32_element(3), Ok(42));
    }

    #[test]
    fn raw_buffer_of_bools() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::raw_buffer(
            Type::parse(&context, "tensor<2xi1>").unwrap(),
            &[1, 0],
        )
        .unwrap();

        assert_eq!(attribute.bool_element(0), Ok(true));
        assert_eq!(attribute.bool_element(1), Ok(false));
    }

    #[test]
    fn raw_buffer_of_indices() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::raw_buffer(
            Type::parse(&context, "tensor<2xindex>").unwrap(),
            &[1u64, 2].map(u64::to_ne_bytes).concat(),
        )
        .unwrap();

        assert_eq!(attribute.index_element(0), Ok(1));
        assert_eq!(attribute.index_element(1), Ok(2));
    }

    #[test]
    fn raw_buffer_of_f4e2m1fn() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::raw_buffer(
            Type::parse(&context, "tensor<2xf4E2M1FN>").unwrap(),
            &[1, 2],
        )
        .unwrap();

        assert!(!attribute.is_splat());
        assert_eq!(attribute.len(), 2);
    }

    #[test]
    fn raw_buffer_of_f80() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::raw_buffer(
            Type::parse(&context, "tensor<2xf80>").unwrap(),
            &[[1; 10], [2; 10]].concat(),
        )
        .unwrap();

        assert!(!attribute.is_splat());
        assert_eq!(attribute.len(), 2);
    }

    #[test]
    fn raw_buffer_of_complex_numbers() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::raw_buffer(
            // spell-checker: disable-next-line
            Type::parse(&context, "tensor<2xcomplex<f32>>").unwrap(),
            &[1f32, 2.0, 3.0, 4.0].map(f32::to_ne_bytes).concat(),
        )
        .unwrap();

        assert!(!attribute.is_splat());
        assert_eq!(attribute.len(), 2);
    }

    #[test]
    fn reshape() {
        let context = create_test_context();
        let element = IntegerType::new(&context, 32).into();
        let original_ty = RankedTensorType::new(&[6], element, None).into();
        let attr = DenseElementsAttribute::i32_values(original_ty, &[1, 2, 3, 4, 5, 6]).unwrap();
        let new_ty = RankedTensorType::new(&[2, 3], element, None).into();
        let reshaped = attr.reshape(new_ty).unwrap();
        assert_eq!(reshaped.len(), 6);
        assert_eq!(reshaped.i32_element(0), Ok(1));
        assert_eq!(reshaped.i32_element(5), Ok(6));
    }

    #[test]
    fn reshape_dialect_elements() {
        let context = create_test_context();

        assert_eq!(
            mxint8_elements(&context)
                .reshape(Type::parse(&context, "tensor<2x2x!tosa.mxint8>").unwrap())
                .unwrap()
                .len(),
            4
        );
    }

    #[test]
    fn raw_data_of_dialect_elements() {
        let context = create_test_context();

        assert!(!mxint8_elements(&context).raw_data().unwrap().is_null());
    }

    #[test]
    fn element() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 3), &[1, 2, 3]).unwrap();

        assert_eq!(attribute.element(&[0]).unwrap().to_string(), "1 : i32");
        assert_eq!(attribute.element(&[2]).unwrap().to_string(), "3 : i32");
    }

    #[test]
    fn element_of_floats() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::f64_values(f64_tensor_type(&context, 2), &[1.5, 2.5])
                .unwrap()
                .element(&[1])
                .unwrap()
                .to_string(),
            "2.500000e+00 : f64"
        );
    }

    #[test]
    fn element_of_strings() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            DenseElementsAttribute::string_values(
                Type::parse(&context, "tensor<2x!foo.string>").unwrap(),
                &[StringRef::new("foo"), StringRef::new("bar")],
            )
            .unwrap()
            .element(&[1])
            .unwrap()
            .to_string(),
            r#""bar" : !foo.string"#
        );
    }

    #[test]
    fn element_of_splat() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_splat(i32_tensor_type(&context, 4), 42).unwrap();

        assert_eq!(attribute.element(&[0]).unwrap().to_string(), "42 : i32");
        assert_eq!(attribute.element(&[3]).unwrap().to_string(), "42 : i32");
    }

    #[test]
    fn element_of_multi_dimensional_values() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_values(
            Type::parse(&context, "tensor<2x3xi32>").unwrap(),
            &[1, 2, 3, 4, 5, 6],
        )
        .unwrap();

        assert_eq!(attribute.element(&[0, 2]).unwrap().to_string(), "3 : i32");
        assert_eq!(attribute.element(&[1, 0]).unwrap().to_string(), "4 : i32");
    }

    #[test]
    fn element_of_rank_0_values() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(Type::parse(&context, "tensor<i32>").unwrap(), &[5])
                .unwrap();

        assert_eq!(attribute.element(&[]).unwrap().to_string(), "5 : i32");
        assert_eq!(attribute.element(&[0]).unwrap().to_string(), "5 : i32");
    }

    #[test]
    fn element_of_dialect_elements() {
        let context = create_test_context();

        assert_eq!(
            mxint8_elements(&context).element(&[2]).unwrap().to_string(),
            "3 : i8"
        );
    }

    #[test]
    fn is_valid_index() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_values(
            Type::parse(&context, "tensor<2x3xi32>").unwrap(),
            &[1, 2, 3, 4, 5, 6],
        )
        .unwrap();

        assert!(attribute.is_valid_index(&[0, 0]));
        assert!(attribute.is_valid_index(&[1, 2]));
    }

    #[test]
    fn is_not_valid_index() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_values(
            Type::parse(&context, "tensor<2x3xi32>").unwrap(),
            &[1, 2, 3, 4, 5, 6],
        )
        .unwrap();

        assert!(!attribute.is_valid_index(&[2, 0]));
        assert!(!attribute.is_valid_index(&[0, 3]));
        assert!(!attribute.is_valid_index(&[0]));
        assert!(!attribute.is_valid_index(&[0, 0, 0]));
    }

    #[test]
    fn out_of_bounds_error() {
        let context = create_test_context();
        let attr =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 2), &[1, 2]).unwrap();
        assert!(matches!(
            attr.i32_element(5),
            Err(Error::PositionOutOfBounds { .. })
        ));
    }

    #[test]
    fn wrong_type_error() {
        let context = create_test_context();
        // Create a float tensor and try accessing as int
        let attr =
            DenseElementsAttribute::f32_values(f32_tensor_type(&context, 2), &[1.0, 2.0]).unwrap();
        assert!(matches!(
            attr.i32_element(0),
            Err(Error::ElementExpected { .. })
        ));
        // Create an int tensor and try accessing as float
        let attr2 =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 2), &[1, 2]).unwrap();
        assert!(matches!(
            attr2.f32_element(0),
            Err(Error::ElementExpected { .. })
        ));
    }

    #[test]
    fn fail_to_create_values_with_wrong_count() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 64), &[1, 2]).unwrap_err(),
            Error::CountMismatch {
                name: "dense element",
                expected: 64,
                actual: 2
            }
        );
    }

    #[test]
    fn fail_to_create_values_with_wrong_element_type() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::i64_values(i32_tensor_type(&context, 2), &[1, 2]).unwrap_err(),
            Error::ElementExpected {
                r#type: "i64",
                value: "tensor<2xi32>".into()
            }
        );
    }

    #[test]
    fn fail_to_create_values_with_dynamic_shape() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::i32_values(
                Type::parse(&context, "tensor<?xi32>").unwrap(),
                &[1]
            )
            .unwrap_err(),
            Error::TypeExpected("statically shaped", "tensor<?xi32>".into())
        );
    }

    #[test]
    fn fail_to_create_values_with_negative_dimension() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, u64::MAX), &[1])
                .unwrap_err(),
            Error::TypeExpected("countable", "tensor<-1xi32>".into())
        );
    }

    #[test]
    fn fail_to_create_bf16_values_with_wrong_count() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::bf16_values(
                Type::parse(&context, "tensor<4xbf16>").unwrap(),
                &[0x3f80, 0xc000]
            )
            .unwrap_err(),
            Error::CountMismatch {
                name: "dense element",
                expected: 4,
                actual: 2
            }
        );
    }

    #[test]
    fn fail_to_create_bf16_values_with_wrong_element_type() {
        let context = create_test_context();

        for r#type in ["tensor<2xf16>", "tensor<2xf32>", "tensor<2xi16>"] {
            assert_eq!(
                DenseElementsAttribute::bf16_values(
                    Type::parse(&context, r#type).unwrap(),
                    &[0x3f80, 0xc000]
                )
                .unwrap_err(),
                Error::ElementExpected {
                    r#type: "bf16",
                    value: r#type.into()
                }
            );
        }
    }

    #[test]
    fn fail_to_create_f16_values_with_wrong_count() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::f16_values(
                Type::parse(&context, "tensor<4xf16>").unwrap(),
                &[0x3c00, 0xc000]
            )
            .unwrap_err(),
            Error::CountMismatch {
                name: "dense element",
                expected: 4,
                actual: 2
            }
        );
    }

    #[test]
    fn fail_to_create_f16_values_with_wrong_element_type() {
        let context = create_test_context();

        for r#type in ["tensor<2xbf16>", "tensor<2xf32>", "tensor<2xi16>"] {
            assert_eq!(
                DenseElementsAttribute::f16_values(
                    Type::parse(&context, r#type).unwrap(),
                    &[0x3c00, 0xc000]
                )
                .unwrap_err(),
                Error::ElementExpected {
                    r#type: "f16",
                    value: r#type.into()
                }
            );
        }
    }

    #[test]
    fn fail_to_create_splat_with_overflowing_element_count() {
        let context = create_test_context();
        let r#type =
            RankedTensorType::new(&[2, 1 << 62], IntegerType::new(&context, 32).into(), None)
                .into();

        assert_eq!(
            DenseElementsAttribute::i32_splat(r#type, 1).unwrap_err(),
            Error::TypeExpected("countable", r#type.to_string())
        );
    }

    #[test]
    fn fail_to_create_strings_with_integer_element_type() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::string_values(
                Type::parse(&context, "tensor<1xi8>").unwrap(),
                &[StringRef::new("foo")]
            )
            .unwrap_err(),
            Error::ElementExpected {
                r#type: "string",
                value: "tensor<1xi8>".into()
            }
        );
    }

    #[test]
    fn fail_to_create_strings_with_index_element_type() {
        let context = create_test_context();
        let r#type = Type::parse(&context, "tensor<1xindex>").unwrap();

        assert_eq!(
            DenseElementsAttribute::string_values(r#type, &[StringRef::new("foo")]).unwrap_err(),
            Error::ElementExpected {
                r#type: "string",
                value: r#type.to_string()
            }
        );
    }

    #[test]
    fn fail_to_create_strings_with_float_element_type() {
        let context = create_test_context();
        let r#type = Type::parse(&context, "tensor<1xf32>").unwrap();

        assert_eq!(
            DenseElementsAttribute::string_values(r#type, &[StringRef::new("foo")]).unwrap_err(),
            Error::ElementExpected {
                r#type: "string",
                value: r#type.to_string()
            }
        );
    }

    #[test]
    fn fail_to_create_strings_with_complex_element_type() {
        let context = create_test_context();
        // spell-checker: disable-next-line
        let r#type = Type::parse(&context, "tensor<1xcomplex<f32>>").unwrap();

        assert_eq!(
            DenseElementsAttribute::string_values(r#type, &[StringRef::new("foo")]).unwrap_err(),
            Error::ElementExpected {
                r#type: "string",
                value: r#type.to_string()
            }
        );
    }

    #[test]
    fn fail_to_create_with_wrong_attribute() {
        let context = create_test_context();
        let attribute = IntegerAttribute::new(IntegerType::new(&context, 64).into(), 1).into();

        assert_eq!(
            DenseElementsAttribute::new(
                Type::parse(&context, "tensor<1xi8>").unwrap(),
                &[attribute]
            )
            .unwrap_err(),
            Error::AttributeExpected("dense element", attribute.to_string())
        );
    }

    #[test]
    fn fail_to_create_with_string_for_dialect_element_type() {
        let context = create_test_context();
        let r#type = Type::parse(&context, "tensor<1x!tosa.mxint8>").unwrap();
        let attribute = StringAttribute::new(&context, "foo").into();
        let error = Error::ElementExpected {
            r#type: "string",
            value: r#type.to_string(),
        };

        assert_eq!(
            DenseElementsAttribute::new(r#type, &[attribute]).unwrap_err(),
            error
        );
        assert_eq!(
            DenseElementsAttribute::splat(r#type, attribute).unwrap_err(),
            error
        );
    }

    #[test]
    fn fail_to_create_splat_with_wrong_element_type() {
        let context = create_test_context();

        assert_eq!(
            DenseElementsAttribute::f32_splat(i32_tensor_type(&context, 4), 1.0).unwrap_err(),
            Error::ElementExpected {
                r#type: "f32",
                value: "tensor<4xi32>".into()
            }
        );
    }

    #[test]
    fn fail_to_create_u8_splat_with_wrong_element_type() {
        let context = create_test_context();

        for r#type in ["tensor<4xsi8>", "tensor<4xi16>"] {
            assert_eq!(
                DenseElementsAttribute::u8_splat(Type::parse(&context, r#type).unwrap(), 1)
                    .unwrap_err(),
                Error::ElementExpected {
                    r#type: "u8",
                    value: r#type.into()
                }
            );
        }
    }

    #[test]
    fn fail_to_create_from_raw_buffer_with_wrong_size() {
        let context = create_test_context();

        assert!(
            DenseElementsAttribute::raw_buffer(i32_tensor_type(&context, 4), &[0; 3]).is_none()
        );
    }

    #[test]
    fn fail_to_create_from_raw_buffer_with_overflowing_storage_size() {
        let context = create_test_context();

        assert!(
            DenseElementsAttribute::raw_buffer(
                i64_tensor_type(&context, (1 << 61) + 2),
                &[1i64, 2].map(i64::to_ne_bytes).concat()
            )
            .is_none()
        );
    }

    #[test]
    fn fail_to_create_from_raw_buffer_with_dynamic_shape() {
        let context = create_test_context();

        assert!(
            DenseElementsAttribute::raw_buffer(
                Type::parse(&context, "tensor<?xi8>").unwrap(),
                &[1]
            )
            .is_none()
        );
    }

    #[test]
    fn fail_to_create_from_raw_buffer_with_opaque_element_type() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert!(
            DenseElementsAttribute::raw_buffer(
                Type::parse(&context, "tensor<1x!foo.string>").unwrap(),
                &[0]
            )
            .is_none()
        );
    }

    #[test]
    fn fail_to_get_element_with_out_of_bounds_index() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_values(
            Type::parse(&context, "tensor<2x3xi32>").unwrap(),
            &[1, 2, 3, 4, 5, 6],
        )
        .unwrap();

        for (index, position) in [([2, 0], 0), ([0, 3], 1), ([u64::MAX, 0], 0)] {
            assert_eq!(
                attribute.element(&index),
                Err(Error::PositionOutOfBounds {
                    name: "dense element index",
                    value: attribute.to_string(),
                    index: position,
                })
            );
        }
    }

    #[test]
    fn fail_to_get_element_with_index_of_wrong_rank() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_values(
            Type::parse(&context, "tensor<2x3xi32>").unwrap(),
            &[1, 2, 3, 4, 5, 6],
        )
        .unwrap();

        for index in [&[][..], &[0], &[0, 0, 0]] {
            assert_eq!(
                attribute.element(index),
                Err(Error::CountMismatch {
                    name: "dense element index",
                    expected: 2,
                    actual: index.len(),
                })
            );
        }
    }

    #[test]
    fn fail_to_get_element_of_rank_0_values() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(Type::parse(&context, "tensor<i32>").unwrap(), &[5])
                .unwrap();

        assert_eq!(
            attribute.element(&[1]),
            Err(Error::PositionOutOfBounds {
                name: "dense element index",
                value: attribute.to_string(),
                index: 0,
            })
        );
        assert_eq!(
            attribute.element(&[0, 0]),
            Err(Error::CountMismatch {
                name: "dense element index",
                expected: 0,
                actual: 2,
            })
        );
    }

    #[test]
    fn fail_to_get_element_with_zero_size_dimension() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_values(
            Type::parse(&context, "tensor<0x3xi32>").unwrap(),
            &[],
        )
        .unwrap();

        assert_eq!(
            attribute.element(&[0, 0]),
            Err(Error::PositionOutOfBounds {
                name: "dense element index",
                value: attribute.to_string(),
                index: 0,
            })
        );
    }

    #[test]
    fn fail_to_get_element_of_wrong_width() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i8_values(
            Type::parse(&context, "tensor<4xi8>").unwrap(),
            &[1, 2, 3, 4],
        )
        .unwrap();

        assert_eq!(
            attribute.i64_element(3),
            Err(Error::ElementExpected {
                r#type: "i64",
                value: attribute.to_string()
            })
        );
    }

    #[test]
    fn fail_to_get_string_element_of_integers() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 2), &[1, 2]).unwrap();

        assert_eq!(
            attribute.string_element(0),
            Err(Error::ElementExpected {
                r#type: "string",
                value: attribute.to_string()
            })
        );
    }

    #[test]
    fn fail_to_get_string_element_of_dialect_elements() {
        let context = create_test_context();
        let attribute = mxint8_elements(&context);

        assert_eq!(
            attribute.string_element(0),
            Err(Error::ElementExpected {
                r#type: "string",
                value: attribute.to_string()
            })
        );
    }

    #[test]
    fn fail_to_get_string_splat_value_of_dialect_elements() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::try_from(
            Attribute::parse(&context, "dense<tensor<4x!tosa.mxint8> : 65 : i8>").unwrap(),
        )
        .unwrap();

        assert_eq!(
            attribute.string_splat_value(),
            Err(Error::ElementExpected {
                r#type: "string",
                value: attribute.to_string()
            })
        );
    }

    #[test]
    fn fail_to_get_string_splat_value_of_non_splat() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let attribute = DenseElementsAttribute::string_values(
            Type::parse(&context, "tensor<2x!foo.string>").unwrap(),
            &[StringRef::new("foo"), StringRef::new("bar")],
        )
        .unwrap();

        assert_eq!(
            attribute.string_splat_value(),
            Err(Error::AttributeExpected(
                "splat dense elements",
                attribute.to_string()
            ))
        );
    }

    #[test]
    fn fail_to_get_splat_value_of_non_splat() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 2), &[1, 2]).unwrap();

        assert_eq!(
            attribute.splat_value().unwrap_err(),
            Error::AttributeExpected("splat dense elements", attribute.to_string())
        );
        assert_eq!(
            attribute.i32_splat_value(),
            Err(Error::AttributeExpected(
                "splat dense elements",
                attribute.to_string()
            ))
        );
    }

    #[test]
    fn fail_to_get_splat_value_of_wrong_type() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::i32_splat(i32_tensor_type(&context, 2), 1).unwrap();

        assert_eq!(
            attribute.f32_splat_value(),
            Err(Error::ElementExpected {
                r#type: "f32",
                value: attribute.to_string()
            })
        );
    }

    #[test]
    fn fail_to_get_u8_splat_value_of_non_splat() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::u8_values(
            Type::parse(&context, "tensor<2xui8>").unwrap(),
            &[1, 2],
        )
        .unwrap();

        assert_eq!(
            attribute.u8_splat_value(),
            Err(Error::AttributeExpected(
                "splat dense elements",
                attribute.to_string()
            ))
        );
    }

    #[test]
    fn fail_to_get_u8_splat_value_of_signed_integers() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i8_splat(Type::parse(&context, "tensor<2xsi8>").unwrap(), -1)
                .unwrap();

        assert_eq!(
            attribute.u8_splat_value(),
            Err(Error::ElementExpected {
                r#type: "u8",
                value: attribute.to_string()
            })
        );
    }

    #[test]
    fn fail_to_reshape_with_different_count() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 6), &[1, 2, 3, 4, 5, 6])
                .unwrap();

        assert_eq!(
            attribute
                .reshape(Type::parse(&context, "tensor<2x2xi32>").unwrap())
                .unwrap_err(),
            Error::CountMismatch {
                name: "dense element",
                expected: 6,
                actual: 4
            }
        );
    }

    #[test]
    fn fail_to_reshape_into_overflowing_shape() {
        let context = create_test_context();
        let r#type = RankedTensorType::new(
            &[4, (1 << 62) + 1],
            IntegerType::new(&context, 32).into(),
            None,
        )
        .into();

        assert_eq!(
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 4), &[1, 2, 3, 4])
                .unwrap()
                .reshape(r#type)
                .unwrap_err(),
            Error::TypeExpected("countable", r#type.to_string())
        );
    }

    #[test]
    fn fail_to_reshape_with_different_element_type() {
        let context = create_test_context();
        let attribute =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 2), &[1, 2]).unwrap();

        assert_eq!(
            attribute.reshape(f32_tensor_type(&context, 2)).unwrap_err(),
            Error::ElementExpected {
                r#type: "the same",
                value: "tensor<2xf32>".into()
            }
        );
    }

    #[test]
    fn fail_to_reshape_strings() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let r#type = Type::parse(&context, "tensor<1x!foo.string>").unwrap();
        let attribute =
            DenseElementsAttribute::string_values(r#type, &[StringRef::new("foo")]).unwrap();

        assert_eq!(
            attribute.reshape(r#type).unwrap_err(),
            Error::AttributeExpected("numeric dense elements", attribute.to_string())
        );
    }

    #[test]
    fn fail_to_get_raw_data_of_strings() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);
        let attribute = DenseElementsAttribute::string_values(
            Type::parse(&context, "tensor<1x!foo.string>").unwrap(),
            &[StringRef::new("foo")],
        )
        .unwrap();

        assert_eq!(
            attribute.raw_data(),
            Err(Error::AttributeExpected(
                "numeric dense elements",
                attribute.to_string()
            ))
        );
    }

    #[test]
    fn try_from_accepts_its_own_kind() {
        let context = create_test_context();
        let attribute: Attribute =
            DenseElementsAttribute::i32_values(i32_tensor_type(&context, 3), &[1, 2, 3])
                .unwrap()
                .into();

        assert!(DenseElementsAttribute::try_from(attribute).is_ok());
    }

    #[test]
    fn try_from_accepts_parsed_values() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::try_from(
            Attribute::parse(&context, "dense<[1, 2, 3]> : tensor<3xi32>").unwrap(),
        )
        .unwrap();

        assert!(!attribute.is_splat());
        assert_eq!(attribute.i32_element(2), Ok(3));
    }

    #[test]
    fn try_from_accepts_parsed_splat_of_large_shape() {
        let context = create_test_context();
        let attribute = DenseElementsAttribute::try_from(
            Attribute::parse(
                &context,
                &format!("dense<1> : {}", i32_tensor_type(&context, 1 << 62)),
            )
            .unwrap(),
        )
        .unwrap();

        assert!(attribute.is_splat());
        assert_eq!(attribute.len() as u64, 1 << 62);
        assert_eq!(attribute.i32_element(attribute.len() - 1), Ok(1));
    }

    #[test]
    fn try_from_accepts_parsed_strings() {
        let context = create_test_context();
        context.set_allow_unregistered_dialects(true);

        assert_eq!(
            DenseElementsAttribute::try_from(
                Attribute::parse(&context, r#"dense<["a", "b"]> : tensor<2x!foo.string>"#).unwrap()
            )
            .unwrap()
            .len(),
            2
        );
    }

    #[test]
    fn try_from_accepts_parsed_empty_values() {
        let context = create_test_context();

        assert!(
            DenseElementsAttribute::try_from(
                Attribute::parse(&context, "dense<[]> : tensor<0xi32>").unwrap()
            )
            .unwrap()
            .is_empty()
        );
    }

    #[test]
    fn try_from_rejects_another_kind() {
        let context = create_test_context();
        let attribute = Attribute::unit(&context);

        assert!(DenseElementsAttribute::try_from(attribute).is_err());
    }

    #[test]
    fn try_from_rejects_overflowing_storage_size() {
        let context = create_test_context();
        let r#type = RankedTensorType::new(&[2, (1 << 57) + 1], Type::float64(&context), None);

        assert_eq!(
            DenseElementsAttribute::try_from(
                Attribute::parse(
                    &context,
                    &format!(r#"dense<"0x41414141414141414242424242424242"> : {type}"#)
                )
                .unwrap()
            )
            .unwrap_err(),
            Error::TypeExpected("countable", r#type.to_string())
        );
    }

    #[test]
    fn try_from_rejects_overflowing_element_count() {
        let context = create_test_context();
        let r#type =
            RankedTensorType::new(&[1 << 62, 4], IntegerType::new(&context, 32).into(), None);

        assert_eq!(
            DenseElementsAttribute::try_from(
                Attribute::parse(&context, &format!("dense<1> : {type}")).unwrap()
            )
            .unwrap_err(),
            Error::TypeExpected("countable", r#type.to_string())
        );
    }
}
