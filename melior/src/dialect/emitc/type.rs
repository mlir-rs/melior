//! `emitc` types.

mod array;
mod l_value;
mod opaque;
mod pointer;
mod ptr_diff_t;
mod signed_size_t;
mod size_t;

pub use self::{
    array::ArrayType, l_value::LValueType, opaque::OpaqueType, pointer::PointerType,
    ptr_diff_t::PtrDiffTType, signed_size_t::SignedSizeTType, size_t::SizeTType,
};
