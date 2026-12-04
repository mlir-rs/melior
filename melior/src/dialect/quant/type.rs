//! `quant` types.

mod any_quantized;
mod calibrated_quantized;
mod uniform_quantized;
mod uniform_quantized_per_axis;
mod uniform_quantized_sub_channel;

pub use self::{
    any_quantized::AnyQuantizedType, calibrated_quantized::CalibratedQuantizedType,
    uniform_quantized::UniformQuantizedType,
    uniform_quantized_per_axis::UniformQuantizedPerAxisType,
    uniform_quantized_sub_channel::UniformQuantizedSubChannelType,
};
