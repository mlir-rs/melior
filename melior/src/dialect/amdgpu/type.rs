//! `amdgpu` types.

mod tdm_base;
mod tdm_descriptor;
mod tdm_gather_base;

pub use self::{
    tdm_base::TdmBaseType, tdm_descriptor::TdmDescriptorType, tdm_gather_base::TdmGatherBaseType,
};
