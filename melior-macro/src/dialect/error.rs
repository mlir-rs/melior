mod ods;

pub use self::ods::OdsError;
use core::fmt;
use proc_macro::TokenStream;
use proc_macro2::Span;
use tblgen::{SourceInfo, error::SourceError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error(transparent)]
    Format(#[from] fmt::Error),
    #[error("invalid identifier: {0}")]
    InvalidIdentifier(String),
    #[error("invalid ODS input: {0}")]
    Ods(#[from] SourceError<OdsError>),
    #[error("failed to parse TableGen source: {0}")]
    Parse(tblgen::Error),
    #[error("failed to parse macro input: {0}")]
    Syn(#[from] syn::Error),
    #[error("invalid ODS input: {0}")]
    TableGen(#[from] tblgen::Error),
}

impl Error {
    pub fn add_source_info(self, info: SourceInfo) -> Self {
        match self {
            Self::TableGen(error) => error.add_source_info(info).into(),
            Self::Ods(error) => error.add_source_info(info).into(),
            Self::Parse(error) => Self::Parse(error.add_source_info(info)),
            Self::Format(_) | Self::InvalidIdentifier(_) | Self::Syn(_) => self,
        }
    }

    pub fn to_compile_error(&self) -> TokenStream {
        if let Self::Syn(error) = self {
            error.to_compile_error().into()
        } else {
            syn::Error::new(Span::call_site(), self)
                .to_compile_error()
                .into()
        }
    }
}
