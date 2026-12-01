//! Utility functions.

use crate::{
    Error,
    context::Context,
    dialect::DialectRegistry,
    ir::{AffineExpr, Module},
    llvm,
    logical_result::LogicalResult,
    pass,
    string_ref::StringRef,
};
use core::{
    ffi::{CStr, c_void},
    fmt::{self, Formatter},
};
use mlir_sys::{
    MlirStringRef, mlirEnableGlobalDebug, mlirIsCurrentDebugType, mlirIsGlobalDebugEnabled,
    mlirLoadIRDLDialects, mlirParsePassPipeline, mlirRegisterAllDialects,
    mlirRegisterAllLLVMTranslations, mlirRegisterAllPasses, mlirSetGlobalDebugType,
    mlirSetGlobalDebugTypes, mlirSimplifyAffineExpr, mlirTranslateModuleToLLVMIR,
};
use std::sync::Once;

/// Registers all dialects to a dialect registry.
pub fn register_all_dialects(registry: &DialectRegistry) {
    unsafe { mlirRegisterAllDialects(registry.to_raw()) }
}

/// Register all translations from other dialects to the `llvm` dialect.
pub fn register_all_llvm_translations(context: &Context) {
    unsafe { mlirRegisterAllLLVMTranslations(context.to_raw()) }
}

/// Register all passes.
pub fn register_all_passes() {
    static ONCE: Once = Once::new();

    // Multiple calls of `mlirRegisterAllPasses` seems to cause double free.
    ONCE.call_once(|| unsafe { mlirRegisterAllPasses() });
}

/// Parses a pass pipeline.
pub fn parse_pass_pipeline(manager: pass::OperationPassManager, source: &str) -> Result<(), Error> {
    let mut error_message = None;

    let result = LogicalResult::from_raw(unsafe {
        mlirParsePassPipeline(
            manager.to_raw(),
            StringRef::new(source).to_raw(),
            Some(handle_parse_error),
            &mut error_message as *mut _ as *mut _,
        )
    });

    if result.is_success() {
        Ok(())
    } else {
        Err(Error::ParsePassPipeline(error_message.unwrap_or_else(
            || "failed to parse error message in UTF-8".into(),
        )))
    }
}

/// Loads all IRDL dialects in the provided module, registering the dialects in
/// the module's associated context.
pub fn load_irdl_dialects(module: &Module) -> bool {
    unsafe { mlirLoadIRDLDialects(module.to_raw()).value == 1 }
}

/// Translates a module into LLVM IR. Translations of the dialects used in the
/// module must be registered in its context beforehand.
pub fn translate_module_to_llvm_ir<'c>(
    module: &Module,
    context: &'c llvm::Context,
) -> Result<llvm::Module<'c>, Error> {
    unsafe {
        llvm::Module::from_option_raw(mlirTranslateModuleToLLVMIR(
            module.as_operation().to_raw(),
            context.to_raw(),
        ))
    }
    .ok_or(Error::TranslateToLlvmIr)
}

/// Simplifies an affine expression with `num_dims` dimensions and
/// `num_symbols` symbols.
///
/// # Safety
///
/// Dimension and symbol positions in the expression must be less than
/// `num_dims` and `num_symbols`. The sum of `num_dims`, `num_symbols` and the
/// number of local variables that MLIR adds for modulo, division and
/// non-constant multiplication terms while flattening the expression and
/// expressions derived from it must be less than `u32::MAX`. Integer
/// arithmetic that MLIR performs on coefficients and constants while flattening
/// and simplifying the expression must not overflow `i64`.
// TODO Make this safe when MLIR checks expressions while flattening them.
pub unsafe fn simplify_affine_expression<'c>(
    expression: AffineExpr<'c>,
    num_dims: usize,
    num_symbols: usize,
) -> AffineExpr<'c> {
    unsafe {
        AffineExpr::from_raw(mlirSimplifyAffineExpr(
            expression.to_raw(),
            num_dims as u32,
            num_symbols as u32,
        ))
    }
}

/// Sets the global debug flag.
///
/// Most debug output is compiled out of LLVM built without assertions.
///
/// # Safety
///
/// No other threads may access the global debug state at the same time,
/// including MLIR and LLVM running in them.
pub unsafe fn enable_global_debug(enabled: bool) {
    unsafe { mlirEnableGlobalDebug(enabled) }
}

/// Returns `true` if the global debug flag is set.
pub fn is_global_debug_enabled() -> bool {
    unsafe { mlirIsGlobalDebugEnabled() }
}

/// Sets a current debug type.
///
/// This function does nothing with LLVM built without assertions.
///
/// # Safety
///
/// No other threads may access the global debug state at the same time,
/// including MLIR and LLVM running in them.
pub unsafe fn set_global_debug_type(r#type: &CStr) {
    unsafe { mlirSetGlobalDebugType(r#type.as_ptr()) }
}

/// Sets current debug types.
///
/// This function does nothing with LLVM built without assertions.
///
/// # Safety
///
/// No other threads may access the global debug state at the same time,
/// including MLIR and LLVM running in them.
pub unsafe fn set_global_debug_types(types: &[&CStr]) {
    unsafe {
        mlirSetGlobalDebugTypes(
            types
                .iter()
                .map(|r#type| r#type.as_ptr())
                .collect::<Vec<_>>()
                .as_mut_ptr(),
            types.len() as isize,
        )
    }
}

/// Returns `true` if a debug type is current.
///
/// This function always returns `false` with LLVM built without assertions.
pub fn is_current_debug_type(r#type: &CStr) -> bool {
    unsafe { mlirIsCurrentDebugType(r#type.as_ptr()) }
}

unsafe extern "C" fn handle_parse_error(raw_string: MlirStringRef, data: *mut c_void) {
    unsafe {
        let string = StringRef::from_raw(raw_string);
        let data = &mut *(data as *mut Option<String>);

        if let Some(message) = data {
            message.extend(string.as_str())
        } else {
            *data = string.as_str().map(String::from).ok();
        }
    }
}

pub(crate) unsafe extern "C" fn print_callback(string: MlirStringRef, data: *mut c_void) {
    let (formatter, result) = unsafe { &mut *(data as *mut (&mut Formatter, fmt::Result)) };

    if result.is_err() {
        return;
    }

    *result = (|| {
        write!(
            formatter,
            "{}",
            unsafe { StringRef::from_raw(string) }
                .as_str()
                .map_err(|_| fmt::Error)?
        )
    })();
}

pub(crate) unsafe extern "C" fn print_string_callback(string: MlirStringRef, data: *mut c_void) {
    let (writer, result) = unsafe { &mut *(data as *mut (String, Result<(), Error>)) };

    if result.is_err() {
        return;
    }

    *result = (|| {
        writer.push_str(unsafe { StringRef::from_raw(string) }.as_str()?);

        Ok(())
    })();
}

pub(crate) unsafe extern "C" fn collect_bytes_callback(string: MlirStringRef, data: *mut c_void) {
    let bytes = unsafe { &mut *(data as *mut Vec<u8>) };
    let slice = unsafe { core::slice::from_raw_parts(string.data as *const u8, string.length) };

    bytes.extend_from_slice(slice);
}

#[cfg(test)]
mod tests {
    use crate::{ir::Location, test::create_test_context};

    use super::*;

    #[test]
    fn register_dialects() {
        let registry = DialectRegistry::new();

        register_all_dialects(&registry);
    }

    #[test]
    fn register_dialects_twice() {
        let registry = DialectRegistry::new();

        register_all_dialects(&registry);
        register_all_dialects(&registry);
    }

    #[test]
    fn register_llvm_translations() {
        let context = Context::new();

        register_all_llvm_translations(&context);
    }

    #[test]
    fn register_llvm_translations_twice() {
        let context = Context::new();

        register_all_llvm_translations(&context);
        register_all_llvm_translations(&context);
    }

    #[test]
    fn register_passes() {
        register_all_passes();
    }

    #[test]
    fn register_passes_twice() {
        register_all_passes();
        register_all_passes();
    }

    #[test]
    fn register_passes_many_times() {
        for _ in 0..1000 {
            register_all_passes();
        }
    }

    #[test]
    fn test_load_irdl_dialects() {
        let context = Context::new();
        let module = Module::new(Location::unknown(&context));

        assert!(load_irdl_dialects(&module));
    }

    #[test]
    fn translate_module() {
        let context = create_test_context();
        let module = Module::parse(
            &context,
            "llvm.func @main() -> i32 { %0 = llvm.mlir.constant(42 : i32) : i32 llvm.return %0 : i32 }",
        )
        .unwrap();
        let llvm_context = llvm::Context::new();

        insta::assert_snapshot!(translate_module_to_llvm_ir(&module, &llvm_context).unwrap());
    }

    #[test]
    fn fail_to_translate_module() {
        let context = create_test_context();
        let module = Module::parse(&context, "func.func @main() { return }").unwrap();

        assert_eq!(
            translate_module_to_llvm_ir(&module, &llvm::Context::new()).unwrap_err(),
            Error::TranslateToLlvmIr
        );
    }

    #[test]
    fn simplify_expression() {
        let context = Context::new();
        let dim = AffineExpr::dim(&context, 0);
        let other_dim = AffineExpr::dim(&context, 1);

        assert_eq!(
            unsafe {
                simplify_affine_expression(
                    dim * AffineExpr::constant(&context, 2)
                        + other_dim
                        + dim * AffineExpr::constant(&context, -2),
                    2,
                    0,
                )
            },
            other_dim
        );
    }

    #[test]
    fn simplify_expression_with_extra_inputs() {
        let context = Context::new();
        let expression = AffineExpr::dim(&context, 0) + AffineExpr::symbol(&context, 0);

        assert_eq!(
            unsafe { simplify_affine_expression(expression, 3, 4) },
            expression
        );
    }
}
