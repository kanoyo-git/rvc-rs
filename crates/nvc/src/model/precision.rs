unsafe extern "C" {
    fn nvc_enter_autocast(precision: std::ffi::c_int) -> std::ffi::c_int;
    fn nvc_leave_autocast(previous: std::ffi::c_int);
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub(in crate::model) enum Precision {
    Fp32 = 0,
    Bf16 = 2,
}

impl Precision {
    pub(in crate::model) fn run<T>(self, operation: impl FnOnce() -> T) -> T {
        struct Restore(std::ffi::c_int);
        impl Drop for Restore {
            fn drop(&mut self) {
                // The saved mode is restored on the same thread, including on unwind.
                unsafe { nvc_leave_autocast(self.0) };
            }
        }
        let _restore = Restore(unsafe { nvc_enter_autocast(self as i32) });
        operation()
    }
}
