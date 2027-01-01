#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let dtype = (data[0] % 32) as i32;
    let payload = &data[1..];
    let count = worldflux_core::count_nonfinite_weights(dtype, payload);
    // SAFETY: payload is borrowed and remains live and immutable for the call.
    let ffi = unsafe { worldflux_core::wf_count_nonfinite_weights(dtype, payload.as_ptr(), payload.len()) };
    assert_eq!(ffi, count as i64);
    assert!(count <= payload.len());
});
