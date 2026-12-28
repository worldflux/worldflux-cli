#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.is_empty() {
        return;
    }
    let dtype = (data[0] % 32) as i32;
    let payload = &data[1..];
    let _ = worldflux_core::count_nonfinite_weights(dtype, payload);
});
