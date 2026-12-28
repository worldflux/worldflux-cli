#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if let Ok(json) = worldflux_core::mcap_summary_json(data) {
        assert!(json.starts_with('{') && json.ends_with('}'));
        assert!(json.contains("\"engine\":\"worldflux-core-rust\""));
    }
});
