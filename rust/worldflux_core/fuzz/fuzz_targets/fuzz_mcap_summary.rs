#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let parsed = worldflux_core::mcap_summary_json(data);
    let mut ptr = std::ptr::null_mut();
    let mut len = 0;
    // SAFETY: data stays live and the output slots are separate. Free the
    // returned allocation once, including on iterations with embedded NULs.
    let rc = unsafe { worldflux_core::wf_mcap_summary_json(data.as_ptr(), data.len(), &mut ptr, &mut len) };
    if let Ok(json) = parsed {
        assert_eq!(rc, worldflux_core::WF_OK);
        assert!(!ptr.is_null());
        assert_eq!(len, json.len());
        unsafe {
            assert_eq!(std::slice::from_raw_parts(ptr, len), json.as_bytes());
            worldflux_core::wf_free_buffer(ptr, len);
        }
        assert!(json.contains("\"engine\":\"worldflux-core-rust\""));
    } else {
        assert_eq!(rc, worldflux_core::WF_ERR_INVALID_INPUT);
        assert!(ptr.is_null() && len == 0);
    }
});
