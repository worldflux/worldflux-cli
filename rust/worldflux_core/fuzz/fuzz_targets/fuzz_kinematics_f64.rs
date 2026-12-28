#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() < 4 {
        return;
    }
    let dim = (data[0] as usize % 8) + 1;
    let eps = match data[1] % 4 {
        0 => 0.0,
        1 => 1e-6,
        2 => 1e-2,
        _ => -1.0, // must reject cleanly
    };
    let payload = &data[4..];
    let n_frames = payload.len() / (dim * 8);
    let trimmed = &payload[..n_frames * dim * 8];
    let _ = worldflux_core::audit_kinematics_f64_bytes(trimmed, n_frames, dim, eps);
    if n_frames > 0 && n_frames <= 64 {
        let has_state = vec![0u8; n_frames];
        let orig_idx: Vec<i64> = (0..n_frames as i64).collect();
        let episodes = vec![0i64; n_frames];
        let frame_idx: Vec<i64> = (0..n_frames as i64).collect();
        let has_fi = vec![1u8; n_frames];
        let timestamps: Vec<f64> = (0..n_frames).map(|i| i as f64 * 0.05).collect();
        let has_ts = vec![1u8; n_frames];
        let cont: Vec<u32> = (0..dim as u32).collect();
        let _ = worldflux_core::abi_v3::lerobot_kinematics_json(
            trimmed, n_frames, dim,
            &[], 0, &has_state,
            &orig_idx, &episodes, &frame_idx, &has_fi,
            &timestamps, &has_ts, &cont, 1.0, 1.0,
        );
    }
});
