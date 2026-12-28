#![no_main]
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = worldflux_core::abi_v3::decode_cdr_joint_trajectory_json(data);
    let _ = worldflux_core::abi_v3::decode_cdr_joint_state_json(data);
    let _ = worldflux_core::abi_v3::walk_mcap_chunk_ros2_json(
        data,
        &[1, 2, 3, 4, 5],
        &[1, 2, 3, 4, 5],
        256,
    );
});
