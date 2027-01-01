#![no_main]
use libfuzzer_sys::fuzz_target;
use worldflux_core::abi_v3::{
    decode_cdr_joint_state_json, decode_cdr_joint_trajectory_json, walk_mcap_chunk_ros2_json,
};

fuzz_target!(|data: &[u8]| {
    let _ = decode_cdr_joint_trajectory_json(data);
    let _ = decode_cdr_joint_state_json(data);
    let _ = walk_mcap_chunk_ros2_json(data, &[1, 2, 3, 4, 5], &[1, 2, 3, 4, 5], 256);

    // Maintain a valid record envelope while mutating CDR. Random MCAP length
    // prefixes almost always fail before reaching the schema-specific decoders.
    // Keep synthetic records small enough that the JSON cap cannot be reached.
    if data.len() > 1024 * 1024 {
        return;
    }
    if let Some((&selector, cdr)) = data.split_first() {
        let mut record = vec![5];
        record.extend((22 + cdr.len() as u64).to_le_bytes());
        record.extend(1u16.to_le_bytes());
        record.extend([0; 20]);
        record.extend(cdr);
        let kind = selector % 5 + 1;
        let limit = [-1, 0, 1][selector as usize % 3];
        let json = walk_mcap_chunk_ros2_json(&record, &[1], &[kind], limit).unwrap();
        assert!(json.starts_with("{\"records\":[{") && json.ends_with("}]}"));
        if limit == 0 {
            assert!(json.contains("\"fb\":true"));
        }
    }
});
