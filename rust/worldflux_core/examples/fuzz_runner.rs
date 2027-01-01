//! Portable zero-dependency continuous fuzz stress runner (stable Rust).
//! Exercises MCAP summary, non-finite weight scanner, kinematics ABI v2 & v3,
//! pure-Rust SHA-256, CDR decoders, and MCAP chunk ROS 2 walker with deterministic
//! mutations and invariant checks.
//!
//! Usage:
//!   cargo run --release --example fuzz_runner -- --seed 20261228 --iters 200000

use std::env;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;
use worldflux_core::abi_v3::{
    decode_cdr_joint_state, decode_cdr_joint_state_json, decode_cdr_joint_trajectory_json,
    lerobot_kinematics_json, sha256_bytes, walk_mcap_chunk_ros2_json, write_joint_state_json,
    SCHEMA_JOINT_STATE, SCHEMA_JOINT_TRAJECTORY,
    SCHEMA_ODOMETRY, SCHEMA_TWIST, SCHEMA_TWIST_STAMPED,
};
use worldflux_core::{audit_kinematics_f64_bytes, count_nonfinite_weights, mcap_summary_json};

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        if upper == 0 {
            return 0;
        }
        (self.next_u64() as usize) % upper
    }

    fn fill_bytes(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }

    fn mutate(&mut self, seed: &[u8], out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(seed);
        let ops = 1 + self.gen_range(6);
        for _ in 0..ops {
            match self.gen_range(6) {
                0 if !out.is_empty() => {
                    let i = self.gen_range(out.len());
                    out[i] ^= 1u8 << (self.gen_range(8) as u32);
                }
                1 if !out.is_empty() => {
                    let i = self.gen_range(out.len());
                    out[i] = self.next_u64() as u8;
                }
                2 if !out.is_empty() => {
                    let i = self.gen_range(out.len());
                    let choices = [0x00u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF];
                    out[i] = choices[self.gen_range(choices.len())];
                }
                3 if out.len() > 1 => {
                    let new_len = self.gen_range(out.len());
                    out.truncate(new_len);
                }
                4 if out.len() < 4096 => {
                    let extra = 1 + self.gen_range(32);
                    let start = out.len();
                    out.resize(start + extra, 0);
                    self.fill_bytes(&mut out[start..]);
                }
                _ if out.len() >= 4 => {
                    let i = self.gen_range(out.len() - 3);
                    let vals = [0u32, 1, 0xFFFF_FFFF, 0x7F80_0000, 0x7FC0_0000];
                    let bytes = vals[self.gen_range(vals.len())].to_le_bytes();
                    out[i..i + 4].copy_from_slice(&bytes);
                }
                _ => {}
            }
        }
    }
}

fn seed_valid_mcap() -> Vec<u8> {
    const MAGIC: &[u8; 8] = b"\x89MCAP0\r\n";
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    // Header (0x01)
    let mut hp = Vec::new();
    hp.extend_from_slice(&4u32.to_le_bytes());
    hp.extend_from_slice(b"ros2");
    hp.extend_from_slice(&3u32.to_le_bytes());
    hp.extend_from_slice(b"lib");
    b.push(0x01);
    b.extend_from_slice(&(hp.len() as u64).to_le_bytes());
    b.extend_from_slice(&hp);
    // Data End (0x0F)
    b.push(0x0F);
    b.extend_from_slice(&4u64.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    // Summary: Channel (0x04) + Statistics (0x0B)
    let sum_start = b.len() as u64;
    let mut cp = Vec::new();
    cp.extend_from_slice(&1u16.to_le_bytes());
    cp.extend_from_slice(&0u16.to_le_bytes());
    cp.extend_from_slice(&5u32.to_le_bytes());
    cp.extend_from_slice(b"/test");
    cp.extend_from_slice(&3u32.to_le_bytes());
    cp.extend_from_slice(b"cdr");
    cp.extend_from_slice(&0u32.to_le_bytes());
    b.push(0x04);
    b.extend_from_slice(&(cp.len() as u64).to_le_bytes());
    b.extend_from_slice(&cp);
    // Footer (0x02)
    let mut fp = Vec::new();
    fp.extend_from_slice(&sum_start.to_le_bytes());
    fp.extend_from_slice(&0u64.to_le_bytes());
    fp.extend_from_slice(&0u32.to_le_bytes());
    b.push(0x02);
    b.extend_from_slice(&(fp.len() as u64).to_le_bytes());
    b.extend_from_slice(&fp);
    b.extend_from_slice(MAGIC);
    b
}

fn seed_joint_traj_cdr() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&1i32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes());
    body.push(0);
    while body.len() % 4 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&3u32.to_le_bytes());
    body.extend_from_slice(b"j1\0");
    while body.len() % 4 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes());
    while body.len() % 8 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&0.5f64.to_le_bytes());
    for _ in 0..3 {
        body.extend_from_slice(&0u32.to_le_bytes());
    }
    body.extend_from_slice(&0i32.to_le_bytes());
    body.extend_from_slice(&50_000_000u32.to_le_bytes());
    let mut cdr = vec![0x00, 0x01, 0x00, 0x00];
    cdr.extend_from_slice(&body);
    cdr
}

fn seed_joint_state_cdr() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&2i32.to_le_bytes());
    body.extend_from_slice(&500u32.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes());
    body.push(0);
    while body.len() % 4 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&3u32.to_le_bytes());
    body.extend_from_slice(b"j0\0");
    while body.len() % 4 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&1u32.to_le_bytes());
    while body.len() % 8 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&1.25f64.to_le_bytes());
    body.extend_from_slice(&1u32.to_le_bytes());
    while body.len() % 8 != 0 {
        body.push(0);
    }
    body.extend_from_slice(&0.1f64.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    let mut cdr = vec![0x00, 0x01, 0x00, 0x00];
    cdr.extend_from_slice(&body);
    cdr
}

fn seed_motion_cdr(kind: u8) -> Vec<u8> {
    let mut cdr = vec![0, 1, 0, 0];
    if kind != SCHEMA_TWIST {
        cdr.extend([0; 8]); // stamp
        cdr.extend([1, 0, 0, 0, 0, 0, 0, 0]); // frame ID and padding
    }
    let words = if kind == SCHEMA_ODOMETRY {
        cdr.extend([1, 0, 0, 0, 0, 0, 0, 0]); // child frame ID
        7 + 36 + 6 + 36
    } else {
        6
    };
    for value in [0.0, -0.0, f64::MAX, f64::NAN, f64::from_bits(1)].into_iter().cycle().take(words) {
        cdr.extend(value.to_le_bytes());
    }
    cdr
}

fn main() {
    let mut seed: u64 = 20261228;
    let mut iters: usize = 200_000;
    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "--seed" => seed = args[i + 1].parse().expect("invalid --seed"),
            "--iters" => iters = args[i + 1].parse().expect("invalid --iters"),
            _ => {}
        }
        i += 2;
    }

    let mut rng = Rng(seed.max(1));
    let mcap_seed = seed_valid_mcap();
    let jt_seed = seed_joint_traj_cdr();
    let js_seed = seed_joint_state_cdr();
    let twist = seed_motion_cdr(SCHEMA_TWIST);
    let stamped = seed_motion_cdr(SCHEMA_TWIST_STAMPED);
    let odometry = seed_motion_cdr(SCHEMA_ODOMETRY);
    let mut buf = Vec::with_capacity(4096);

    let mut mcap_ok: u64 = 0;
    let mut jt_ok: u64 = 0;
    let mut js_ok: u64 = 0;
    let mut chunk_ok: u64 = 0;
    let mut kin_ok: u64 = 0;
    let mut panics: u64 = 0;
    let mut inv_fails: u64 = 0;

    let started = Instant::now();
    for iter in 0..iters {
        let bucket = iter % 5;
        let res = catch_unwind(AssertUnwindSafe(|| {
            match bucket {
                0 => {
                    if iter % 10 == 0 {
                        let len = rng.gen_range(256);
                        buf.resize(len, 0);
                        rng.fill_bytes(&mut buf);
                    } else {
                        rng.mutate(&mcap_seed, &mut buf);
                    }
                    if let Ok(json) = mcap_summary_json(&buf) {
                        mcap_ok += 1;
                        if !json.starts_with('{') || !json.ends_with('}') {
                            inv_fails += 1;
                        }
                    }
                }
                1 => {
                    let dtype = (rng.next_u64() % 32) as i32;
                    let len = rng.gen_range(256);
                    buf.resize(len, 0);
                    rng.fill_bytes(&mut buf);
                    let _ = count_nonfinite_weights(dtype, &buf);
                    let d = sha256_bytes(&buf);
                    if d.len() != 32 {
                        inv_fails += 1;
                    }
                }
                2 => {
                    if iter % 3 == 0 {
                        rng.mutate(&jt_seed, &mut buf);
                    } else {
                        rng.mutate(&js_seed, &mut buf);
                    }
                    if let Ok(j) = decode_cdr_joint_trajectory_json(&buf) {
                        jt_ok += 1;
                        if !j.starts_with('{') || !j.ends_with('}') {
                            inv_fails += 1;
                        }
                    }
                    let direct = decode_cdr_joint_state_json(&buf);
                    let owned = decode_cdr_joint_state(&buf).map(|js| {
                        let mut json = String::new();
                        write_joint_state_json(&mut json, &js);
                        json
                    });
                    if direct != owned {
                        inv_fails += 1;
                    }
                    if let Ok(j) = direct {
                        js_ok += 1;
                        if !j.starts_with('{') || !j.ends_with('}') {
                            inv_fails += 1;
                        }
                    }
                }
                3 => {
                    let mut chunk = Vec::new();
                    chunk.push(0x05);
                    let mut msg = Vec::new();
                    let (cid, seed) = match rng.gen_range(6) {
                        0 => (1u16, &js_seed),
                        1 => (2, &jt_seed),
                        2 => (3, &twist),
                        3 => (4, &stamped),
                        4 => (u16::MAX, &odometry),
                        _ => (0, &js_seed), // unknown channel
                    };
                    msg.extend_from_slice(&cid.to_le_bytes());
                    msg.extend_from_slice(&1u32.to_le_bytes());
                    msg.extend_from_slice(&1000u64.to_le_bytes());
                    msg.extend_from_slice(&1000u64.to_le_bytes());
                    rng.mutate(seed, &mut buf);
                    msg.extend_from_slice(&buf);
                    chunk.extend_from_slice(&(msg.len() as u64).to_le_bytes());
                    chunk.extend_from_slice(&msg);
                    let cids = [1u16, 2, 3, 4, u16::MAX];
                    let kinds = [
                        SCHEMA_JOINT_STATE,
                        SCHEMA_JOINT_TRAJECTORY,
                        SCHEMA_TWIST,
                        SCHEMA_TWIST_STAMPED,
                        SCHEMA_ODOMETRY,
                    ];
                    if let Ok(j) = walk_mcap_chunk_ros2_json(&chunk, &cids, &kinds, 64) {
                        chunk_ok += 1;
                        let fallback = j.contains("\"fb\":true");
                        if !j.starts_with("{\"records\":[") || !j.ends_with("]}")
                            || (cid == 0 && !fallback)
                            || (fallback && j != format!("{{\"records\":[{{\"fb\":true,\"op\":5,\"at\":0,\"len\":{}}}]}}", msg.len()))
                        {
                            inv_fails += 1;
                        }
                    } else {
                        // The MCAP envelope is always valid, only CDR is mutated.
                        inv_fails += 1;
                    }
                }
                _ => {
                    let n_frames = 1 + rng.gen_range(24);
                    let dim = 1 + rng.gen_range(8);
                    buf.resize(n_frames * dim * 8, 0);
                    rng.fill_bytes(&mut buf);
                    let eps = match rng.gen_range(4) {
                        0 => 0.0,
                        1 => 1e-6,
                        2 => 1e-2,
                        _ => -1.0,
                    };
                    let _ = audit_kinematics_f64_bytes(&buf, n_frames, dim, eps);
                    let has_state = vec![0u8; n_frames];
                    let orig_idx: Vec<i64> = (0..n_frames as i64).collect();
                    let episodes = vec![0i64; n_frames];
                    let frame_idx: Vec<i64> = (0..n_frames as i64).collect();
                    let has_fi = vec![1u8; n_frames];
                    let timestamps: Vec<f64> = (0..n_frames).map(|k| k as f64 * 0.05).collect();
                    let has_ts = vec![1u8; n_frames];
                    let cont: Vec<u32> = (0..dim as u32).collect();
                    let scale = if iter % 11 == 0 { 180.0 / std::f64::consts::PI } else { 1.0 };
                    if let Ok(j) = lerobot_kinematics_json(
                        &buf, n_frames, dim, &[], 0, &has_state,
                        &orig_idx, &episodes, &frame_idx, &has_fi,
                        &timestamps, &has_ts, &cont, scale, 1.0,
                    ) {
                        kin_ok += 1;
                        if !j.starts_with('{') || !j.ends_with('}') {
                            inv_fails += 1;
                        }
                    }
                }
            }
        }));
        if res.is_err() {
            panics += 1;
            eprintln!("PANIC at iter={} bucket={}", iter, bucket);
        }
    }

    let elapsed_s = started.elapsed().as_secs_f64();
    println!(
        "RUST_FUZZ_DONE seed={} iters={} elapsed_s={:.2} panics={} invariant_fails={} mcap_ok={} jt_ok={} js_ok={} chunk_ok={} kin_ok={}",
        seed, iters, elapsed_s, panics, inv_fails, mcap_ok, jt_ok, js_ok, chunk_ok, kin_ok
    );
    if panics > 0 || inv_fails > 0 {
        std::process::exit(1);
    }
}
