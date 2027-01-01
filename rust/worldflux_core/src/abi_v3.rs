//! ABI v3 zero-dependency kernels:
//! - Pure-Rust FIPS 180-4 SHA-256 (`sha256_bytes`)
//! - Exact IEEE-754 LeRobot kinematics auditor (`lerobot_kinematics_json`)
//! - Strict LE/BE ROS 2 CDR decoders (`JointTrajectory`, `JointState`, `Twist`, `TwistStamped`, `Odometry`)
//! - Single-pass MCAP chunk ROS 2 message walker (`walk_mcap_chunk_ros2_json`)

use super::LimitedJson;
use std::collections::BTreeSet;
use std::fmt::{self, Write};

const MAX_CDR_JOINTS: usize = 2_048;
const MAX_CDR_TRAJ_POINTS: usize = 1_024;
const MAX_CDR_STR_LEN: usize = 1_024;
pub(crate) const CHANNEL_COUNT: usize = u16::MAX as usize + 1;
const MAX_NATIVE_JSON_BYTES: usize = 128 * 1024 * 1024;

// Schema kind codes passed from Python for `walk_mcap_chunk_ros2_json`.
pub const SCHEMA_UNKNOWN: u8 = 0;
pub const SCHEMA_JOINT_STATE: u8 = 1;
pub const SCHEMA_JOINT_TRAJECTORY: u8 = 2;
pub const SCHEMA_TWIST: u8 = 3;
pub const SCHEMA_TWIST_STAMPED: u8 = 4;
pub const SCHEMA_ODOMETRY: u8 = 5;

// ---------------------------------------------------------------------------
// JSON formatting helpers (strict RFC 8259 + exact f64 round-trip)
// ---------------------------------------------------------------------------

fn write_names(out: &mut LimitedJson<'_>, names: impl IntoIterator<Item = impl AsRef<str>>) -> fmt::Result {
    for (i, name) in names.into_iter().enumerate() {
        if i != 0 {
            out.write_char(',')?;
        }
        out.quoted(name.as_ref())?;
    }
    Ok(())
}

/// Keep non-finites tagged for Python and use shortest round-trip notation for
/// extremes (plain Display expands subnormals to hundreds of decimal digits).
struct JsonFloat(f64);

impl fmt::Display for JsonFloat {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        let v = self.0;
        if v == 0.0 {
            out.write_str(if v.is_sign_negative() { "-0.0" } else { "0.0" })
        } else if v.is_finite() {
            fmt::Debug::fmt(&v, out)
        } else if v.is_nan() {
            out.write_str("{\"__nf\":\"nan\"}")
        } else if v.is_sign_positive() {
            out.write_str("{\"__nf\":\"inf\"}")
        } else {
            out.write_str("{\"__nf\":\"-inf\"}")
        }
    }
}

fn write_floats(out: &mut impl Write, vals: impl Iterator<Item = f64>) -> Result<usize, fmt::Error> {
    let mut nonfinite = 0;
    out.write_char('[')?;
    for (i, v) in vals.enumerate() {
        nonfinite += usize::from(!v.is_finite());
        if i != 0 {
            out.write_char(',')?;
        }
        write!(out, "{}", JsonFloat(v))?;
    }
    out.write_char(']')?;
    Ok(nonfinite)
}

#[inline]
fn json_push_f64(out: &mut String, v: f64) {
    let _ = write!(out, "{}", JsonFloat(v));
}

#[inline]
fn r_half_up(x: f64, scale: f64) -> f64 {
    (x * scale + 0.5).floor() / scale
}

// ---------------------------------------------------------------------------
// Pure-Rust FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[inline]
fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for (word, bytes) in w.iter_mut().zip(block.as_chunks::<4>().0) {
        *word = u32::from_be_bytes(*bytes);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }

    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let (blocks, rem) = data.as_chunks::<64>();
    for block in blocks {
        sha256_compress(&mut state, block);
    }
    let mut tail = [0u8; 64];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let bit_len: u64 = (data.len() as u64).wrapping_mul(8);
    if rem.len() >= 56 {
        sha256_compress(&mut state, &tail);
        tail = [0u8; 64];
    }
    tail[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &tail);

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// Exact IEEE-754 LeRobot Kinematics Kernel
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct MotionHistory {
    delta: f64,
    velocity: f64,
    acceleration: f64,
}

#[allow(clippy::too_many_arguments)]
pub fn lerobot_kinematics_json(
    actions_bytes: &[u8],
    n_frames: usize,
    dim: usize,
    states_bytes: &[u8],
    state_dim: usize,
    has_state: &[u8],
    orig_idx: &[i64],
    episodes: &[i64],
    frame_idx: &[i64],
    has_frame_idx: &[u8],
    timestamps: &[f64],
    has_ts: &[u8],
    cont_idx: &[u32],
    action_unit_scale: f64,
    lerobot_ts_scale: f64,
) -> Result<String, &'static str> {
    if !action_unit_scale.is_finite() || action_unit_scale <= 0.0 {
        return Err("action_unit_scale must be finite and > 0");
    }
    if !lerobot_ts_scale.is_finite() || lerobot_ts_scale <= 0.0 {
        return Err("lerobot_ts_scale must be finite and > 0");
    }
    if super::matrix_bytes(n_frames, dim) != Some(actions_bytes.len()) {
        return Err("actions byte length mismatch");
    }
    if super::matrix_bytes(n_frames, state_dim) != Some(states_bytes.len()) {
        return Err("states byte length mismatch");
    }
    if has_state.len() != n_frames
        || orig_idx.len() != n_frames
        || episodes.len() != n_frames
        || frame_idx.len() != n_frames
        || has_frame_idx.len() != n_frames
        || timestamps.len() != n_frames
        || has_ts.len() != n_frames
    {
        return Err("per-frame slice length mismatch");
    }
    if cont_idx.is_empty() && dim > 0 {
        return Err("cont_idx must not be empty when dim > 0");
    }
    // Repeated dimensions must not amplify a tiny matrix into unbounded work.
    if cont_idx.len() > dim {
        return Err("more continuous indices than action dimensions");
    }
    for &c in cont_idx {
        if (c as usize) >= dim {
            return Err("cont_idx out of bounds");
        }
    }

    const EMPTY_KIN_JSON: &str = "{\"transitions_compared\":0,\"state_pairs\":0,\"spike_count\":0,\"max_step_l2\":0.0,\"median_step_l2\":0.0,\"unit_basis_norm_step\":false,\"sign_reversal_rate\":0.0,\"bang_bang_detected\":false,\"stale_runs\":0,\"p99_arm_jerk_rad_s3\":0.0,\"duplicate_frame_pct\":0.0,\"flagged_steps\":[],\"step_series\":[]}";
    if n_frames <= 1 || dim == 0 {
        return Ok(EMPTY_KIN_JSON.to_string());
    }

    let n_cont = cont_idx.len();
    let mut step_deltas: Vec<f64> = Vec::with_capacity(n_frames - 1);
    let mut step_orig_indices: Vec<i64> = Vec::with_capacity(n_frames - 1);
    let mut stale_flagged_indices: Vec<i64> = Vec::new();
    let mut jerk_mags: Vec<f64> = Vec::with_capacity(n_frames - 1);
    let mut duplicate_transitions: u64 = 0;

    let actions = actions_bytes.as_chunks::<8>().0;
    let states = states_bytes.as_chunks::<8>().0;
    let mut history = vec![MotionHistory::default(); n_cont];
    let mut has_prev_vel = false;
    let mut has_prev_acc = false;
    let mut has_prev_delta = false;
    let mut sign_reversal_count: u64 = 0;
    let mut reversal_pairs: u64 = 0;

    let mut stale_run: u64 = 0;
    let mut max_stale_run: u64 = 0;
    let mut transitions_compared: u64 = 0;
    let mut state_pairs_compared: u64 = 0;

    for i in 1..n_frames {
        if episodes[i] != episodes[i - 1] {
            stale_run = 0;
            has_prev_vel = false;
            has_prev_acc = false;
            has_prev_delta = false;
            continue;
        }
        if has_frame_idx[i - 1] != 0
            && has_frame_idx[i] != 0
            && frame_idx[i].checked_sub(frame_idx[i - 1]) != Some(1)
        {
            stale_run = 0;
            has_prev_vel = false;
            has_prev_acc = false;
            has_prev_delta = false;
            continue;
        }
        let has_both_ts = has_ts[i - 1] != 0 && has_ts[i] != 0;
        let raw_dt_sec = if has_both_ts {
            (timestamps[i] - timestamps[i - 1]) / lerobot_ts_scale
        } else {
            f64::NAN
        };
        let non_mono_ts = has_both_ts && raw_dt_sec <= 0.0;
        if has_both_ts && raw_dt_sec > 0.5 {
            stale_run = 0;
            has_prev_vel = false;
            has_prev_acc = false;
            has_prev_delta = false;
            continue;
        }
        let dt = if has_both_ts && !non_mono_ts {
            if raw_dt_sec > 1e-3 { raw_dt_sec } else { 1e-3 }
        } else {
            1.0 / 30.0
        };
        transitions_compared += 1;

        let prev_base = (i - 1) * dim;
        let cur_base = i * dim;
        let mut sum_sq = 0.0f64;
        let mut dot = 0.0;
        let mut jerk_sq = 0.0f64;
        // Each component depends only on its own history. Update it in place
        // so the previous/current vector pairs need no separate buffers.
        for (&column, prev) in cont_idx.iter().zip(&mut history) {
            let j = column as usize;
            let diff = (f64::from_le_bytes(actions[cur_base + j])
                - f64::from_le_bytes(actions[prev_base + j])) / action_unit_scale;
            sum_sq += diff * diff;
            if has_prev_delta {
                dot += prev.delta * diff;
            }
            prev.delta = diff;
            if !non_mono_ts {
                let velocity = diff / dt;
                if has_prev_vel {
                    let acceleration = (velocity - prev.velocity) / dt;
                    if has_prev_acc {
                        let jerk = (acceleration - prev.acceleration) / dt;
                        jerk_sq += jerk * jerk;
                    }
                    prev.acceleration = acceleration;
                }
                prev.velocity = velocity;
            }
        }
        if has_prev_delta {
            reversal_pairs += 1;
            sign_reversal_count += u64::from(dot < 0.0);
        }
        if !non_mono_ts && has_prev_acc {
            jerk_mags.push(jerk_sq.sqrt());
        }
        has_prev_acc = !non_mono_ts && has_prev_vel;
        has_prev_vel = !non_mono_ts;
        has_prev_delta = true;

        let d_act = sum_sq.sqrt();
        step_deltas.push(d_act);
        step_orig_indices.push(orig_idx[i]);
        duplicate_transitions += u64::from(d_act < 1e-6);

        if state_dim > 0 && has_state[i - 1] != 0 && has_state[i] != 0 {
            state_pairs_compared += 1;
            let sprev_base = (i - 1) * state_dim;
            let scur_base = i * state_dim;
            let mut s_sq = 0.0f64;
            for (&prev, &cur) in states[sprev_base..scur_base].iter().zip(&states[scur_base..]) {
                let diff_s = (f64::from_le_bytes(cur) - f64::from_le_bytes(prev)) / action_unit_scale;
                s_sq += diff_s * diff_s;
            }
            let d_st = s_sq.sqrt();
            if d_st < 1e-6 && d_act > 1e-2 {
                stale_run += 1;
                if stale_run > max_stale_run {
                    max_stale_run = stale_run;
                }
                if stale_run >= 4 {
                    stale_flagged_indices.push(orig_idx[i]);
                }
            } else {
                stale_run = 0;
            }
        } else {
            stale_run = 0;
        }
    }

    if transitions_compared == 0 {
        return Ok(EMPTY_KIN_JSON.to_string());
    }

    let p99_jerk = if !jerk_mags.is_empty() {
        let pos = 0.99 * ((jerk_mags.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let (_, pivot, upper) = jerk_mags.select_nth_unstable_by(lo, f64::total_cmp);
        let next = if pos.fract() == 0.0 {
            *pivot
        } else {
            upper.iter().copied().min_by(f64::total_cmp).unwrap_or(*pivot)
        };
        *pivot + pos.fract() * (next - *pivot)
    } else {
        0.0
    };

    let med = if step_deltas.len() >= 5 {
        // The series must stay in frame order. Reuse the p99 scratch space
        // for median selection instead of allocating a second full-size copy.
        let sorted = &mut jerk_mags;
        sorted.clear();
        sorted.extend_from_slice(&step_deltas);
        let mid = sorted.len() / 2;
        let (lower, pivot, _) = sorted.select_nth_unstable_by(mid, f64::total_cmp);
        if step_deltas.len() % 2 == 1 {
            *pivot
        } else {
            let prev = lower.iter().copied().max_by(f64::total_cmp).unwrap_or(*pivot);
            (prev + *pivot) / 2.0
        }
    } else {
        0.0
    };
    drop(jerk_mags);
    let threshold = if med > 0.0 {
        let cand = 5.0 * med;
        if cand > 0.75 { cand } else { 0.75 }
    } else {
        0.75
    };
    // Identical for every spike and series entry, including non-finite tags.
    let suffix = format!(",\"threshold\":{}}}", JsonFloat(r_half_up(threshold, 10000.0)));

    let mut spike_count: u64 = 0;
    let mut max_step = 0.0f64;
    for &d in &step_deltas {
        if d > threshold {
            spike_count += 1;
        }
        if d > max_step {
            max_step = d;
        }
    }

    let dup_pct = r_half_up(((duplicate_transitions as f64) / (transitions_compared as f64)) * 100.0, 100.0);
    let max_step_r = r_half_up(max_step, 10000.0);
    let med_step_r = r_half_up(med, 10000.0);
    let rev_rate = if reversal_pairs > 0 {
        (sign_reversal_count as f64) / (reversal_pairs as f64)
    } else {
        0.0
    };
    let rev_rate_r = r_half_up(rev_rate, 10000.0);
    let bang_bang = med > 0.5 && rev_rate >= 0.35;
    let p99_r = r_half_up(p99_jerk, 10.0);
    let stale_runs: u64 = if max_stale_run >= 4 { 1 } else { 0 };

    let capacity = step_deltas.len().checked_mul(44).and_then(|n| n.checked_add(320))
        .ok_or("Kinematics JSON capacity overflow")?;
    let mut out = String::new();
    let cap_error = "Kinematics JSON capacity exceeded";
    out.try_reserve(capacity.min(MAX_NATIVE_JSON_BYTES)).map_err(|_| cap_error)?;
    let _ = write!(
        out,
        "{{\"transitions_compared\":{},\"state_pairs\":{},\"spike_count\":{},\"max_step_l2\":",
        transitions_compared, state_pairs_compared, spike_count
    );
    json_push_f64(&mut out, max_step_r);
    out.push_str(",\"median_step_l2\":");
    json_push_f64(&mut out, med_step_r);
    out.push_str(",\"unit_basis_norm_step\":");
    out.push_str(if med >= 0.4 || bang_bang { "true" } else { "false" });
    out.push_str(",\"sign_reversal_rate\":");
    json_push_f64(&mut out, rev_rate_r);
    let _ = write!(
        out,
        ",\"bang_bang_detected\":{},\"stale_runs\":{},\"p99_arm_jerk_rad_s3\":",
        if bang_bang { "true" } else { "false" },
        stale_runs
    );
    json_push_f64(&mut out, p99_r);
    out.push_str(",\"duplicate_frame_pct\":");
    json_push_f64(&mut out, dup_pct);
    out.push_str(",\"flagged_steps\":[");
    let mut writer = LimitedJson { out: &mut out, limit: MAX_NATIVE_JSON_BYTES };
    let mut separator = "";
    for (&idx, &delta) in step_orig_indices.iter().zip(&step_deltas) {
        if delta > threshold {
            write!(writer, "{separator}{{\"idx\":{idx},\"code\":\"P06\",\"delta_l2\":{}{suffix}",
                JsonFloat(r_half_up(delta, 10000.0)))
                .map_err(|_| cap_error)?;
            separator = ",";
        }
    }
    for &idx in &stale_flagged_indices {
        write!(writer, "{separator}{{\"idx\":{idx},\"code\":\"P11\"}}").map_err(|_| cap_error)?;
        separator = ",";
    }
    writer.write_str("],\"step_series\":[").map_err(|_| cap_error)?;
    separator = "";
    for (&idx, &delta) in step_orig_indices.iter().zip(&step_deltas) {
        write!(writer, "{separator}{{\"idx\":{idx},\"delta_l2\":{}{suffix}",
            JsonFloat(r_half_up(delta, 10000.0)))
            .map_err(|_| cap_error)?;
        separator = ",";
    }
    writer.write_str("]}").map_err(|_| cap_error)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Strict LE/BE ROS 2 CDR Decoders
// ---------------------------------------------------------------------------

#[inline]
fn cdr_align(off: usize, align: usize) -> usize {
    if align <= 1 {
        return off;
    }
    let rem = off % align;
    if rem == 0 { off } else { off + (align - rem) }
}

#[inline]
fn cdr_u32(buf: &[u8], off: usize, le: bool) -> Result<u32, &'static str> {
    let end = off.checked_add(4).ok_or("CDR offset overflow")?;
    let s = buf.get(off..end).ok_or("Truncated CDR u32")?;
    Ok(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

#[inline]
fn cdr_i32(buf: &[u8], off: usize, le: bool) -> Result<i32, &'static str> {
    let end = off.checked_add(4).ok_or("CDR offset overflow")?;
    let s = buf.get(off..end).ok_or("Truncated CDR i32")?;
    Ok(if le {
        i32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        i32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn cdr_read_str_bytes(buf: &[u8], off: usize, le: bool) -> Result<(&[u8], usize), &'static str> {
    let off = cdr_align(off, 4);
    let len = cdr_u32(buf, off, le)? as usize;
    let start = off.checked_add(4).ok_or("CDR str offset overflow")?;
    if len == 0 {
        return Err("Truncated CDR string payload");
    }
    let end = start.checked_add(len).ok_or("CDR str end overflow")?;
    let raw = buf.get(start..end).ok_or("Truncated CDR string payload")?;
    Ok((raw, end))
}

fn cdr_read_strict_str(buf: &[u8], off: usize, le: bool) -> Result<(&str, usize), &'static str> {
    let (raw, end) = cdr_read_str_bytes(buf, off, le)?;
    if raw.len() > MAX_CDR_STR_LEN {
        return Err("Invalid or truncated CDR string payload");
    }
    if raw.last() != Some(&0) {
        return Err("CDR string missing NUL terminator");
    }
    let inner = &raw[..raw.len() - 1];
    if inner.contains(&0) {
        return Err("CDR string contains embedded NUL byte");
    }
    let s = std::str::from_utf8(inner).map_err(|_| "Invalid UTF-8 in CDR string")?;
    Ok((s, end))
}

fn cdr_read_header(buf: &[u8], off: usize, le: bool, require_nul: bool) -> Result<(f64, usize), &'static str> {
    let off = cdr_align(off, 4);
    if off.checked_add(8).is_none_or(|e| e > buf.len()) {
        return Err("Truncated ROS 2 Header stamp");
    }
    let sec = cdr_i32(buf, off, le)?;
    let nanosec = cdr_u32(buf, off + 4, le)?;
    if nanosec >= 1_000_000_000 {
        return Err("Invalid ROS 2 Header nanosec (>= 1e9)");
    }
    let next_off = off + 8;
    // Frame IDs are discarded. Validate the wire representation without
    // allocating a lossy UTF-8 copy of a potentially very large field.
    let after = if require_nul {
        cdr_read_strict_str(buf, next_off, le)?.1
    } else {
        cdr_read_str_bytes(buf, next_off, le)?.1
    };
    let ts = (sec as f64) + (nanosec as f64) / 1e9;
    Ok((ts, after))
}

// Check a whole sequence before decoding or allocating. The input need not
// be aligned in memory, only relative to the start of the CDR body.
fn cdr_f64_words(buf: &[u8], off: usize, count: usize) -> Result<(&[[u8; 8]], usize), &'static str> {
    let off = cdr_align(off, 8);
    let need = count.checked_mul(8).ok_or("CDR f64 seq overflow")?;
    let end = off.checked_add(need).ok_or("CDR f64 seq end overflow")?;
    let bytes = buf.get(off..end).ok_or("Truncated CDR float64 sequence")?;
    Ok((bytes.as_chunks::<8>().0, end))
}

fn cdr_read_f64_seq(buf: &[u8], off: usize, count: usize, le: bool) -> Result<(Vec<f64>, usize), &'static str> {
    let (words, end) = cdr_f64_words(buf, off, count)?;
    let vals = if le {
        words.iter().copied().map(f64::from_le_bytes).collect()
    } else {
        words.iter().copied().map(f64::from_be_bytes).collect()
    };
    Ok((vals, end))
}

// Fixed-size fields in TwistStamped and Odometry fit on the stack.
fn cdr_fixed_f64<const N: usize>(
    buf: &[u8],
    off: usize,
    le: bool,
) -> Result<([f64; N], usize), &'static str> {
    let (words, end) = cdr_f64_words(buf, off, N)?;
    let vals = std::array::from_fn(|i| {
        if le { f64::from_le_bytes(words[i]) } else { f64::from_be_bytes(words[i]) }
    });
    Ok((vals, end))
}

fn cdr_f64_dyn_words(buf: &[u8], off: usize, le: bool) -> Result<(&[[u8; 8]], usize), &'static str> {
    let off = cdr_align(off, 4);
    let n = cdr_u32(buf, off, le)? as usize;
    let after_len = off + 4;
    if n == 0 {
        return Ok((&[], after_len));
    }
    if n > MAX_CDR_JOINTS {
        return Err("JointState array exceeds limit");
    }
    cdr_f64_words(buf, after_len, n)
}

fn cdr_check_trailing(buf: &[u8], off: usize) -> Result<(), &'static str> {
    if off > buf.len() {
        return Err("CDR offset past end");
    }
    let rem = buf.len() - off;
    if rem > 3 || buf[off..].iter().any(|&b| b != 0) {
        return Err("Unexpected trailing bytes after CDR message payload");
    }
    Ok(())
}

fn parse_cdr_encap(msg_bytes: &[u8]) -> Result<(bool, &[u8]), &'static str> {
    if msg_bytes.len() < 5 {
        return Err("CDR message too short");
    }
    let le = match (msg_bytes[0], msg_bytes[1]) {
        (0x00, 0x01) => true,
        (0x00, 0x00) => false,
        _ => return Err("Unsupported CDR encapsulation"),
    };
    let body = &msg_bytes[4..];
    if body.len() < 4 {
        return Err("CDR body too short");
    }
    Ok((le, body))
}

pub type JointTrajectoryPoint = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, i64);

pub struct DecodedJointTrajectory {
    pub header_ts: f64,
    pub joint_names: Vec<String>,
    pub points: Vec<JointTrajectoryPoint>,
    pub last_dur_ns: i64,
}

pub fn decode_cdr_joint_trajectory(msg_bytes: &[u8]) -> Result<DecodedJointTrajectory, &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    let (ts, mut off) = cdr_read_header(body, 0, le, true)?;
    off = cdr_align(off, 4);
    let n_joints = cdr_u32(body, off, le)? as usize;
    off += 4;
    if n_joints > MAX_CDR_JOINTS || n_joints > (body.len() - off) / 4 {
        return Err("Invalid JointTrajectory joint_names length");
    }
    let mut joint_names = Vec::with_capacity(n_joints);
    let mut seen = BTreeSet::new();
    for _ in 0..n_joints {
        let (jn, next) = cdr_read_strict_str(body, off, le)?;
        if jn.is_empty() || !seen.insert(jn) {
            return Err("JointTrajectory contains empty or duplicate joint name");
        }
        joint_names.push(jn.to_owned());
        off = next;
    }
    off = cdr_align(off, 4);
    let n_pts = cdr_u32(body, off, le)? as usize;
    off += 4;
    if n_pts > MAX_CDR_TRAJ_POINTS || n_pts > (body.len() - off) / 24 {
        return Err("Invalid JointTrajectory points length");
    }
    let mut points = Vec::with_capacity(n_pts);
    let mut prev_dur_ns: Option<i64> = None;
    let mut last_dur_ns: i64 = 0;
    for _ in 0..n_pts {
        let mut arrays: [Vec<f64>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        for arr_slot in &mut arrays {
            off = cdr_align(off, 4);
            let arr_len = cdr_u32(body, off, le)? as usize;
            off += 4;
            if arr_len != 0 && arr_len != n_joints {
                return Err("JointTrajectoryPoint array length does not match joint_names");
            }
            if arr_len > MAX_CDR_JOINTS {
                return Err("JointTrajectoryPoint array length exceeds limit");
            }
            if arr_len > 0 {
                let (vals, next) = cdr_read_f64_seq(body, off, arr_len, le)?;
                if !vals.iter().all(|v| v.is_finite()) {
                    return Err("JointTrajectoryPoint contains non-finite float64 value");
                }
                *arr_slot = vals;
                off = next;
            }
        }
        off = cdr_align(off, 4);
        if off.checked_add(8).is_none_or(|e| e > body.len()) {
            return Err("Truncated JointTrajectoryPoint time_from_start");
        }
        let dsec = cdr_i32(body, off, le)?;
        let dnsec = cdr_u32(body, off + 4, le)?;
        if dsec < 0 || dnsec >= 1_000_000_000 {
            return Err("Invalid JointTrajectoryPoint time_from_start");
        }
        let dur_ns = (dsec as i64)
            .checked_mul(1_000_000_000)
            .and_then(|v| v.checked_add(dnsec as i64))
            .ok_or("JointTrajectoryPoint time_from_start overflow")?;
        if let Some(prev) = prev_dur_ns {
            if dur_ns < prev {
                return Err("JointTrajectoryPoint time_from_start is not monotonic");
            }
        }
        prev_dur_ns = Some(dur_ns);
        last_dur_ns = dur_ns;
        off += 8;
        let [pos, vel, acc, eff] = arrays;
        points.push((pos, vel, acc, eff, dur_ns));
    }
    cdr_check_trailing(body, off)?;
    Ok(DecodedJointTrajectory {
        header_ts: ts,
        joint_names,
        points,
        last_dur_ns,
    })
}

fn append_trajectory(out: &mut LimitedJson<'_>, jt: &DecodedJointTrajectory) -> fmt::Result {
    write!(out, "{{\"k\":\"jt\",\"ht\":{},\"ld\":{},\"jn\":[", JsonFloat(jt.header_ts), jt.last_dur_ns)?;
    write_names(out, &jt.joint_names)?;
    out.write_str("],\"pts\":[")?;
    for (i, (pos, vel, acc, eff, dur)) in jt.points.iter().enumerate() {
        if i != 0 {
            out.write_char(',')?;
        }
        out.write_char('[')?;
        for vals in [pos, vel, acc, eff] {
            write_floats(out, vals.iter().copied())?;
            out.write_char(',')?;
        }
        write!(out, "{dur}]")?;
    }
    out.write_str("]}")
}

pub fn write_joint_trajectory_json(out: &mut String, jt: &DecodedJointTrajectory) {
    let _ = append_trajectory(&mut LimitedJson { out, limit: usize::MAX }, jt);
}

pub fn decode_cdr_joint_trajectory_json(msg_bytes: &[u8]) -> Result<String, &'static str> {
    let jt = decode_cdr_joint_trajectory(msg_bytes)?;
    let mut out = String::with_capacity(256);
    append_trajectory(&mut LimitedJson { out: &mut out, limit: MAX_NATIVE_JSON_BYTES }, &jt)
        .map_err(|_| "JointTrajectory JSON exceeds safety cap")?;
    Ok(out)
}

pub struct DecodedJointState {
    pub header_ts: f64,
    pub joint_names: Vec<String>,
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
    pub efforts: Vec<f64>,
}

// Validate the complete message before emitting JSON. Keep the words borrowed
// and reuse name storage across messages in a chunk, including after fallback.
struct JointStateView<'a> {
    header_ts: f64,
    le: bool,
    arrays: [&'a [[u8; 8]]; 3],
}

fn read_joint_state<'a, N>(
    msg_bytes: &'a [u8],
    names: &mut Vec<N>,
    map_name: impl Fn(&'a [u8]) -> N,
) -> Result<JointStateView<'a>, &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    let (ts, mut off) = cdr_read_header(body, 0, le, false)?;
    off = cdr_align(off, 4);
    let n_names = cdr_u32(body, off, le)? as usize;
    off += 4;
    if n_names > MAX_CDR_JOINTS || n_names > (body.len() - off) / 4 {
        return Err("Invalid JointState name array length in CDR payload");
    }
    names.clear();
    names.reserve(n_names);
    for _ in 0..n_names {
        let (raw, next) = cdr_read_str_bytes(body, off, le)?;
        if raw.len() > MAX_CDR_STR_LEN {
            return Err("JointState name exceeds limit");
        }
        let name = raw.strip_suffix(&[0]).unwrap_or(raw);
        names.push(map_name(name));
        off = next;
    }
    let (positions, next1) = cdr_f64_dyn_words(body, off, le)?;
    let (velocities, next2) = cdr_f64_dyn_words(body, next1, le)?;
    // M01: Omitted efforts are valid only at a clean end, not a truncated length.
    let efforts = if next2 == body.len() {
        &[][..]
    } else {
        cdr_f64_dyn_words(body, next2, le)?.0
    };
    Ok(JointStateView { header_ts: ts, le, arrays: [positions, velocities, efforts] })
}

fn cdr_values(words: &[[u8; 8]], le: bool) -> impl Iterator<Item = f64> + '_ {
    words.iter().map(move |&w| if le { f64::from_le_bytes(w) } else { f64::from_be_bytes(w) })
}

pub fn decode_cdr_joint_state(msg_bytes: &[u8]) -> Result<DecodedJointState, &'static str> {
    let mut joint_names = Vec::new();
    let js = read_joint_state(msg_bytes, &mut joint_names, |s| String::from_utf8_lossy(s).into_owned())?;
    let [positions, velocities, efforts] = js.arrays.map(|words| cdr_values(words, js.le).collect());
    Ok(DecodedJointState {
        header_ts: js.header_ts,
        joint_names,
        positions,
        velocities,
        efforts,
    })
}

fn append_state(
    out: &mut LimitedJson<'_>,
    header_ts: f64,
    names: impl IntoIterator<Item = impl AsRef<str>>,
    [positions, velocities, efforts]: [impl Iterator<Item = f64>; 3],
) -> fmt::Result {
    write!(out, "{{\"k\":\"js\",\"ht\":{},\"jn\":[", JsonFloat(header_ts))?;
    write_names(out, names)?;
    out.write_str("],\"p\":")?;
    let pos_nf = write_floats(out, positions)?;
    out.write_str(",\"v\":")?;
    let vel_nf = write_floats(out, velocities)?;
    out.write_str(",\"e\":")?;
    let dropped_nf = write_floats(out, efforts)?;
    if !header_ts.is_finite() || pos_nf + vel_nf + dropped_nf > 0 {
        out.write_str(",\"nf\":true")?;
    }
    if dropped_nf > 0 {
        write!(out, ",\"dnf\":{dropped_nf}")?;
    }
    out.write_char('}')
}

impl JointStateView<'_> {
    fn append(&self, out: &mut LimitedJson<'_>, names: &[&[u8]]) -> fmt::Result {
        append_state(
            out,
            self.header_ts,
            names.iter().map(|name| String::from_utf8_lossy(name)),
            self.arrays.map(|words| cdr_values(words, self.le)),
        )
    }
}

pub fn write_joint_state_json(out: &mut String, js: &DecodedJointState) {
    let _ = append_state(
        &mut LimitedJson { out, limit: usize::MAX },
        js.header_ts,
        &js.joint_names,
        [&js.positions, &js.velocities, &js.efforts].map(|vals| vals.iter().copied()),
    );
}

pub fn decode_cdr_joint_state_json(msg_bytes: &[u8]) -> Result<String, &'static str> {
    let mut names = Vec::new();
    let js = read_joint_state(msg_bytes, &mut names, std::convert::identity)?;
    let mut out = String::with_capacity(256);
    js.append(&mut LimitedJson { out: &mut out, limit: MAX_NATIVE_JSON_BYTES }, &names)
        .map_err(|_| "JointState JSON exceeds safety cap")?;
    Ok(out)
}

// All three fixed-size schemas share the same six twist components. Parse
// before writing so malformed CDR still falls back even near the JSON limit.
struct Motion {
    header_ts: Option<f64>,
    odometry: Option<([f64; 7], f64)>,
    twist: [f64; 6],
    dropped_nf: usize,
}

fn read_motion(kind: u8, msg_bytes: &[u8]) -> Result<Motion, &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    let (header_ts, mut off) = match kind {
        SCHEMA_TWIST => (None, 0),
        SCHEMA_TWIST_STAMPED | SCHEMA_ODOMETRY => {
            let (ts, off) = cdr_read_header(body, 0, le, false)?;
            (Some(ts), off)
        }
        _ => return Err("Unsupported schema"),
    };
    let mut dropped_nf = 0;
    let odometry = if kind == SCHEMA_ODOMETRY {
        let (_, after_child) = cdr_read_str_bytes(body, off, le)?;
        let (pose, after_pose) = cdr_fixed_f64::<7>(body, after_child, le)?;
        let (cov, after_cov) = cdr_f64_words(body, after_pose, 36)?;
        off = after_cov;
        // ABI v3 counts pose[2..] and the entire covariance, including cov0.
        dropped_nf += pose[2..].iter().filter(|v| !v.is_finite()).count();
        dropped_nf += cdr_values(cov, le).filter(|v| !v.is_finite()).count();
        let cov0 = if le { f64::from_le_bytes(cov[0]) } else { f64::from_be_bytes(cov[0]) };
        Some((pose, cov0))
    } else {
        None
    };
    let (twist, after_twist) = cdr_fixed_f64::<6>(body, off, le)?;
    dropped_nf += twist[2..5].iter().filter(|v| !v.is_finite()).count();
    if odometry.is_some() && after_twist < body.len() {
        let (cov, _) = cdr_f64_words(body, after_twist, 36)?;
        dropped_nf += cdr_values(cov, le).filter(|v| !v.is_finite()).count();
    }
    Ok(Motion { header_ts, odometry, twist, dropped_nf })
}

impl Motion {
    fn append(&self, writer: &mut LimitedJson<'_>) -> fmt::Result {
        // At most 12 shortest-round-trip f64s (or shorter tags) and fixed keys.
        // Near the cap, check every fragment so an exact fit is still accepted.
        const MAX_MOTION_BYTES: usize = 512;
        if writer.limit.saturating_sub(writer.out.len()) < MAX_MOTION_BYTES {
            return self.write_json(writer);
        }
        let start = writer.out.len();
        self.write_json(writer.out)?;
        debug_assert!(writer.out.len() - start <= MAX_MOTION_BYTES);
        Ok(())
    }

    fn write_json(&self, out: &mut impl Write) -> fmt::Result {
        let [vx, vy, _, _, _, az] = self.twist;
        let mut has_nf = !vx.is_finite() || !vy.is_finite() || !az.is_finite() || self.dropped_nf != 0;
        if let Some(ts) = self.header_ts {
            if self.odometry.is_some() {
                out.write_str("{\"k\":\"odom\",\"ht\":")?;
            } else {
                out.write_str("{\"k\":\"tws\",\"ht\":")?;
            }
            write!(out, "{}", JsonFloat(ts))?;
            if let Some((pose, cov0)) = self.odometry {
                out.write_str(",\"pose\":")?;
                has_nf |= write_floats(out, pose.into_iter())? > 0;
                write!(out, ",\"cov0\":{}", JsonFloat(cov0))?;
            }
        } else {
            out.write_str("{\"k\":\"tw\"")?;
        }
        write!(out, ",\"vx\":{},\"vy\":{},\"az\":{}", JsonFloat(vx), JsonFloat(vy), JsonFloat(az))?;
        if has_nf {
            out.write_str(",\"nf\":true")?;
        }
        if self.dropped_nf > 0 {
            write!(out, ",\"dnf\":{}", self.dropped_nf)?;
        }
        out.write_char('}')
    }
}

// ---------------------------------------------------------------------------
// Single-pass MCAP Chunk ROS 2 Message Walker
// ---------------------------------------------------------------------------

/// Walk all records in an inflated MCAP chunk buffer and decode hot CDR `0x05` messages in one pass.
/// Any non-message record, unknown channel, non-CDR schema, or failed CDR decode is emitted as a
/// lightweight fallback descriptor (`"fb":true,"at":<off>`) so Python handles only those records identically.
/// `max_messages < 0` means unlimited; `max_messages == 0` decodes zero messages (emits fallbacks only).
pub fn walk_mcap_chunk_ros2_json(
    chunk: &[u8],
    channel_ids: &[u16],
    schema_kinds: &[u8],
    max_messages: i64,
) -> Result<String, &'static str> {
    if channel_ids.len() != schema_kinds.len() {
        return Err("channel_ids and schema_kinds length mismatch");
    }
    if channel_ids.len() > CHANNEL_COUNT {
        return Err("Too many channel IDs");
    }
    // The small-table case avoids a 64 KiB allocation per chunk. For large
    // tables cap lookup cost at O(1), preserving first-match semantics.
    let lookup = if channel_ids.len() > 16 && max_messages != 0 && !chunk.is_empty() {
        let mut table = vec![SCHEMA_UNKNOWN; CHANNEL_COUNT];
        for (&id, &kind) in channel_ids.iter().zip(schema_kinds).rev() {
            table[id as usize] = kind;
        }
        Some(table)
    } else {
        None
    };
    let mut off: usize = 0;
    let total = chunk.len();
    let mut out = String::with_capacity(1024);
    let mut names = Vec::new();
    out.push_str("{\"records\":[");
    let mut msg_count: i64 = 0;
    let mut schema_or_channel_mutated = false;

    while off < total {
        // H01: Enforce output JSON memory ceiling unconditionally on every record before appending.
        if out.len().saturating_add(128) > MAX_NATIVE_JSON_BYTES {
            return Err("Decoded chunk JSON exceeds safety cap");
        }
        if total - off < 9 {
            return Err("Truncated MCAP record header in chunk");
        }
        let rec_at = off;
        let op = chunk[off];
        let rlen_u64 = u64::from_le_bytes([
            chunk[off + 1], chunk[off + 2], chunk[off + 3], chunk[off + 4],
            chunk[off + 5], chunk[off + 6], chunk[off + 7], chunk[off + 8],
        ]);
        off += 9;
        let rlen = usize::try_from(rlen_u64).map_err(|_| "Record length overflow in chunk")?;
        if rlen > total - off {
            return Err("Truncated MCAP record payload in chunk");
        }
        let payload = &chunk[off..off + rlen];
        off += rlen;

        if rec_at != 0 {
            out.push(',');
        }
        if op == 0x05 && payload.len() < 22 {
            return Err("Truncated MCAP Message record in chunk");
        }

        if op == 0x03 || op == 0x04 {
            // Mid-chunk Schema/Channel definition invalidates the prebuilt channel_ids/schema_kinds table.
            schema_or_channel_mutated = true;
        }
        if op != 0x05 || schema_or_channel_mutated {
            let _ = write!(out, "{{\"fb\":true,\"op\":{},\"at\":{},\"len\":{}}}", op, rec_at, rlen);
            continue;
        }
        // M03: max_messages == 0 decodes ZERO messages; negative means unlimited.
        if max_messages >= 0 && msg_count >= max_messages {
            let _ = write!(out, "{{\"fb\":true,\"op\":5,\"at\":{},\"len\":{}}}", rec_at, rlen);
            continue;
        }
        msg_count += 1;

        let cid = u16::from_le_bytes([payload[0], payload[1]]);
        let kind = match &lookup {
            Some(table) => table[cid as usize],
            None => channel_ids.iter().position(|&id| id == cid)
                .map_or(SCHEMA_UNKNOWN, |i| schema_kinds[i]),
        };
        if !(SCHEMA_JOINT_STATE..=SCHEMA_ODOMETRY).contains(&kind) {
            let _ = write!(out, "{{\"fb\":true,\"op\":5,\"at\":{rec_at},\"len\":{rlen}}}");
            continue;
        }
        let seq = u32::from_le_bytes([payload[2], payload[3], payload[4], payload[5]]);
        let log_ns = u64::from_le_bytes([
            payload[6], payload[7], payload[8], payload[9],
            payload[10], payload[11], payload[12], payload[13],
        ]);
        let pub_ns = u64::from_le_bytes([
            payload[14], payload[15], payload[16], payload[17],
            payload[18], payload[19], payload[20], payload[21],
        ]);
        let msg_bytes = &payload[22..];

        let mark = out.len();
        let _ = write!(out, "{{\"cid\":{cid},\"seq\":{seq},\"log\":{log_ns},\"pub\":{pub_ns},\"at\":{rec_at},\"d\":");
        // Leave space for the record and enclosing JSON delimiters. Write
        // variable-size records in place and roll back on CDR fallback.
        let mut writer = LimitedJson { out: &mut out, limit: MAX_NATIVE_JSON_BYTES - 3 };
        let cap_error = "Decoded chunk JSON exceeds safety cap";
        let decoded = match kind {
            SCHEMA_JOINT_TRAJECTORY => decode_cdr_joint_trajectory(msg_bytes)
                .map(|jt| append_trajectory(&mut writer, &jt)),
            SCHEMA_JOINT_STATE => read_joint_state(msg_bytes, &mut names, std::convert::identity)
                .map(|js| js.append(&mut writer, &names)),
            _ => read_motion(kind, msg_bytes).map(|motion| motion.append(&mut writer)),
        };
        if let Ok(written) = decoded {
            written.map_err(|_| cap_error)?;
            out.push('}');
        } else {
            out.truncate(mark);
            let _ = write!(out, "{{\"fb\":true,\"op\":5,\"at\":{rec_at},\"len\":{rlen}}}");
        }
    }

    out.push_str("]}");
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            let _ = write!(s, "{:02x}", b);
        }
        s
    }

    #[test]
    fn cdr_array_endianness_alignment_and_truncation() {
        let patterns = [
            0, 1, 1 << 63, f64::MIN_POSITIVE.to_bits(), f64::MAX.to_bits(),
            f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits(), 0x7ff0_0000_0000_0001,
        ];
        for le in [true, false] {
            let mut body = vec![0; 8];
            for bits in patterns {
                body.extend(if le { bits.to_le_bytes() } else { bits.to_be_bytes() });
            }
            for off in 1..=8 {
                let (fixed, end) = cdr_fixed_f64::<8>(&body, off, le).unwrap();
                assert_eq!(fixed.map(f64::to_bits), patterns);
                assert_eq!(end, body.len());
                let (dynamic, end) = cdr_read_f64_seq(&body, off, 8, le).unwrap();
                assert_eq!(dynamic.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), patterns);
                assert_eq!(end, body.len());
                for n in 0..body.len() {
                    assert!(cdr_fixed_f64::<8>(&body[..n], off, le).is_err());
                    assert!(cdr_read_f64_seq(&body[..n], off, 8, le).is_err());
                }
            }
            assert!(cdr_read_f64_seq(&body, 0, usize::MAX, le).is_err());
        }
    }

    #[test]
    fn strict_trajectory_and_lossy_joint_state_utf8() {
        let mut msg = vec![0, 1, 0, 0];
        msg.extend([0; 8]);
        msg.extend(1u32.to_le_bytes());
        msg.extend([0; 4]);
        msg.extend(1u32.to_le_bytes());
        msg.extend(3u32.to_le_bytes());
        msg.extend([0xc0, 0xaf, 0, 0]);
        msg.extend([0; 8]);
        assert_eq!(decode_cdr_joint_trajectory(&msg).err(), Some("Invalid UTF-8 in CDR string"));
        let js = decode_cdr_joint_state(&msg).unwrap();
        assert_eq!(js.joint_names, ["\u{fffd}\u{fffd}"]);
        for width in [MAX_CDR_STR_LEN, MAX_CDR_STR_LEN + 1] {
            let mut bytes = (width as u32).to_le_bytes().to_vec();
            bytes.extend(vec![b'x'; width - 1]);
            bytes.push(0);
            assert_eq!(cdr_read_strict_str(&bytes, 0, true).is_ok(), width == MAX_CDR_STR_LEN);
        }
    }

    #[test]
    fn joint_state_borrowed_and_owned_agree_on_invalid_names_and_ieee_values() {
        for name in [&b"\x80"[..], b"\xc0\x80", b"\xed\xa0\x80", b"\xf0\x9f\x92", b"\xf4\x90\x80\x80"] {
            let mut msg = vec![0, 1, 0, 0];
            msg.extend([0; 8]);
            msg.extend(1u32.to_le_bytes());
            msg.extend([0; 4]);
            msg.extend(1u32.to_le_bytes());
            msg.extend((name.len() as u32 + 1).to_le_bytes());
            msg.extend(name);
            msg.push(0);
            msg.resize(msg.len().next_multiple_of(4), 0);
            for vals in [
                [f64::MIN, f64::MAX, -0.0],
                [f64::from_bits(1), -f64::MIN_POSITIVE, f32::MAX as f64],
                [f64::NEG_INFINITY, f64::INFINITY, f64::from_bits(0x7ff0_0000_0000_0001)],
            ] {
                msg.extend(3u32.to_le_bytes());
                msg.resize(4 + (msg.len() - 4).next_multiple_of(8), 0);
                msg.extend(vals.into_iter().flat_map(f64::to_le_bytes));
            }
            assert_eq!(decode_cdr_joint_trajectory(&msg).err(), Some("Invalid UTF-8 in CDR string"));
            let owned = decode_cdr_joint_state(&msg).unwrap();
            assert_eq!(owned.joint_names, [String::from_utf8_lossy(name)]);
            let mut expected = String::new();
            write_joint_state_json(&mut expected, &owned);
            assert_eq!(decode_cdr_joint_state_json(&msg).unwrap(), expected);
            assert!(expected.contains(r#""p":[-1.7976931348623157e308,1.7976931348623157e308,-0.0]"#));
            assert!(expected.ends_with(r#""e":[{"__nf":"-inf"},{"__nf":"inf"},{"__nf":"nan"}],"nf":true,"dnf":3}"#));
            msg.pop();
            assert_eq!(decode_cdr_joint_state_json(&msg), Err("Truncated CDR float64 sequence"));
        }
    }

    #[test]
    fn json_float_round_trips_extreme_f32_and_f64_bits() {
        let singles = [
            f32::MIN, -f32::MIN_POSITIVE, -f32::from_bits(1), -0.0, 0.0,
            f32::from_bits(1), f32::MIN_POSITIVE, f32::MAX,
        ];
        let doubles = [
            f64::MIN, -f64::MIN_POSITIVE, -f64::from_bits(1), -0.0, 0.0,
            f64::from_bits(1), f64::MIN_POSITIVE, f64::MAX,
        ];
        for v in doubles.into_iter().chain(singles.map(f64::from)) {
            let json = JsonFloat(v).to_string();
            assert_eq!(json.parse::<f64>().unwrap().to_bits(), v.to_bits());
            assert_eq!(json, format!("{v:?}"));
        }
    }

    #[test]
    fn trajectory_point_count_boundaries_and_trailing_padding() {
        let mut msg = vec![0, 1, 0, 0];
        msg.extend([0; 8]);
        msg.extend(1u32.to_le_bytes());
        msg.extend([0; 8]); // frame ID, padding, zero joint names
        for count in [0, MAX_CDR_TRAJ_POINTS, MAX_CDR_TRAJ_POINTS + 1] {
            let mut data = msg.clone();
            data.extend((count as u32).to_le_bytes());
            data.resize(data.len() + count * 24, 0);
            for pad in 0..=4 {
                assert_eq!(
                    decode_cdr_joint_trajectory(&data).is_ok(),
                    count <= MAX_CDR_TRAJ_POINTS && pad <= 3
                );
                data.push(0);
            }
        }
    }

    #[test]
    fn trajectory_budget_counts_escaped_names_and_float_extremes() {
        let jt = DecodedJointTrajectory {
            header_ts: -0.0,
            joint_names: vec!["\u{1}界\"\\".to_string()],
            points: vec![(vec![f64::MAX, f64::from_bits(1)], vec![], vec![], vec![], 1)],
            last_dur_ns: 1,
        };
        let mut expected = String::new();
        write_joint_trajectory_json(&mut expected, &jt);
        assert!(expected.len() < 160);
        assert!(expected.contains(r#""ht":-0.0"#));
        assert!(expected.contains(r#"\u0001界\"\\"#));
        for limit in 0..=expected.len() {
            let mut out = String::new();
            let result = append_trajectory(&mut LimitedJson { out: &mut out, limit }, &jt);
            assert_eq!(result.is_ok(), limit == expected.len());
            assert!(out.len() <= limit);
        }
    }

    #[test]
    fn joint_state_count_limits_precede_allocation() {
        let mut msg = vec![0, 1, 0, 0];
        msg.extend([0; 8]);
        msg.extend(1u32.to_le_bytes());
        msg.extend([0; 4]);
        let mut names = msg.clone();
        names.extend((MAX_CDR_JOINTS as u32 + 1).to_le_bytes());
        names.resize(names.len() + 8 * (MAX_CDR_JOINTS + 1), 0);
        assert_eq!(
            decode_cdr_joint_state(&names).err(),
            Some("Invalid JointState name array length in CDR payload")
        );
        msg.extend(0u32.to_le_bytes());
        for n in [MAX_CDR_JOINTS, MAX_CDR_JOINTS + 1] {
            let mut positions = msg.clone();
            positions.extend((n as u32).to_le_bytes());
            positions.resize(positions.len() + n * 8 + 4, 0);
            assert_eq!(decode_cdr_joint_state(&positions).is_ok(), n == MAX_CDR_JOINTS);
        }
        msg.extend(u32::MAX.to_le_bytes());
        assert!(decode_cdr_joint_state(&msg).is_err());
    }

    #[test]
    fn chunk_table_preserves_first_match_budget_and_mutation_fallback() {
        let mut ids: Vec<u16> = (0..32).collect();
        let mut kinds = vec![SCHEMA_TWIST; ids.len()];
        ids.push(31);
        kinds.push(SCHEMA_UNKNOWN);
        let mut msg = vec![5];
        msg.extend(74u64.to_le_bytes());
        msg.extend(31u16.to_le_bytes());
        msg.extend([0; 20]);
        msg.extend([0, 1, 0, 0]);
        msg.extend([0; 48]);
        let mut chunk = msg.repeat(2);
        chunk.extend([4, 0, 0, 0, 0, 0, 0, 0, 0]);
        chunk.extend(msg);
        for (budget, count) in [(-1, 2), (0, 0), (1, 1), (2, 2)] {
            let out = walk_mcap_chunk_ros2_json(&chunk, &ids, &kinds, budget).unwrap();
            assert_eq!(out.matches(r#""k":"tw""#).count(), count);
            assert_eq!(out.matches(r#""fb":true"#).count(), 4 - count);
        }
        chunk.extend([5, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert!(walk_mcap_chunk_ros2_json(&chunk, &ids, &kinds, 0).is_err());
        assert!(walk_mcap_chunk_ros2_json(&[0xff; 9], &[], &[], -1).is_err());
    }

    #[test]
    fn truncated_protobuf_varints_fall_back_without_consuming_the_next_record() {
        fn message(id: u16, data: &[u8]) -> Vec<u8> {
            let mut rec = vec![5];
            rec.extend((data.len() as u64 + 22).to_le_bytes());
            rec.extend(id.to_le_bytes());
            rec.extend([0xff; 20]);
            rec.extend(data);
            rec
        }
        // Protobuf is opaque to the walker. Its Python decoder needs exactly
        // the original payload range even when the last byte is a continuation.
        let mut ids: Vec<_> = (0..=u16::MAX).collect();
        let mut kinds = vec![SCHEMA_UNKNOWN; CHANNEL_COUNT];
        kinds[u16::MAX as usize] = SCHEMA_TWIST;
        let mut twist = vec![0, 1, 0, 0];
        twist.extend([0; 48]);
        let good = message(u16::MAX, &twist);
        for width in 1..=10 {
            let mut bad = vec![8];
            bad.extend(vec![0x80; width]);
            let mut chunk = message(0, &bad);
            let at = chunk.len();
            chunk.extend(&good);
            let json = walk_mcap_chunk_ros2_json(&chunk, &ids, &kinds, i64::MAX).unwrap();
            assert!(json.starts_with(&format!(
                "{{\"records\":[{{\"fb\":true,\"op\":5,\"at\":0,\"len\":{}}},{{\"cid\":65535,", at - 9
            )));
            assert!(json.contains(&format!(
                "\"seq\":4294967295,\"log\":18446744073709551615,\"pub\":18446744073709551615,\"at\":{at},\"d\":"
            )));
        }
        ids.push(0);
        kinds.push(SCHEMA_UNKNOWN);
        assert_eq!(walk_mcap_chunk_ros2_json(&good, &ids, &kinds, -1), Err("Too many channel IDs"));
    }

    #[test]
    fn big_endian_motion_exact_fit_and_truncated_optional_covariance() {
        let mut msg = vec![0, 0, 0, 0];
        msg.extend((-1i32).to_be_bytes());
        msg.extend(500_000_000u32.to_be_bytes());
        msg.extend(1u32.to_be_bytes());
        msg.extend([0; 4]);
        msg.extend(1u32.to_be_bytes());
        msg.extend([0; 4]);
        let mut values = [f64::MIN; 85];
        for idx in [0, 2, 7, 42, 45, 84] {
            values[idx] = f64::INFINITY;
        }
        msg.extend(values.into_iter().flat_map(f64::to_be_bytes));
        let full = motion_json(SCHEMA_ODOMETRY, &msg);
        assert!(full.starts_with(r#"{"k":"odom","ht":-0.5,"pose":[{"__nf":"inf"}"#));
        assert!(full.ends_with(r#""nf":true,"dnf":5}"#));
        let odom = read_motion(SCHEMA_ODOMETRY, &msg).unwrap();
        for limit in 0..=full.len() {
            let mut out = String::new();
            let result = odom.append(&mut LimitedJson { out: &mut out, limit });
            assert_eq!(result.is_ok(), limit == full.len());
            assert!(out.len() <= limit);
            if result.is_ok() {
                assert_eq!(out, full);
            }
        }
        let without = msg.len() - 36 * 8;
        assert!(motion_json(SCHEMA_ODOMETRY, &msg[..without]).ends_with(r#""dnf":4}"#));
        for end in without + 1..msg.len() {
            assert_eq!(read_motion(SCHEMA_ODOMETRY, &msg[..end]).err(), Some("Truncated CDR float64 sequence"));
        }
    }

    #[test]
    fn lerobot_quantiles_preserve_order_even_median_and_interpolated_p99() {
        // Steps 1, 4, 2, 3, 6, 5. At dt = 0.5, absolute jerks are 40, 24, 16, 32.
        let actions: Vec<u8> = [0.0, 1.0, 5.0, 7.0, 10.0, 16.0, 21.0]
            .into_iter().flat_map(f64::to_le_bytes).collect();
        let run = || lerobot_kinematics_json(
            &actions, 7, 1, &[], 0, &[0; 7], &[0, 1, 2, 3, 4, 5, 6], &[0; 7], &[0; 7],
            &[0; 7], &[0., 0.5, 1., 1.5, 2., 2.5, 3.], &[1; 7], &[0], 1., 1.,
        ).unwrap();
        let json = run();
        assert_eq!(json, run());
        assert!(json.contains(r#""median_step_l2":3.5,"unit_basis_norm_step":true"#));
        assert!(json.contains(r#""p99_arm_jerk_rad_s3":39.8,"duplicate_frame_pct":0.0"#));
        let steps = [1, 4, 2, 3, 6, 5].iter().enumerate().map(|(i, delta)| {
            format!(r#"{{"idx":{},"delta_l2":{delta}.0,"threshold":17.5}}"#, i + 1)
        }).collect::<Vec<_>>().join(",");
        assert!(json.ends_with(&format!(r#""flagged_steps":[],"step_series":[{steps}]}}"#)));
    }

    #[test]
    fn lerobot_rejects_inconsistent_shapes_without_reading_rows() {
        let kin = |states: &[u8], indices: &[u32]| {
            lerobot_kinematics_json(
                &[0; 8],
                1,
                1,
                states,
                0,
                &[0],
                &[0],
                &[0],
                &[0],
                &[0],
                &[0.0],
                &[0],
                indices,
                1.0,
                1.0,
            )
        };
        assert!(kin(&[], &[0]).is_ok());
        assert!(kin(&[1], &[0]).is_err());
        assert!(kin(&[], &[0, 0]).is_err());
        assert!(kin(&[], &[u32::MAX]).is_err());
    }

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let one_mb = vec![b'a'; 1_000_000];
        assert_eq!(
            hex(&sha256_bytes(&one_mb)),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn test_cdr_joint_trajectory_and_chunk_walk() {
        // Minimal valid LE JointTrajectory CDR with 1 joint and 1 point
        let mut body = Vec::new();
        body.extend_from_slice(&10i32.to_le_bytes()); // sec
        body.extend_from_slice(&500_000_000u32.to_le_bytes()); // nanosec
        body.extend_from_slice(&1u32.to_le_bytes()); // frame_id len=1 ("\0")
        body.push(0);
        while body.len() % 4 != 0 {
            body.push(0);
        }
        body.extend_from_slice(&1u32.to_le_bytes()); // n_joints=1
        body.extend_from_slice(&3u32.to_le_bytes()); // "j1\0"
        body.extend_from_slice(b"j1\0");
        while body.len() % 4 != 0 {
            body.push(0);
        }
        body.extend_from_slice(&1u32.to_le_bytes()); // n_pts=1
        // positions [1.5]
        body.extend_from_slice(&1u32.to_le_bytes());
        while body.len() % 8 != 0 {
            body.push(0);
        }
        body.extend_from_slice(&1.5f64.to_le_bytes());
        // velocities, accelerations, effort empty
        for _ in 0..3 {
            body.extend_from_slice(&0u32.to_le_bytes());
        }
        // time_from_start: 0s, 100ms
        body.extend_from_slice(&0i32.to_le_bytes());
        body.extend_from_slice(&100_000_000u32.to_le_bytes());

        let mut cdr = vec![0x00, 0x01, 0x00, 0x00];
        cdr.extend_from_slice(&body);
        let jt = decode_cdr_joint_trajectory(&cdr).unwrap();
        assert_eq!(jt.joint_names, vec!["j1".to_string()]);
        assert_eq!(jt.points.len(), 1);
        assert_eq!(jt.last_dur_ns, 100_000_000);

        // Wrap in MCAP Message (0x05) inside chunk bytes
        let mut msg_payload = Vec::new();
        msg_payload.extend_from_slice(&7u16.to_le_bytes());
        msg_payload.extend_from_slice(&42u32.to_le_bytes());
        msg_payload.extend_from_slice(&1_000_000u64.to_le_bytes());
        msg_payload.extend_from_slice(&1_000_000u64.to_le_bytes());
        msg_payload.extend_from_slice(&cdr);
        let mut chunk = Vec::new();
        chunk.push(0x05);
        chunk.extend_from_slice(&(msg_payload.len() as u64).to_le_bytes());
        chunk.extend_from_slice(&msg_payload);

        let j = walk_mcap_chunk_ros2_json(&chunk, &[7], &[SCHEMA_JOINT_TRAJECTORY], 100).unwrap();
        assert!(j.contains("\"cid\":7"), "{}", j);
        assert!(j.contains("\"k\":\"jt\""), "{}", j);
        assert!(j.contains("\"ld\":100000000"), "{}", j);
    }

    #[test]
    fn test_lerobot_kinematics_json_basic() {
        let acts: Vec<f64> = vec![
            0.0, 0.0,
            0.1, 0.0,
            0.2, 0.0,
            0.3, 0.0,
            0.4, 0.0,
            2.4, 0.0, // spike!
        ];
        let act_bytes: Vec<u8> = acts.iter().flat_map(|v| v.to_le_bytes()).collect();
        let has_state = vec![0u8; 6];
        let orig_idx: Vec<i64> = (0..6).collect();
        let episodes = vec![0i64; 6];
        let frame_idx: Vec<i64> = (0..6).collect();
        let has_fi = vec![1u8; 6];
        let ts: Vec<f64> = (0..6).map(|i| i as f64 * 0.05).collect();
        let has_ts = vec![1u8; 6];
        let cont = [0u32, 1u32];
        let out = lerobot_kinematics_json(
            &act_bytes, 6, 2,
            &[], 0, &has_state,
            &orig_idx, &episodes, &frame_idx, &has_fi,
            &ts, &has_ts, &cont, 1.0, 1.0,
        )
        .unwrap();
        assert!(out.contains("\"transitions_compared\":5"), "{}", out);
        assert!(out.contains("\"spike_count\":1"), "{}", out);
        assert!(out.contains("\"code\":\"P06\""), "{}", out);
    }

    fn motion_json(kind: u8, msg: &[u8]) -> String {
        let mut out = String::new();
        read_motion(kind, msg).unwrap()
            .append(&mut LimitedJson { out: &mut out, limit: MAX_NATIVE_JSON_BYTES }).unwrap();
        out
    }

    #[test]
    fn test_nf_flag_emitted_only_when_nonfinite() {
        // Finite JointState -> no "nf" key
        let js_ok = DecodedJointState {
            header_ts: 1.5,
            joint_names: vec!["j0".to_string()],
            positions: vec![0.25],
            velocities: vec![0.0],
            efforts: vec![],
        };
        let mut s_ok = String::new();
        write_joint_state_json(&mut s_ok, &js_ok);
        assert!(!s_ok.contains("\"nf\""), "{}", s_ok);

        // Non-finite JointState efforts -> "nf":true and "dnf":2
        let js_eff_nf = DecodedJointState {
            header_ts: 1.5,
            joint_names: vec!["j0".to_string()],
            positions: vec![0.25],
            velocities: vec![0.0],
            efforts: vec![f64::INFINITY, f64::NAN],
        };
        let mut s_eff_nf = String::new();
        write_joint_state_json(&mut s_eff_nf, &js_eff_nf);
        assert!(s_eff_nf.contains("\"nf\":true"), "{}", s_eff_nf);
        assert!(s_eff_nf.contains("\"dnf\":2"), "{}", s_eff_nf);

        // Non-finite JointState -> "nf":true (no "dnf" when efforts finite)
        let js_nan = DecodedJointState {
            header_ts: 1.5,
            joint_names: vec!["j0".to_string()],
            positions: vec![f64::NAN],
            velocities: vec![0.0],
            efforts: vec![],
        };
        let mut s_nan = String::new();
        write_joint_state_json(&mut s_nan, &js_nan);
        assert!(s_nan.contains("\"nf\":true"), "{}", s_nan);
        assert!(!s_nan.contains("\"dnf\""), "{}", s_nan);

        // Finite vs non-finite Twist
        let mut tw_ok = vec![0x00, 0x01, 0x00, 0x00];
        for v in [1.0f64, 0.0, 0.0, 0.0, 0.0, 0.5] {
            tw_ok.extend_from_slice(&v.to_le_bytes());
        }
        let s_tw_ok = motion_json(SCHEMA_TWIST, &tw_ok);
        assert!(!s_tw_ok.contains("\"nf\""), "{}", s_tw_ok);

        let mut tw_inf = vec![0x00, 0x01, 0x00, 0x00];
        for v in [f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.5] {
            tw_inf.extend_from_slice(&v.to_le_bytes());
        }
        let s_tw_inf = motion_json(SCHEMA_TWIST, &tw_inf);
        assert!(s_tw_inf.contains("\"nf\":true"), "{}", s_tw_inf);

        // Finite vs non-finite Odometry
        let build_odom = |cov0: f64| {
            let mut body = Vec::new();
            body.extend_from_slice(&1i32.to_le_bytes()); // sec
            body.extend_from_slice(&0u32.to_le_bytes()); // nsec
            body.extend_from_slice(&1u32.to_le_bytes()); // frame_id="\0"
            body.push(0);
            while body.len() % 4 != 0 { body.push(0); }
            body.extend_from_slice(&1u32.to_le_bytes()); // child_frame_id="\0"
            body.push(0);
            while body.len() % 8 != 0 { body.push(0); }
            for _ in 0..7 { body.extend_from_slice(&0.0f64.to_le_bytes()); } // pose
            body.extend_from_slice(&cov0.to_le_bytes()); // cov[0]
            for _ in 1..36 { body.extend_from_slice(&0.0f64.to_le_bytes()); } // cov[1..36]
            for _ in 0..6 { body.extend_from_slice(&0.0f64.to_le_bytes()); } // twist
            let mut cdr = vec![0x00, 0x01, 0x00, 0x00];
            cdr.extend_from_slice(&body);
            cdr
        };
        let s_odom_ok = motion_json(SCHEMA_ODOMETRY, &build_odom(0.1));
        assert!(!s_odom_ok.contains("\"nf\""), "{}", s_odom_ok);
        assert!(!s_odom_ok.contains("\"dnf\""), "{}", s_odom_ok);
        let s_odom_nf = motion_json(SCHEMA_ODOMETRY, &build_odom(f64::NEG_INFINITY));
        assert!(s_odom_nf.contains("\"nf\":true"), "{}", s_odom_nf);
        assert!(s_odom_nf.contains("\"dnf\":1"), "{}", s_odom_nf);
    }
}
