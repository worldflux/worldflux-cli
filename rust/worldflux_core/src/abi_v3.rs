//! ABI v3 zero-dependency kernels:
//! - Pure-Rust FIPS 180-4 SHA-256 (`sha256_bytes`)
//! - Exact IEEE-754 LeRobot kinematics auditor (`lerobot_kinematics_json`)
//! - Strict LE/BE ROS 2 CDR decoders (`JointTrajectory`, `JointState`, `Twist`, `TwistStamped`, `Odometry`)
//! - Single-pass MCAP chunk ROS 2 message walker (`walk_mcap_chunk_ros2_json`)

use std::collections::BTreeSet;

const MAX_CDR_JOINTS: usize = 2_048;
const MAX_CDR_TRAJ_POINTS: usize = 1_024;
const MAX_CDR_STR_LEN: usize = 1_024;
const MAX_CHUNK_JSON_BYTES: usize = 128 * 1024 * 1024;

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

#[inline]
pub(crate) fn json_push_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Write an IEEE-754 f64 using exact shortest round-trip formatting.
/// Non-finite values are encoded as `{"__nf":"nan"|"inf"|"-inf"}` so the JSON
/// stays strictly valid RFC 8259 and Python recovers exact bit-for-bit values.
#[inline]
pub(crate) fn json_push_f64(out: &mut String, v: f64) {
    if v.is_finite() {
        use std::fmt::Write;
        if v == 0.0 {
            if v.is_sign_negative() {
                out.push_str("-0.0");
            } else {
                out.push_str("0.0");
            }
        } else {
            let _ = write!(out, "{}", v);
        }
    } else if v.is_nan() {
        out.push_str("{\"__nf\":\"nan\"}");
    } else if v.is_sign_positive() {
        out.push_str("{\"__nf\":\"inf\"}");
    } else {
        out.push_str("{\"__nf\":\"-inf\"}");
    }
}

#[inline]
fn json_push_f64_slice(out: &mut String, vals: &[f64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_push_f64(out, v);
    }
    out.push(']');
}

#[inline]
fn json_push_f64_finite_slice(out: &mut String, vals: &[f64]) {
    out.push('[');
    for (i, &v) in vals.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if v == 0.0 {
            out.push_str(if v.is_sign_negative() { "-0.0" } else { "0.0" });
        } else {
            use std::fmt::Write;
            let _ = write!(out, "{}", v);
        }
    }
    out.push(']');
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
    for i in 0..16 {
        let j = i * 4;
        w[i] = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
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
    let mut chunks = data.chunks_exact(64);
    for chunk in &mut chunks {
        let block: &[u8; 64] = chunk.try_into().unwrap();
        sha256_compress(&mut state, block);
    }
    let rem = chunks.remainder();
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

#[inline]
fn read_f64_le(bytes: &[u8], idx: usize) -> f64 {
    let o = idx * 8;
    f64::from_le_bytes([
        bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3],
        bytes[o + 4], bytes[o + 5], bytes[o + 6], bytes[o + 7],
    ])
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
    let act_total = n_frames.checked_mul(dim).ok_or("n_frames * dim overflow")?;
    let act_bytes_exp = act_total.checked_mul(8).ok_or("actions byte length overflow")?;
    if actions_bytes.len() != act_bytes_exp {
        return Err("actions byte length mismatch");
    }
    if state_dim > 0 {
        let st_total = n_frames.checked_mul(state_dim).ok_or("n_frames * state_dim overflow")?;
        let st_bytes_exp = st_total.checked_mul(8).ok_or("states byte length overflow")?;
        if states_bytes.len() != st_bytes_exp {
            return Err("states byte length mismatch");
        }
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
    let mut jerk_mags: Vec<f64> = Vec::with_capacity(n_frames.saturating_sub(3));
    let mut duplicate_transitions: u64 = 0;

    let mut prev_vel: Vec<f64> = Vec::with_capacity(n_cont);
    let mut cur_vel: Vec<f64> = Vec::with_capacity(n_cont);
    let mut prev_acc: Vec<f64> = Vec::with_capacity(n_cont);
    let mut cur_acc: Vec<f64> = Vec::with_capacity(n_cont);
    let mut prev_delta: Vec<f64> = Vec::with_capacity(n_cont);
    let mut cur_delta: Vec<f64> = Vec::with_capacity(n_cont);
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
        cur_delta.clear();
        for &j_u32 in cont_idx {
            let j = j_u32 as usize;
            let diff_a = (read_f64_le(actions_bytes, cur_base + j) - read_f64_le(actions_bytes, prev_base + j))
                / action_unit_scale;
            cur_delta.push(diff_a);
            sum_sq += diff_a * diff_a;
        }
        let d_act = sum_sq.sqrt();
        if has_prev_delta && prev_delta.len() == cur_delta.len() {
            let mut dot = 0.0f64;
            for k in 0..cur_delta.len() {
                dot += prev_delta[k] * cur_delta[k];
            }
            reversal_pairs += 1;
            if dot < 0.0 {
                sign_reversal_count += 1;
            }
        }
        std::mem::swap(&mut prev_delta, &mut cur_delta);
        has_prev_delta = true;
        step_deltas.push(d_act);
        step_orig_indices.push(orig_idx[i]);
        if d_act < 1e-6 {
            duplicate_transitions += 1;
        }

        if non_mono_ts {
            has_prev_vel = false;
            has_prev_acc = false;
        } else {
            cur_vel.clear();
            for &j_u32 in cont_idx {
                let j = j_u32 as usize;
                let diff_a = (read_f64_le(actions_bytes, cur_base + j) - read_f64_le(actions_bytes, prev_base + j))
                    / action_unit_scale;
                cur_vel.push(diff_a / dt);
            }
            if has_prev_vel && prev_vel.len() == cur_vel.len() {
                cur_acc.clear();
                for k in 0..cur_vel.len() {
                    cur_acc.push((cur_vel[k] - prev_vel[k]) / dt);
                }
                if has_prev_acc && prev_acc.len() == cur_acc.len() {
                    let mut j_sq = 0.0f64;
                    for k in 0..cur_acc.len() {
                        let jk = (cur_acc[k] - prev_acc[k]) / dt;
                        j_sq += jk * jk;
                    }
                    jerk_mags.push(j_sq.sqrt());
                }
                std::mem::swap(&mut prev_acc, &mut cur_acc);
                has_prev_acc = true;
            }
            std::mem::swap(&mut prev_vel, &mut cur_vel);
            has_prev_vel = true;
        }

        if state_dim > 0 && has_state[i - 1] != 0 && has_state[i] != 0 {
            state_pairs_compared += 1;
            let sprev_base = (i - 1) * state_dim;
            let scur_base = i * state_dim;
            let mut s_sq = 0.0f64;
            for j in 0..state_dim {
                let diff_s = (read_f64_le(states_bytes, scur_base + j) - read_f64_le(states_bytes, sprev_base + j))
                    / action_unit_scale;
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

    let med = if step_deltas.len() >= 5 {
        let mut sorted = step_deltas.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[mid]
        } else {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        }
    } else {
        0.0
    };
    let threshold = if med > 0.0 {
        let cand = 5.0 * med;
        if cand > 0.75 { cand } else { 0.75 }
    } else {
        0.75
    };
    let thresh_r = r_half_up(threshold, 10000.0);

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

    let p99_jerk = if !jerk_mags.is_empty() {
        jerk_mags.sort_by(|a, b| a.total_cmp(b));
        let pos = 0.99 * ((jerk_mags.len() - 1) as f64);
        let lo = pos.floor() as usize;
        let hi = pos.ceil() as usize;
        jerk_mags[lo] + (pos - (lo as f64)) * (jerk_mags[hi] - jerk_mags[lo])
    } else {
        0.0
    };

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

    use std::fmt::Write;
    let mut out = String::with_capacity(320 + step_deltas.len() * 44);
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
    let mut first_flag = true;
    for (&s_idx, &d_val) in step_orig_indices.iter().zip(step_deltas.iter()) {
        if d_val > threshold {
            if !first_flag {
                out.push(',');
            }
            first_flag = false;
            let _ = write!(out, "{{\"idx\":{},\"code\":\"P06\",\"delta_l2\":", s_idx);
            json_push_f64(&mut out, r_half_up(d_val, 10000.0));
            out.push_str(",\"threshold\":");
            json_push_f64(&mut out, thresh_r);
            out.push('}');
        }
    }
    for &s_idx in &stale_flagged_indices {
        if !first_flag {
            out.push(',');
        }
        first_flag = false;
        let _ = write!(out, "{{\"idx\":{},\"code\":\"P11\"}}", s_idx);
    }
    out.push_str("],\"step_series\":[");
    for (i, (&s_idx, &d_val)) in step_orig_indices.iter().zip(step_deltas.iter()).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{{\"idx\":{},\"delta_l2\":", s_idx);
        json_push_f64(&mut out, r_half_up(d_val, 10000.0));
        out.push_str(",\"threshold\":");
        json_push_f64(&mut out, thresh_r);
        out.push('}');
    }
    out.push_str("]}");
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

#[inline]
fn cdr_f64_at(buf: &[u8], off: usize, le: bool) -> Result<f64, &'static str> {
    let end = off.checked_add(8).ok_or("CDR offset overflow")?;
    let s = buf.get(off..end).ok_or("Truncated CDR f64")?;
    Ok(if le {
        f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    } else {
        f64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    })
}

fn cdr_read_str_lossy(buf: &[u8], off: usize, le: bool) -> Result<(String, usize), &'static str> {
    let off = cdr_align(off, 4);
    let len = cdr_u32(buf, off, le)? as usize;
    let start = off.checked_add(4).ok_or("CDR str offset overflow")?;
    if len == 0 {
        return Err("Truncated CDR string payload");
    }
    let end = start.checked_add(len).ok_or("CDR str end overflow")?;
    let mut raw = buf.get(start..end).ok_or("Truncated CDR string payload")?;
    if raw.last() == Some(&0) {
        raw = &raw[..raw.len() - 1];
    }
    Ok((String::from_utf8_lossy(raw).into_owned(), end))
}

fn cdr_read_strict_str(buf: &[u8], off: usize, le: bool) -> Result<(String, usize), &'static str> {
    let off = cdr_align(off, 4);
    let len = cdr_u32(buf, off, le)? as usize;
    let start = off.checked_add(4).ok_or("CDR str offset overflow")?;
    if len == 0 || len > MAX_CDR_STR_LEN {
        return Err("Invalid or truncated CDR string payload");
    }
    let end = start.checked_add(len).ok_or("CDR str end overflow")?;
    let raw = buf.get(start..end).ok_or("Truncated CDR string payload")?;
    if raw.last() != Some(&0) {
        return Err("CDR string missing NUL terminator");
    }
    let inner = &raw[..raw.len() - 1];
    if inner.contains(&0) {
        return Err("CDR string contains embedded NUL byte");
    }
    let s = std::str::from_utf8(inner).map_err(|_| "Invalid UTF-8 in CDR string")?;
    Ok((s.to_owned(), end))
}

fn cdr_read_header(buf: &[u8], off: usize, le: bool, require_nul: bool) -> Result<(f64, usize), &'static str> {
    let off = cdr_align(off, 4);
    if off.checked_add(8).map_or(true, |e| e > buf.len()) {
        return Err("Truncated ROS 2 Header stamp");
    }
    let sec = cdr_i32(buf, off, le)?;
    let nanosec = cdr_u32(buf, off + 4, le)?;
    if nanosec >= 1_000_000_000 {
        return Err("Invalid ROS 2 Header nanosec (>= 1e9)");
    }
    let next_off = off + 8;
    let (_frame_id, after) = if require_nul {
        cdr_read_strict_str(buf, next_off, le)?
    } else {
        cdr_read_str_lossy(buf, next_off, le)?
    };
    let ts = (sec as f64) + (nanosec as f64) / 1e9;
    Ok((ts, after))
}

fn cdr_read_f64_seq(buf: &[u8], off: usize, count: usize, le: bool) -> Result<(Vec<f64>, usize), &'static str> {
    let off = cdr_align(off, 8);
    let need = count.checked_mul(8).ok_or("CDR f64 seq overflow")?;
    let end = off.checked_add(need).ok_or("CDR f64 seq end overflow")?;
    if end > buf.len() {
        return Err("Truncated CDR float64 sequence");
    }
    let mut vals = Vec::with_capacity(count);
    for i in 0..count {
        vals.push(cdr_f64_at(buf, off + i * 8, le)?);
    }
    Ok((vals, end))
}

fn cdr_read_f64_dyn_array(buf: &[u8], off: usize, le: bool) -> Result<(Vec<f64>, usize), &'static str> {
    let off = cdr_align(off, 4);
    let n = cdr_u32(buf, off, le)? as usize;
    let after_len = off + 4;
    if n == 0 {
        return Ok((Vec::new(), after_len));
    }
    cdr_read_f64_seq(buf, after_len, n, le)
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

pub struct DecodedJointTrajectory {
    pub header_ts: f64,
    pub joint_names: Vec<String>,
    pub points: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, i64)>,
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
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for _ in 0..n_joints {
        let (jn, next) = cdr_read_strict_str(body, off, le)?;
        if jn.is_empty() || !seen.insert(jn.clone()) {
            return Err("JointTrajectory contains empty or duplicate joint name");
        }
        joint_names.push(jn);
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
        if off.checked_add(8).map_or(true, |e| e > body.len()) {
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

pub fn write_joint_trajectory_json(out: &mut String, jt: &DecodedJointTrajectory) {
    use std::fmt::Write;
    out.push_str("{\"k\":\"jt\",\"ht\":");
    json_push_f64(out, jt.header_ts);
    let _ = write!(out, ",\"ld\":{},\"jn\":[", jt.last_dur_ns);
    for (i, jn) in jt.joint_names.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_push_str(out, jn);
    }
    out.push_str("],\"pts\":[");
    for (i, (pos, vel, acc, eff, dur)) in jt.points.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('[');
        json_push_f64_finite_slice(out, pos);
        out.push(',');
        json_push_f64_finite_slice(out, vel);
        out.push(',');
        json_push_f64_finite_slice(out, acc);
        out.push(',');
        json_push_f64_finite_slice(out, eff);
        let _ = write!(out, ",{}]", dur);
    }
    out.push_str("]}");
}

pub fn decode_cdr_joint_trajectory_json(msg_bytes: &[u8]) -> Result<String, &'static str> {
    let jt = decode_cdr_joint_trajectory(msg_bytes)?;
    let mut out = String::with_capacity(256);
    write_joint_trajectory_json(&mut out, &jt);
    Ok(out)
}

pub struct DecodedJointState {
    pub header_ts: f64,
    pub joint_names: Vec<String>,
    pub positions: Vec<f64>,
    pub velocities: Vec<f64>,
    pub efforts: Vec<f64>,
}

pub fn decode_cdr_joint_state(msg_bytes: &[u8]) -> Result<DecodedJointState, &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    let (ts, mut off) = cdr_read_header(body, 0, le, false)?;
    off = cdr_align(off, 4);
    let n_names = cdr_u32(body, off, le)? as usize;
    off += 4;
    if n_names > (body.len() - off) / 4 {
        return Err("Invalid JointState name array length in CDR payload");
    }
    let mut joint_names = Vec::with_capacity(n_names);
    for _ in 0..n_names {
        let (jn, next) = cdr_read_str_lossy(body, off, le)?;
        joint_names.push(jn);
        off = next;
    }
    let (positions, next1) = cdr_read_f64_dyn_array(body, off, le)?;
    let (velocities, next2) = cdr_read_f64_dyn_array(body, next1, le)?;
    // M01: Only treat efforts as absent when payload ends cleanly at next2; propagate truncation errors.
    let efforts = if next2 >= body.len() {
        Vec::new()
    } else {
        let (eff, _) = cdr_read_f64_dyn_array(body, next2, le)?;
        eff
    };
    Ok(DecodedJointState {
        header_ts: ts,
        joint_names,
        positions,
        velocities,
        efforts,
    })
}

pub fn write_joint_state_json(out: &mut String, js: &DecodedJointState) {
    let dropped_nf = js.efforts.iter().filter(|v| !v.is_finite()).count();
    let has_nf = !js.header_ts.is_finite()
        || js.positions.iter().any(|v| !v.is_finite())
        || js.velocities.iter().any(|v| !v.is_finite())
        || dropped_nf > 0;
    out.push_str("{\"k\":\"js\",\"ht\":");
    json_push_f64(out, js.header_ts);
    out.push_str(",\"jn\":[");
    for (i, jn) in js.joint_names.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_push_str(out, jn);
    }
    out.push_str("],\"p\":");
    json_push_f64_slice(out, &js.positions);
    out.push_str(",\"v\":");
    json_push_f64_slice(out, &js.velocities);
    out.push_str(",\"e\":");
    json_push_f64_slice(out, &js.efforts);
    if has_nf {
        out.push_str(",\"nf\":true");
    }
    if dropped_nf > 0 {
        use std::fmt::Write;
        let _ = write!(out, ",\"dnf\":{}", dropped_nf);
    }
    out.push('}');
}

pub fn decode_cdr_joint_state_json(msg_bytes: &[u8]) -> Result<String, &'static str> {
    let js = decode_cdr_joint_state(msg_bytes)?;
    let mut out = String::with_capacity(256);
    write_joint_state_json(&mut out, &js);
    Ok(out)
}

fn decode_cdr_twist_json(out: &mut String, msg_bytes: &[u8]) -> Result<(), &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    if body.len() < 48 {
        return Err("Truncated Twist CDR body");
    }
    let vx = cdr_f64_at(body, 0, le)?;
    let vy = cdr_f64_at(body, 8, le)?;
    let vz = cdr_f64_at(body, 16, le)?;
    let ax = cdr_f64_at(body, 24, le)?;
    let ay = cdr_f64_at(body, 32, le)?;
    let az = cdr_f64_at(body, 40, le)?;
    let dropped_nf = usize::from(!vz.is_finite())
        + usize::from(!ax.is_finite())
        + usize::from(!ay.is_finite());
    let has_nf = !vx.is_finite() || !vy.is_finite() || !az.is_finite() || dropped_nf > 0;
    out.push_str("{\"k\":\"tw\",\"vx\":");
    json_push_f64(out, vx);
    out.push_str(",\"vy\":");
    json_push_f64(out, vy);
    out.push_str(",\"az\":");
    json_push_f64(out, az);
    if has_nf {
        out.push_str(",\"nf\":true");
    }
    if dropped_nf > 0 {
        use std::fmt::Write;
        let _ = write!(out, ",\"dnf\":{}", dropped_nf);
    }
    out.push('}');
    Ok(())
}

fn decode_cdr_twist_stamped_json(out: &mut String, msg_bytes: &[u8]) -> Result<(), &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    let (ts, off) = cdr_read_header(body, 0, le, false)?;
    let (tw, _) = cdr_read_f64_seq(body, off, 6, le)?;
    let dropped_nf = usize::from(!tw[2].is_finite())
        + usize::from(!tw[3].is_finite())
        + usize::from(!tw[4].is_finite());
    let has_nf = !ts.is_finite() || !tw[0].is_finite() || !tw[1].is_finite() || !tw[5].is_finite() || dropped_nf > 0;
    out.push_str("{\"k\":\"tws\",\"ht\":");
    json_push_f64(out, ts);
    out.push_str(",\"vx\":");
    json_push_f64(out, tw[0]);
    out.push_str(",\"vy\":");
    json_push_f64(out, tw[1]);
    out.push_str(",\"az\":");
    json_push_f64(out, tw[5]);
    if has_nf {
        out.push_str(",\"nf\":true");
    }
    if dropped_nf > 0 {
        use std::fmt::Write;
        let _ = write!(out, ",\"dnf\":{}", dropped_nf);
    }
    out.push('}');
    Ok(())
}

fn decode_cdr_odometry_json(out: &mut String, msg_bytes: &[u8]) -> Result<(), &'static str> {
    let (le, body) = parse_cdr_encap(msg_bytes)?;
    let (ts, off0) = cdr_read_header(body, 0, le, false)?;
    let (_, off1) = cdr_read_str_lossy(body, off0, le)?;
    let (pose, off2) = cdr_read_f64_seq(body, off1, 7, le)?;
    let (pose_cov, off3) = cdr_read_f64_seq(body, off2, 36, le)?;
    let (twist, off4) = cdr_read_f64_seq(body, off3, 6, le)?;
    let twist_cov_nf = if off4 < body.len() {
        let (twist_cov, _) = cdr_read_f64_seq(body, off4, 36, le)?;
        twist_cov.iter().filter(|v| !v.is_finite()).count()
    } else {
        0
    };
    let dropped_nf = pose[2..7].iter().filter(|v| !v.is_finite()).count()
        + pose_cov.iter().filter(|v| !v.is_finite()).count()
        + twist[2..5].iter().filter(|v| !v.is_finite()).count()
        + twist_cov_nf;
    let has_nf = !ts.is_finite()
        || pose.iter().any(|v| !v.is_finite())
        || !twist[0].is_finite()
        || !twist[1].is_finite()
        || !twist[5].is_finite()
        || dropped_nf > 0;
    out.push_str("{\"k\":\"odom\",\"ht\":");
    json_push_f64(out, ts);
    out.push_str(",\"pose\":");
    json_push_f64_slice(out, &pose);
    out.push_str(",\"cov0\":");
    json_push_f64(out, pose_cov[0]);
    out.push_str(",\"vx\":");
    json_push_f64(out, twist[0]);
    out.push_str(",\"vy\":");
    json_push_f64(out, twist[1]);
    out.push_str(",\"az\":");
    json_push_f64(out, twist[5]);
    if has_nf {
        out.push_str(",\"nf\":true");
    }
    if dropped_nf > 0 {
        use std::fmt::Write;
        let _ = write!(out, ",\"dnf\":{}", dropped_nf);
    }
    out.push('}');
    Ok(())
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
    let mut off: usize = 0;
    let total = chunk.len();
    let mut out = String::with_capacity(1024.min(total.saturating_mul(2) + 64));
    out.push_str("{\"records\":[");
    let mut emitted: usize = 0;
    let mut msg_count: i64 = 0;
    let mut schema_or_channel_mutated = false;
    use std::fmt::Write;

    while off < total {
        // H01: Enforce output JSON memory ceiling unconditionally on every record before appending.
        if out.len().saturating_add(128) > MAX_CHUNK_JSON_BYTES {
            return Err("Decoded chunk JSON exceeds safety cap");
        }
        if off.checked_add(9).map_or(true, |e| e > total) {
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

        if emitted > 0 {
            out.push(',');
        }
        emitted += 1;

        if op == 0x03 || op == 0x04 {
            // Mid-chunk Schema/Channel definition invalidates the prebuilt channel_ids/schema_kinds table.
            schema_or_channel_mutated = true;
            let _ = write!(out, "{{\"fb\":true,\"op\":{},\"at\":{},\"len\":{}}}", op, rec_at, rlen);
            continue;
        }
        if op != 0x05 || schema_or_channel_mutated {
            let _ = write!(out, "{{\"fb\":true,\"op\":{},\"at\":{},\"len\":{}}}", op, rec_at, rlen);
            continue;
        }
        if payload.len() < 22 {
            return Err("Truncated MCAP Message record in chunk");
        }
        // M03: max_messages == 0 decodes ZERO messages; negative means unlimited.
        if max_messages >= 0 && msg_count >= max_messages {
            let _ = write!(out, "{{\"fb\":true,\"op\":5,\"at\":{},\"len\":{}}}", rec_at, rlen);
            continue;
        }
        msg_count += 1;

        let cid = u16::from_le_bytes([payload[0], payload[1]]);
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

        let mut kind = SCHEMA_UNKNOWN;
        for (i, &id) in channel_ids.iter().enumerate() {
            if id == cid {
                kind = schema_kinds[i];
                break;
            }
        }

        let mut decoded_tmp = String::new();
        let rem_cap = MAX_CHUNK_JSON_BYTES.saturating_sub(out.len().saturating_add(128));
        // N-H01: Pre-check serialized element count budget before building temporary JSON buffers.
        let ok = if rem_cap < 64 {
            return Err("Decoded chunk JSON exceeds safety cap");
        } else {
            match kind {
                SCHEMA_JOINT_TRAJECTORY => match decode_cdr_joint_trajectory(msg_bytes) {
                    Ok(jt) => {
                        let est_floats: usize = jt
                            .points
                            .iter()
                            .map(|(p, v, a, e, _)| p.len() + v.len() + a.len() + e.len())
                            .sum();
                        if est_floats.saturating_mul(4) > rem_cap {
                            return Err("Decoded chunk JSON exceeds safety cap");
                        }
                        write_joint_trajectory_json(&mut decoded_tmp, &jt);
                        if decoded_tmp.len() > rem_cap {
                            return Err("Decoded chunk JSON exceeds safety cap");
                        }
                        true
                    }
                    Err(_) => false,
                },
                SCHEMA_JOINT_STATE => match decode_cdr_joint_state(msg_bytes) {
                    Ok(js) => {
                        let est_floats = js.positions.len() + js.velocities.len() + js.efforts.len();
                        if est_floats.saturating_mul(4) > rem_cap {
                            return Err("Decoded chunk JSON exceeds safety cap");
                        }
                        write_joint_state_json(&mut decoded_tmp, &js);
                        if decoded_tmp.len() > rem_cap {
                            return Err("Decoded chunk JSON exceeds safety cap");
                        }
                        true
                    }
                    Err(_) => false,
                },
                SCHEMA_TWIST => decode_cdr_twist_json(&mut decoded_tmp, msg_bytes).is_ok(),
                SCHEMA_TWIST_STAMPED => decode_cdr_twist_stamped_json(&mut decoded_tmp, msg_bytes).is_ok(),
                SCHEMA_ODOMETRY => decode_cdr_odometry_json(&mut decoded_tmp, msg_bytes).is_ok(),
                _ => false,
            }
        };

        if ok {
            if out.len().saturating_add(decoded_tmp.len()).saturating_add(128) > MAX_CHUNK_JSON_BYTES {
                return Err("Decoded chunk JSON exceeds safety cap");
            }
            let _ = write!(
                out,
                "{{\"cid\":{},\"seq\":{},\"log\":{},\"pub\":{},\"at\":{},\"d\":{}}}",
                cid, seq, log_ns, pub_ns, rec_at, decoded_tmp
            );
        } else {
            let _ = write!(out, "{{\"fb\":true,\"op\":5,\"at\":{},\"len\":{}}}", rec_at, rlen);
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
            use std::fmt::Write;
            let _ = write!(s, "{:02x}", b);
        }
        s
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
        let mut s_tw_ok = String::new();
        decode_cdr_twist_json(&mut s_tw_ok, &tw_ok).unwrap();
        assert!(!s_tw_ok.contains("\"nf\""), "{}", s_tw_ok);

        let mut tw_inf = vec![0x00, 0x01, 0x00, 0x00];
        for v in [f64::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.5] {
            tw_inf.extend_from_slice(&v.to_le_bytes());
        }
        let mut s_tw_inf = String::new();
        decode_cdr_twist_json(&mut s_tw_inf, &tw_inf).unwrap();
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
        let mut s_odom_ok = String::new();
        decode_cdr_odometry_json(&mut s_odom_ok, &build_odom(0.1)).unwrap();
        assert!(!s_odom_ok.contains("\"nf\""), "{}", s_odom_ok);
        assert!(!s_odom_ok.contains("\"dnf\""), "{}", s_odom_ok);
        let mut s_odom_nf = String::new();
        decode_cdr_odometry_json(&mut s_odom_nf, &build_odom(f64::NEG_INFINITY)).unwrap();
        assert!(s_odom_nf.contains("\"nf\":true"), "{}", s_odom_nf);
        assert!(s_odom_nf.contains("\"dnf\":1"), "{}", s_odom_nf);
    }
}
