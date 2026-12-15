//! CPU reference implementations of the CoupledDelta operator:
//! - [`scan`]: the plain sequential recurrence (ground truth).
//! - [`chunked`]: the exact WY chunked kernel (same math, block-parallel form).

use crate::Shape;

#[inline]
fn dot(x: &[f32], y: &[f32]) -> f32 {
    let mut s = 0.0f32;
    for i in 0..x.len() {
        s += x[i] * y[i];
    }
    s
}

#[inline]
fn clamp_gates(a: f32, b: f32) -> (f32, f32) {
    (a.clamp(1e-30, 1.0), b.clamp(0.0, 1.0))
}

/// Sequential scan of the CoupledDelta recurrence.
///
/// `S_t = a_t * (S_{t-1} + b_t * (v_t - S_{t-1} k_t) k_t^T)`, `o_t = S_t q_t`.
pub fn scan(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    initial_state: Option<&[f32]>,
    shape: Shape,
) -> (Vec<f32>, Vec<f32>) {
    let Shape { b: bs, h, t, d } = shape;
    let bh = bs * h;
    let mut out = vec![0.0f32; bh * t * d];
    let mut state = vec![0.0f32; bh * d * d];
    if let Some(s0) = initial_state {
        state.copy_from_slice(s0);
    }
    // S layout: [d_v, d_k] row-major (as in the reference).
    let mut s = vec![0.0f32; d * d];
    let mut kt = vec![0.0f32; d];
    let mut vt = vec![0.0f32; d];
    let mut qt = vec![0.0f32; d];
    let mut proj = vec![0.0f32; d];
    let mut err = vec![0.0f32; d];

    for bh_i in 0..bh {
        s.copy_from_slice(&state[bh_i * d * d..(bh_i + 1) * d * d]);
        for ti in 0..t {
            let qkv_off = (bh_i * t + ti) * d;
            let g_off = bh_i * t + ti;
            kt.copy_from_slice(&k[qkv_off..qkv_off + d]);
            vt.copy_from_slice(&v[qkv_off..qkv_off + d]);
            qt.copy_from_slice(&q[qkv_off..qkv_off + d]);
            let (at, bt) = clamp_gates(a[g_off], b[g_off]);
            // proj = S k
            for r in 0..d {
                proj[r] = dot(&s[r * d..(r + 1) * d], &kt);
            }
            for i in 0..d {
                err[i] = vt[i] - proj[i];
            }
            // S = a * (S + b * err (x) k)
            for r in 0..d {
                for c in 0..d {
                    s[r * d + c] = at * (s[r * d + c] + bt * err[r] * kt[c]);
                }
            }
            // o = S q
            for r in 0..d {
                out[qkv_off + r] = dot(&s[r * d..(r + 1) * d], &qt);
            }
        }
        state[bh_i * d * d..(bh_i + 1) * d * d].copy_from_slice(&s);
    }
    (out, state)
}

/// Exact WY chunked kernel (batched over chunks, sequential over the d x d state).
///
/// Port of the reference fast kernel `coupled_delta_chunked`: all per-chunk WY
/// matrices are built independently of the incoming state; only the small
/// state rollout is sequential.
pub fn chunked(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    initial_state: Option<&[f32]>,
    chunk_size: usize,
    shape: Shape,
) -> (Vec<f32>, Vec<f32>) {
    assert!(chunk_size >= 1, "chunk_size must be >= 1");
    let Shape { b: bs, h, t, d } = shape;
    let bh = bs * h;
    let c = chunk_size;
    let nc = t.div_ceil(c);
    let mut out = vec![0.0f32; bh * t * d];
    let mut state = vec![0.0f32; bh * d * d];
    if let Some(s0) = initial_state {
        state.copy_from_slice(s0);
    }
    if t == 0 {
        return (out, state);
    }

    // Per-chunk scratch (reused).
    let mut qc = vec![0.0f32; c * d];
    let mut kc = vec![0.0f32; c * d];
    let mut vc = vec![0.0f32; c * d];
    let mut ac = vec![1.0f32; c];
    let mut bc = vec![0.0f32; c];
    let mut g = vec![0.0f32; c];
    let mut gp = vec![0.0f32; c];
    let mut eg = vec![0.0f32; c];
    let mut gvec = vec![0.0f32; c];
    let mut w = vec![0.0f32; c * c];
    let mut am = vec![0.0f32; c * c];
    let mut dm = vec![0.0f32; c * c];
    let mut aek = vec![0.0f32; c * d];
    let mut av = vec![0.0f32; c * d];
    let mut os = vec![0.0f32; c * d];
    let mut oc = vec![0.0f32; c * d];
    let mut mt = vec![0.0f32; d * d];
    let mut sct = vec![0.0f32; d * d];
    let mut tt = vec![0.0f32; d * d]; // T = S^T
    let mut tt_next = vec![0.0f32; d * d];
    let mut row = vec![0.0f32; c];

    for bh_i in 0..bh {
        // T = S^T
        for r in 0..d {
            for col in 0..d {
                tt[r * d + col] = state[bh_i * d * d + col * d + r];
            }
        }
        for ci in 0..nc {
            let start = ci * c;
            let len = (t - start).min(c);
            // Gather chunk (zero pad q/k/v, a=1, b=0).
            for i in 0..c {
                ac[i] = 1.0;
                bc[i] = 0.0;
                for j in 0..d {
                    qc[i * d + j] = 0.0;
                    kc[i * d + j] = 0.0;
                    vc[i * d + j] = 0.0;
                }
            }
            for i in 0..len {
                let src = (bh_i * t + start + i) * d;
                let gsrc = bh_i * t + start + i;
                qc[i * d..(i + 1) * d].copy_from_slice(&q[src..src + d]);
                kc[i * d..(i + 1) * d].copy_from_slice(&k[src..src + d]);
                vc[i * d..(i + 1) * d].copy_from_slice(&v[src..src + d]);
                ac[i] = a[gsrc];
                bc[i] = b[gsrc];
            }
            for i in 0..c {
                let (ai, bi) = clamp_gates(ac[i], bc[i]);
                ac[i] = ai;
                bc[i] = bi;
            }

            // G = cumsum(log a), Gprev = G - log a
            let mut acc = 0.0f32;
            for i in 0..c {
                acc += ac[i].ln();
                g[i] = acc;
                gp[i] = acc - ac[i].ln();
            }
            let gc = g[c - 1];
            for i in 0..c {
                eg[i] = gp[i].exp();
                gvec[i] = (gc - gp[i]).min(0.0).exp() * bc[i];
            }

            // W = I + strict_tril(exp(Gp_t - Gp_i) b_i (k_i . k_t))
            for ti in 0..c {
                for ii in 0..c {
                    w[ti * c + ii] = if ti == ii {
                        1.0
                    } else if ti > ii {
                        let kk = dot(&kc[ti * d..(ti + 1) * d], &kc[ii * d..(ii + 1) * d]);
                        (gp[ti] - gp[ii]).min(0.0).exp() * bc[ii] * kk
                    } else {
                        0.0
                    };
                }
            }
            // A = W^{-1}: row-wise forward substitution (unit lower triangular).
            for ti in 0..c {
                for j in 0..c {
                    row[j] = if j == ti { 1.0 } else { 0.0 };
                }
                // row -= sum_{i<t} W[t][i] * A[i][:]
                for ii in 0..ti {
                    let w_ti = w[ti * c + ii];
                    if w_ti != 0.0 {
                        for j in 0..c {
                            row[j] -= w_ti * am[ii * c + j];
                        }
                    }
                }
                am[ti * c..(ti + 1) * c].copy_from_slice(&row);
            }

            // AEK = A (Eg * K), AV = A V
            for ti in 0..c {
                for j in 0..d {
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    for ii in 0..c {
                        let a_ti = am[ti * c + ii];
                        s1 += a_ti * eg[ii] * kc[ii * d + j];
                        s2 += a_ti * vc[ii * d + j];
                    }
                    aek[ti * d + j] = s1;
                    av[ti * d + j] = s2;
                }
            }

            // D = lower_tril(exp(G_t - Gp_i) b_i (q_t . k_i))
            for ti in 0..c {
                for ii in 0..c {
                    dm[ti * c + ii] = if ti >= ii {
                        let qk = dot(&qc[ti * d..(ti + 1) * d], &kc[ii * d..(ii + 1) * d]);
                        (g[ti] - gp[ii]).min(0.0).exp() * bc[ii] * qk
                    } else {
                        0.0
                    };
                }
            }

            // OS = exp(G) Q - D AEK, OC = D AV
            for ti in 0..c {
                let egt = g[ti].exp();
                for j in 0..d {
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    for ii in 0..c {
                        let d_ti = dm[ti * c + ii];
                        s1 += d_ti * aek[ii * d + j];
                        s2 += d_ti * av[ii * d + j];
                    }
                    os[ti * d + j] = egt * qc[ti * d + j] - s1;
                    oc[ti * d + j] = s2;
                }
            }

            // MT = K^T (AEK * g), SCT = K^T (AV * g)
            for r in 0..d {
                for col in 0..d {
                    let mut s1 = 0.0f32;
                    let mut s2 = 0.0f32;
                    for ti in 0..c {
                        let kk = kc[ti * d + r];
                        s1 += kk * aek[ti * d + col] * gvec[ti];
                        s2 += kk * av[ti * d + col] * gvec[ti];
                    }
                    mt[r * d + col] = s1;
                    sct[r * d + col] = s2;
                }
            }

            // Rollout: out = OS T + OC; T = Ec T - MT T + SCT.
            let ec = gc.exp();
            for ti in 0..c {
                for j in 0..d {
                    let mut s1 = 0.0f32;
                    for m in 0..d {
                        s1 += os[ti * d + m] * tt[m * d + j];
                    }
                    if start + ti < t {
                        out[(bh_i * t + start + ti) * d + j] = s1 + oc[ti * d + j];
                    }
                }
            }
            for r in 0..d {
                for col in 0..d {
                    let mut s1 = 0.0f32;
                    for m in 0..d {
                        s1 += mt[r * d + m] * tt[m * d + col];
                    }
                    tt_next[r * d + col] = ec * tt[r * d + col] - s1 + sct[r * d + col];
                }
            }
            tt.copy_from_slice(&tt_next);
        }
        // state = T^T
        for r in 0..d {
            for col in 0..d {
                state[bh_i * d * d + r * d + col] = tt[col * d + r];
            }
        }
    }
    (out, state)
}
