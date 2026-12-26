//! Fast zero-allocation real-valued autocorrelation via half-size radix-2 complex FFT.
//!
//! Computes exact linear autocorrelation `R[tau] = sum_{i=0}^{len-1-tau} x[i] * x[i+tau]`
//! for all lags `0..=max_lag` in `O(N log N)` time where `N = 2 * M` is a power of two
//! satisfying `N >= len + max_lag`.

use std::f32::consts::TAU;

/// Precomputed radix-2 half-size real-FFT autocorrelation engine (zero per-call heap allocations).
pub struct RealAutocorrFft {
    /// Logical real transform length `N = 2 * M` (power of two, >= 16).
    n: usize,
    /// Complex FFT length `M = N / 2`.
    m: usize,
    /// Bit-reversal permutation for length `M`.
    bitrev: Vec<usize>,
    /// Precomputed complex FFT twiddles per stage `(cos, -sin)` for forward length-`M` FFT.
    stage_twiddles: Vec<(f32, f32)>,
    /// Precomputed unpack/pack twiddles `W_N^k = (cos(2*pi*k/N), -sin(2*pi*k/N))` for `k in 0..=M/2`.
    wn_twiddles: Vec<(f32, f32)>,
    /// Reusable complex scratch buffers (`re`, `im`) of length `M`.
    re: Vec<f32>,
    im: Vec<f32>,
    /// Reusable real power spectrum buffer `P[0..=M]`.
    power: Vec<f32>,
}

impl RealAutocorrFft {
    /// Build a reusable autocorrelation FFT engine for logical real length `n` (power of two >= 16).
    pub fn new(n: usize) -> Self {
        assert!(n >= 16 && n.is_power_of_two(), "FFT size must be power of two >= 16");
        let m = n / 2;
        let log2_m = m.trailing_zeros() as usize;

        let mut bitrev = vec![0usize; m];
        for (i, slot) in bitrev.iter_mut().enumerate() {
            let mut x = i;
            let mut rev = 0usize;
            for _ in 0..log2_m {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            *slot = rev;
        }

        // Precompute radix-2 butterfly twiddles packed sequentially across stages.
        let mut stage_twiddles = Vec::with_capacity(m);
        let mut half = 1usize;
        while half < m {
            let step = half * 2;
            let angle_step = -TAU / step as f32;
            for j in 0..half {
                let ang = angle_step * j as f32;
                stage_twiddles.push((ang.cos(), ang.sin()));
            }
            half = step;
        }

        // Precompute W_N^k = e^{-i * 2*pi*k / N} for k in 0..=M/2.
        let half_m = m / 2;
        let mut wn_twiddles = Vec::with_capacity(half_m + 1);
        for k in 0..=half_m {
            let ang = -TAU * k as f32 / n as f32;
            wn_twiddles.push((ang.cos(), ang.sin()));
        }

        Self {
            n,
            m,
            bitrev,
            stage_twiddles,
            wn_twiddles,
            re: vec![0.0; m],
            im: vec![0.0; m],
            power: vec![0.0; m + 1],
        }
    }

    #[inline]
    pub fn real_len(&self) -> usize {
        self.n
    }

    /// Compute exact linear autocorrelation of `input` into `out_acf[0..=max_lag]`.
    /// Requires `input.len() + max_lag <= self.n` and `out_acf.len() > max_lag`.
    pub fn autocorrelate(&mut self, input: &[f32], max_lag: usize, out_acf: &mut [f32]) {
        debug_assert!(input.len() + max_lag <= self.n);
        debug_assert!(out_acf.len() > max_lag);

        let m = self.m;
        let half_m = m / 2;

        // 1. Pack zero-padded real input `x` into `M` complex pairs: z[j] = x[2j] + i * x[2j+1].
        let full_pairs = input.len() / 2;
        for j in 0..full_pairs {
            self.re[j] = input[2 * j];
            self.im[j] = input[2 * j + 1];
        }
        let mut clear_from = full_pairs;
        if input.len() % 2 == 1 {
            self.re[full_pairs] = input[input.len() - 1];
            self.im[full_pairs] = 0.0;
            clear_from += 1;
        }
        self.re[clear_from..m].fill(0.0);
        self.im[clear_from..m].fill(0.0);

        // 2. Forward M-point complex FFT.
        self.fft_complex_forward();

        // 3. Unpack N-point real power spectrum P[0..=M] = |X[k]|^2.
        let z0_re = self.re[0];
        let z0_im = self.im[0];
        let x0 = z0_re + z0_im;
        let xm = z0_re - z0_im;
        self.power[0] = x0 * x0;
        self.power[m] = xm * xm;

        let z_mid_re = self.re[half_m];
        let z_mid_im = self.im[half_m];
        self.power[half_m] = z_mid_re * z_mid_re + z_mid_im * z_mid_im;

        for k in 1..half_m {
            let mk = m - k;
            let z1_re = self.re[k];
            let z1_im = self.im[k];
            let z2_re = self.re[mk];
            let z2_im = -self.im[mk]; // Z[M - k]*

            // E[k] = 0.5 * (Z1 + Z2), O[k] = -0.5i * (Z1 - Z2)
            let e_re = 0.5 * (z1_re + z2_re);
            let e_im = 0.5 * (z1_im + z2_im);
            let o_re = 0.5 * (z1_im - z2_im);
            let o_im = -0.5 * (z1_re - z2_re);

            // B = W_N^k * O[k]
            let (wr, wi) = self.wn_twiddles[k];
            let b_re = wr * o_re - wi * o_im;
            let b_im = wr * o_im + wi * o_re;

            let xk_re = e_re + b_re;
            let xk_im = e_im + b_im;
            let xmk_re = e_re - b_re;
            let xmk_im = e_im - b_im;

            self.power[k] = xk_re * xk_re + xk_im * xk_im;
            self.power[mk] = xmk_re * xmk_re + xmk_im * xmk_im;
        }

        // 4. Pack real even power spectrum P[0..=M] back into M-point complex spectrum Y[0..M]
        //    and conjugate immediately so a forward M-point FFT computes the inverse!
        let p0 = self.power[0];
        let pm = self.power[m];
        // Y[0] = 0.5*(P0 + PM) + i * 0.5*(P0 - PM); conjugated -> im negated.
        self.re[0] = 0.5 * (p0 + pm);
        self.im[0] = -0.5 * (p0 - pm);

        // At k = M/2: E = P[M/2], O = 0 -> Y[M/2] = P[M/2].
        self.re[half_m] = self.power[half_m];
        self.im[half_m] = 0.0;

        for k in 1..half_m {
            let mk = m - k;
            let pk = self.power[k];
            let pmk = self.power[mk];

            let e = 0.5 * (pk + pmk);
            let diff = 0.5 * (pk - pmk);
            // O[k] = diff * (W_N^k)* = diff * (wr - i * wi)
            let (wr, wi) = self.wn_twiddles[k];
            let o_re = diff * wr;
            let o_im = -diff * wi;

            // Y[k] = E + i * O = (e - o_im) + i * o_re -> conjugated: (e - o_im) - i * o_re
            self.re[k] = e - o_im;
            self.im[k] = -o_re;

            // Y[M-k] = (E - i * O)* = (e + o_im) + i * o_re -> conjugated: (e + o_im) - i * o_re
            self.re[mk] = e + o_im;
            self.im[mk] = -o_re;
        }

        // 5. Inverse M-point complex FFT via forward FFT on conjugated spectrum:
        //    IFFT(Y) = conj(FFT(conj(Y))) / M.
        self.fft_complex_forward();

        let inv_m = 1.0_f32 / m as f32;
        let out_pairs = (max_lag + 1) / 2;
        for j in 0..out_pairs {
            out_acf[2 * j] = self.re[j] * inv_m;
            out_acf[2 * j + 1] = -self.im[j] * inv_m;
        }
        if (max_lag + 1) % 2 == 1 {
            out_acf[max_lag] = self.re[out_pairs] * inv_m;
        }
    }

    #[inline]
    fn fft_complex_forward(&mut self) {
        let m = self.m;
        let re = &mut self.re;
        let im = &mut self.im;

        // Bit-reversal permutation.
        for i in 0..m {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }

        // Iterative Cooley-Tukey radix-2 decimation-in-time butterflies.
        let mut tw_offset = 0usize;
        let mut half = 1usize;
        while half < m {
            let step = half * 2;
            let tws = &self.stage_twiddles[tw_offset..tw_offset + half];
            let mut base = 0usize;
            while base < m {
                for j in 0..half {
                    let i0 = base + j;
                    let i1 = i0 + half;
                    let (wr, wi) = tws[j];
                    let xr = re[i1];
                    let xi = im[i1];
                    let tr = wr * xr - wi * xi;
                    let ti = wr * xi + wi * xr;
                    let ur = re[i0];
                    let ui = im[i0];
                    re[i0] = ur + tr;
                    im[i0] = ui + ti;
                    re[i1] = ur - tr;
                    im[i1] = ui - ti;
                }
                base += step;
            }
            tw_offset += half;
            half = step;
        }
    }
}
