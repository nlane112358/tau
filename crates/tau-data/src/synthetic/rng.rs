//! Stable seed-to-stream mapping; no global RNG or external dependency.
#[derive(Debug, Clone)]
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64, path_id: u64) -> Self {
        let mut root = Self(seed ^ path_id.wrapping_mul(0x9e3779b97f4a7c15));
        Self(root.bits())
    }

    fn bits(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        // 52 bits and a half-unit offset guarantee 0 < u < 1.
        ((self.bits() >> 12) as f64 + 0.5) / 4503599627370496.0
    }

    pub(crate) fn normal_pair(&mut self) -> (f64, f64) {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform();
        (radius * angle.cos(), radius * angle.sin())
    }

    /// Knuth Poisson sampler; configuration bounds mean to <= 20.
    pub(crate) fn poisson(&mut self, mean: f64) -> u32 {
        if mean == 0.0 {
            return 0;
        }
        let limit = (-mean).exp();
        let mut product = self.uniform();
        let mut count = 0;
        while product > limit {
            count += 1;
            product *= self.uniform();
        }
        count
    }
}
