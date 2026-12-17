use burn::{
    module::Module,
    nn::{Initializer, Linear, LinearConfig},
    prelude::*,
    tensor::activation::gelu,
};

pub(crate) const FLOOR: f64 = 1e-8;
pub(crate) const HIDDEN: usize = 32;
pub(crate) const BOUND: f64 = 2.0;

/// Positive, bounded multiplicative correction to raw EWMA variance.
#[derive(Module, Debug)]
pub(crate) struct VarianceNet<B: Backend> {
    pub(crate) hidden: Linear<B>,
    pub(crate) residual: Linear<B>,
}

impl<B: Backend> VarianceNet<B> {
    pub(crate) fn new(inputs: usize, device: &B::Device) -> Self {
        Self {
            hidden: LinearConfig::new(inputs, HIDDEN).init(device),
            residual: LinearConfig::new(HIDDEN, 1)
                .with_initializer(Initializer::Zeros)
                .init(device),
        }
    }

    pub(crate) fn forward(&self, features: Tensor<B, 2>, baseline: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = gelu(self.hidden.forward(features));
        let correction = self.residual.forward(hidden).tanh() * BOUND;
        baseline.clamp_min(FLOOR) * correction.exp()
    }
}

pub(crate) fn qlike<B: Backend>(prediction: Tensor<B, 2>, target: Tensor<B, 2>) -> Tensor<B, 1> {
    // The model is strictly positive; no extra floor here, so evaluation and
    // training use the same forecast, including downward corrections.
    (prediction.clone().log() + target / prediction).mean()
}
