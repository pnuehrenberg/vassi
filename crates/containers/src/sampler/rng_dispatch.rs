//! The choice between the RNG of a sampler and one from the caller.

/// Run `body` with the RNG in `$rng`, or without one with a copy of `self.rng`.
/// Returns `(result, rng)`, where `rng` is the RNG for the next sampler. One from
/// the caller leaves `self.rng` as it was.
///
/// The body is generic over the RNG type, which a closure cannot be.
///
/// ```ignore
/// let (picked, new_rng) = dispatch_rng!(self, rng, |active| {
///     self.subsample_with_rng(size, min_per_stratum, active)?
/// });
/// ```
macro_rules! dispatch_rng {
    ($self:expr, $rng:expr, |$active:ident| $body:block) => {{
        match $rng {
            Some($active) => {
                let result = $body;
                (result, $self.rng.clone())
            }
            None => {
                let mut owned_rng = $self.rng.clone();
                let result = {
                    let $active = &mut owned_rng;
                    $body
                };
                (result, owned_rng)
            }
        }
    }};
}

pub(crate) use dispatch_rng;
