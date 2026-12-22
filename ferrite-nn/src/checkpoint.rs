//! Resumable training checkpoints: weights + AdamW moments + step + data-sampler state.
//!
//! A checkpoint holds everything a run needs to continue *exactly* as if it had never stopped
//! (the `resume_is_bit_identical` test checks this). One safetensors file:
//!
//! | tensor name        | contents                                   |
//! |--------------------|--------------------------------------------|
//! | `<param>`          | the weights, same names as `Gpt::save`     |
//! | `opt.m.<param>`    | AdamW first moment                         |
//! | `opt.v.<param>`    | AdamW second moment                        |
//!
//! Metadata: `step` (next step to run), `rng` (sampler state), `adam_step`, plus caller extras.
//!
//! Files are written to `<path>.tmp` and then renamed, so a crash mid-write (the machine running
//! out of memory, a laptop lid closing) never leaves a truncated checkpoint behind.

use std::io;

use ferrite_core::{Tensor, safetensors};

use crate::{AdamW, Gpt};

pub struct Resume {
    pub step: u64,
    pub rng: u64,
    pub metadata: Vec<(String, String)>,
}

pub fn save(
    path: &str,
    model: &Gpt,
    opt: &AdamW,
    step: u64,
    rng: u64,
    extra: &[(&str, &str)],
) -> io::Result<()> {
    let params = model.parameters();
    let mut owned: Vec<(String, Tensor)> = params.clone();
    for ((name, p), (m, v)) in params.iter().zip(opt.moments()) {
        owned.push((
            format!("opt.m.{name}"),
            Tensor::from_vec(m.clone(), p.shape()),
        ));
        owned.push((
            format!("opt.v.{name}"),
            Tensor::from_vec(v.clone(), p.shape()),
        ));
    }
    let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(n, t)| (n.as_str(), t)).collect();
    let (step_s, rng_s, adam_s) = (
        step.to_string(),
        rng.to_string(),
        opt.steps_taken().to_string(),
    );
    let mut meta: Vec<(&str, &str)> =
        vec![("step", &step_s), ("rng", &rng_s), ("adam_step", &adam_s)];
    meta.extend_from_slice(extra);

    let tmp = format!("{path}.tmp");
    safetensors::save(&tmp, &refs, &meta)?;
    std::fs::rename(&tmp, path)
}

/// Load weights into `model` and moments into `opt`; returns where to continue from.
pub fn load(path: &str, model: &Gpt, opt: &mut AdamW) -> io::Result<Resume> {
    let bad = |m: String| io::Error::new(io::ErrorKind::InvalidData, m);
    model.load_weights(path)?;
    let st = safetensors::SafeTensors::load(path)?;
    let mut state = Vec::new();
    for (name, _) in model.parameters() {
        let get = |k: String| {
            st.values(&k)
                .map(<[f32]>::to_vec)
                .ok_or_else(|| bad(format!("missing {k}")))
        };
        state.push((get(format!("opt.m.{name}"))?, get(format!("opt.v.{name}"))?));
    }
    let meta = |k: &str| -> io::Result<u64> {
        st.metadata
            .get(k)
            .and_then(|v| v.parse().ok())
            .ok_or_else(|| bad(format!("missing metadata {k}")))
    };
    opt.restore(meta("adam_step")?, state);
    let metadata = st
        .metadata
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    Ok(Resume {
        step: meta("step")?,
        rng: meta("rng")?,
        metadata,
    })
}
