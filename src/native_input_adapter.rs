//! Runtime adapter for versioned trained modality encoder bundles.

use crate::native_input::{ExecutionDevice, Modality, ModalityEncoder, NativeInput};
use anyhow::{ensure, Result};
use cogfabric_jev_model::{
    modality_encoder::{inspect_bundle, LoadedModalityEncoder, ModalityEncoderManifest},
    RuntimeDevice,
};
use std::sync::Mutex;

/// Adapts one immutable modality encoder artifact to the runtime registry.
/// Models are loaded lazily per requested device and retained for incremental
/// batches. The artifact manifest fences modality and weight identity.
pub struct TrainedModalityEncoderAdapter {
    bundle: Vec<u8>,
    manifest: ModalityEncoderManifest,
    loaded: Mutex<Option<(ExecutionDevice, LoadedModalityEncoder)>>,
}

impl TrainedModalityEncoderAdapter {
    pub fn from_bundle(bundle: Vec<u8>, expected_modality: Modality) -> Result<Self> {
        ensure!(
            !bundle.is_empty() && bundle.len() <= 16 * 1024 * 1024 + 16 * 1024 + 64,
            "Modality encoder artifact exceeds runtime byte limits"
        );
        let manifest = inspect_bundle(&bundle)?;
        ensure!(
            manifest.modality == expected_modality.as_str(),
            "Modality encoder artifact does not match the registered modality"
        );
        Ok(Self {
            bundle,
            manifest,
            loaded: Mutex::new(None),
        })
    }

    fn device(device: ExecutionDevice) -> Result<RuntimeDevice> {
        match device {
            ExecutionDevice::Cpu => Ok(RuntimeDevice::flex()),
            ExecutionDevice::Cuda(index) => {
                #[cfg(feature = "jev-cuda")]
                {
                    Ok(RuntimeDevice::cuda(index as usize))
                }
                #[cfg(not(feature = "jev-cuda"))]
                {
                    let _ = index;
                    anyhow::bail!("CUDA modality encoder execution requires the jev-cuda feature")
                }
            }
        }
    }
}

impl ModalityEncoder for TrainedModalityEncoderAdapter {
    fn modality(&self) -> Modality {
        match self.manifest.modality.as_str() {
            "source_code" => Modality::SourceCode,
            "tokens" => Modality::Tokens,
            "ast" => Modality::Ast,
            "intermediate_representation" => Modality::IntermediateRepresentation,
            "graph" => Modality::Graph,
            "structured_tool_result" => Modality::StructuredToolResult,
            "compiler_diagnostics" => Modality::CompilerDiagnostics,
            "patch" => Modality::Patch,
            "binary" => Modality::Binary,
            _ => unreachable!("manifest modality was checked by constructor"),
        }
    }

    fn identity(&self) -> (&str, &str) {
        (&self.manifest.artifact_id, &self.manifest.checkpoint_sha256)
    }

    fn output_width(&self) -> Option<usize> {
        Some(self.manifest.output_width)
    }

    fn has_learned_parameters(&self) -> bool {
        true
    }

    fn estimated_runtime_bytes(&self) -> u64 {
        (self.manifest.parameter_count as u64).saturating_mul(std::mem::size_of::<f32>() as u64)
    }

    fn encode_batch(
        &self,
        inputs: &[NativeInput],
        output_width: usize,
        execution_device: ExecutionDevice,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            output_width == self.manifest.output_width,
            "Trained modality encoder output width does not match loaded cognitive role"
        );
        ensure!(
            inputs.iter().all(|input| input.modality == self.modality()),
            "Trained modality encoder received another modality"
        );
        let mut loaded = self
            .loaded
            .lock()
            .map_err(|_| anyhow::anyhow!("Trained modality encoder lock poisoned"))?;
        if loaded
            .as_ref()
            .is_none_or(|(loaded_device, _)| *loaded_device != execution_device)
        {
            *loaded = Some((
                execution_device,
                LoadedModalityEncoder::load_bytes(&self.bundle, Self::device(execution_device)?)?,
            ));
        }
        let (_, model) = loaded
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Trained modality encoder failed to load"))?;
        model.encode_batch(
            &inputs
                .iter()
                .map(|input| input.payload.clone())
                .collect::<Vec<_>>(),
        )
    }
}
