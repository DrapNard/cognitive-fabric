//! Deterministically split bounded native encoder or decoder datasets.
//!
//! Rows are canonicalized, duplicate rows are rejected, and a seeded SHA-256
//! ordering assigns the held-out portion. This is data plumbing, not evaluation
//! evidence or a claim that the split is representative of a deployment.

use anyhow::{ensure, Context, Result};
use clap::{Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

const MAX_ENCODER_BYTES: usize = 2 * 1024 * 1024;
const MAX_DECODER_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Parser)]
#[command(about = "Prepare a deterministic held-out split for bounded native training fixtures")]
struct Args {
    #[arg(long, value_enum)]
    kind: DatasetKind,
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output_dir: PathBuf,
    #[arg(long, default_value_t = 20261215)]
    seed: u64,
    /// Fraction assigned to held-out evaluation. Must leave rows in both splits.
    #[arg(long, default_value_t = 0.2)]
    eval_fraction: f64,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DatasetKind {
    ModalityEncoder,
    NativeDecoder,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EncoderDataset {
    schema_version: u16,
    examples: Vec<EncoderExample>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EncoderExample {
    payload: Vec<u8>,
    target: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct SplitManifest {
    format_version: u16,
    dataset_kind: &'static str,
    seed: u64,
    eval_fraction: f64,
    source_sha256: String,
    train_sha256: String,
    eval_sha256: String,
    source_rows: usize,
    train_rows: usize,
    eval_rows: usize,
}

struct SplitData {
    train_bytes: Vec<u8>,
    eval_bytes: Vec<u8>,
    rows: usize,
    train_rows: usize,
    eval_rows: usize,
    suffix: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.eval_fraction.is_finite() && (0.1..=0.5).contains(&args.eval_fraction),
        "eval-fraction must be in 0.1..=0.5"
    );
    let max_bytes = match args.kind {
        DatasetKind::ModalityEncoder => MAX_ENCODER_BYTES,
        DatasetKind::NativeDecoder => MAX_DECODER_BYTES,
    };
    let source = read_bounded(&args.input, max_bytes).context("Read source dataset")?;
    let output_dir = &args.output_dir;
    fs::create_dir_all(output_dir).context("Create dataset output directory")?;
    let split = match args.kind {
        DatasetKind::ModalityEncoder => split_encoder(&source, args.seed, args.eval_fraction)?,
        DatasetKind::NativeDecoder => split_decoder(&source, args.seed, args.eval_fraction)?,
    };
    let train_path = output_dir.join(format!("train.{}", split.suffix));
    let eval_path = output_dir.join(format!("eval.{}", split.suffix));
    write_new(&train_path, &split.train_bytes)?;
    write_new(&eval_path, &split.eval_bytes)?;
    let manifest = SplitManifest {
        format_version: 1,
        dataset_kind: match args.kind {
            DatasetKind::ModalityEncoder => "modality_encoder",
            DatasetKind::NativeDecoder => "native_decoder",
        },
        seed: args.seed,
        eval_fraction: args.eval_fraction,
        source_sha256: sha256(&source),
        train_sha256: sha256(&split.train_bytes),
        eval_sha256: sha256(&split.eval_bytes),
        source_rows: split.rows,
        train_rows: split.train_rows,
        eval_rows: split.eval_rows,
    };
    write_new(
        &output_dir.join("split-manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}

fn split_encoder(source: &[u8], seed: u64, fraction: f64) -> Result<SplitData> {
    ensure!(
        source.len() <= MAX_ENCODER_BYTES,
        "encoder dataset exceeds 2 MiB"
    );
    let mut dataset: EncoderDataset =
        serde_json::from_slice(source).context("Parse encoder dataset")?;
    ensure!(
        dataset.schema_version == 1 && (2..=64).contains(&dataset.examples.len()),
        "encoder preparation requires 2..=64 rows with schema_version 1"
    );
    ensure!(
        dataset.examples.iter().all(|row| !row.payload.is_empty()
            && !row.target.is_empty()
            && row.target.iter().all(|v| v.is_finite())),
        "encoder rows must have non-empty payloads and finite targets"
    );
    let examples = std::mem::take(&mut dataset.examples);
    let (train, eval) = partition(examples, seed, fraction)?;
    let train_rows = train.len();
    let eval_rows = eval.len();
    let train_bytes = serde_json::to_vec(&EncoderDataset {
        schema_version: 1,
        examples: train,
    })?;
    let eval_bytes = serde_json::to_vec(&EncoderDataset {
        schema_version: 1,
        examples: eval,
    })?;
    Ok(SplitData {
        train_bytes,
        eval_bytes,
        rows: train_rows + eval_rows,
        train_rows,
        eval_rows,
        suffix: "json",
    })
}

fn split_decoder(source: &[u8], seed: u64, fraction: f64) -> Result<SplitData> {
    ensure!(
        source.len() <= MAX_DECODER_BYTES,
        "decoder JSONL exceeds 64 MiB"
    );
    let text = std::str::from_utf8(source).context("decoder JSONL is not UTF-8")?;
    let mut rows = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        ensure!(
            line.len() <= 1024 * 1024,
            "decoder row {} exceeds 1 MiB",
            index + 1
        );
        let value: Value = serde_json::from_str(line)
            .with_context(|| format!("Parse decoder row {}", index + 1))?;
        ensure!(
            value
                .as_object()
                .is_some_and(|object| object.keys().all(|key| {
                    matches!(
                        key.as_str(),
                        "conditioning" | "target_utf8" | "target_bytes_hex"
                    )
                })),
            "decoder row {} has unknown fields",
            index + 1
        );
        ensure!(
            value.get("conditioning").is_some()
                && (value.get("target_utf8").is_some() ^ value.get("target_bytes_hex").is_some()),
            "decoder row {} must contain conditioning and exactly one target field",
            index + 1
        );
        ensure!(
            value["conditioning"].as_array().is_some_and(|values| {
                !values.is_empty()
                    && values
                        .iter()
                        .all(|item| item.as_f64().is_some_and(f64::is_finite))
            }),
            "decoder row {} has invalid conditioning values",
            index + 1
        );
        ensure!(
            value.get("target_utf8").and_then(Value::as_str).is_some()
                || value
                    .get("target_bytes_hex")
                    .and_then(Value::as_str)
                    .is_some(),
            "decoder row {} target must be a string",
            index + 1
        );
        rows.push(value);
        ensure!(rows.len() <= 10_000, "decoder dataset exceeds 10,000 rows");
    }
    ensure!(
        (2..=10_000).contains(&rows.len()),
        "decoder preparation requires 2..=10,000 rows"
    );
    let (train, eval) = partition(rows, seed, fraction)?;
    let train_rows = train.len();
    let eval_rows = eval.len();
    let encode = |rows: Vec<Value>| -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        for row in rows {
            serde_json::to_writer(&mut bytes, &row)?;
            bytes.push(b'\n');
        }
        Ok(bytes)
    };
    Ok(SplitData {
        train_bytes: encode(train)?,
        eval_bytes: encode(eval)?,
        rows: train_rows + eval_rows,
        train_rows,
        eval_rows,
        suffix: "jsonl",
    })
}

fn partition<T>(rows: Vec<T>, seed: u64, fraction: f64) -> Result<(Vec<T>, Vec<T>)>
where
    T: Serialize,
{
    ensure!(rows.len() >= 2, "dataset split needs at least two rows");
    let mut seen = BTreeSet::new();
    let mut keyed = Vec::with_capacity(rows.len());
    for row in rows {
        let canonical = serde_json::to_vec(&row)?;
        ensure!(
            seen.insert(canonical.clone()),
            "duplicate dataset row is not permitted"
        );
        let mut hasher = Sha256::new();
        hasher.update(seed.to_be_bytes());
        hasher.update(&canonical);
        keyed.push((hasher.finalize().to_vec(), canonical, row));
    }
    keyed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let eval_count = ((keyed.len() as f64 * fraction).round() as usize).clamp(1, keyed.len() - 1);
    let mut train = Vec::with_capacity(keyed.len() - eval_count);
    let mut eval = Vec::with_capacity(eval_count);
    for (index, (_, _, row)) in keyed.into_iter().enumerate() {
        if index < eval_count {
            eval.push(row);
        } else {
            train.push(row);
        }
    }
    Ok((train, eval))
}

fn write_new(path: &std::path::Path, bytes: &[u8]) -> Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("Create immutable split file {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn read_bounded(path: &Path, max_bytes: usize) -> Result<Vec<u8>> {
    let file = fs::File::open(path)?;
    let mut bytes = Vec::new();
    file.take(u64::try_from(max_bytes)?.saturating_add(1))
        .read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() <= max_bytes,
        "{} exceeds byte limit",
        path.display()
    );
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_is_seeded_disjoint_and_repeatable() {
        let rows = vec!["a", "b", "c", "d", "e"];
        let first = partition(rows.clone(), 42, 0.2).unwrap();
        let second = partition(rows.clone(), 42, 0.2).unwrap();
        assert_eq!(
            serde_json::to_vec(&first.0).unwrap(),
            serde_json::to_vec(&second.0).unwrap()
        );
        assert_eq!(
            serde_json::to_vec(&first.1).unwrap(),
            serde_json::to_vec(&second.1).unwrap()
        );
        assert_eq!(first.0.len() + first.1.len(), rows.len());
        assert_eq!(first.1.len(), 1);
    }

    #[test]
    fn split_rejects_duplicate_rows() {
        assert!(partition(vec!["same", "same"], 7, 0.2).is_err());
    }
}
