use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use cogfabric_jev_lab::{self as training, TrainConfig};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "cogfabric-jev-train",
    version,
    about = "Offline training and evaluation for experimental Jev cognitive models"
)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Train a Noesis graph-transition policy on procedural algorithm traces.
    Train {
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 512)]
        graphs: usize,
        #[arg(long, default_value_t = 12)]
        epochs: usize,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.003)]
        learning_rate: f64,
        #[arg(long, default_value_t = 0x4a45564e4f455349)]
        seed: u64,
        /// Select `flex` for CPU, or `cuda` when built with --features cuda.
        #[arg(long, default_value = "flex")]
        device: String,
    },
    /// Train and evaluate against official CLRS-30 DAG shortest-path splits.
    TrainClrs {
        #[arg(long)]
        dataset_dir: PathBuf,
        #[arg(long)]
        output: PathBuf,
        #[arg(long, default_value_t = 512)]
        graphs: usize,
        #[arg(long, default_value_t = 12)]
        epochs: usize,
        #[arg(long, default_value_t = 256)]
        batch_size: usize,
        #[arg(long, default_value_t = 0.003)]
        learning_rate: f64,
        #[arg(long, default_value_t = 0x4a45564e4f455349)]
        seed: u64,
        /// Select `flex` for CPU, or `cuda` when built with --features cuda.
        #[arg(long, default_value = "flex")]
        device: String,
    },
}

fn main() {
    if let Err(error) = run() {
        eprintln!("cogfabric-jev-train: {error:#}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    match Args::parse().command {
        Command::Train {
            output,
            graphs,
            epochs,
            batch_size,
            learning_rate,
            seed,
            device,
        } => {
            let device = match device.as_str() {
                "flex" => burn::tensor::Device::flex(),
                "cuda" => {
                    #[cfg(feature = "cuda")]
                    {
                        burn::tensor::Device::cuda(0)
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        bail!("CUDA training requires --features cuda")
                    }
                }
                _ => bail!("Device must be either flex or cuda"),
            };
            let report = training::train(
                &TrainConfig {
                    graph_count: graphs,
                    epochs,
                    batch_size,
                    learning_rate,
                    seed,
                },
                device,
                &output,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            eprintln!("Saved Noesis research checkpoint: {}", output.display());
        }
        Command::TrainClrs {
            dataset_dir,
            output,
            graphs,
            epochs,
            batch_size,
            learning_rate,
            seed,
            device,
        } => {
            let device = match device.as_str() {
                "flex" => burn::tensor::Device::flex(),
                "cuda" => {
                    #[cfg(feature = "cuda")]
                    {
                        burn::tensor::Device::cuda(0)
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        bail!("CUDA training requires --features cuda")
                    }
                }
                _ => bail!("Device must be either flex or cuda"),
            };
            let report = training::train_clrs(
                &TrainConfig {
                    graph_count: graphs,
                    epochs,
                    batch_size,
                    learning_rate,
                    seed,
                },
                &dataset_dir,
                device,
                &output,
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            eprintln!(
                "Saved Noesis CLRS research checkpoint: {}",
                output.display()
            );
        }
    }
    Ok(())
}
