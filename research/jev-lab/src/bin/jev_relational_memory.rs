//! Compare learned keyed relational retrieval with a compact non-memory control.
//!
//! The two task families are deliberately narrow: graph-edge membership and
//! binary CSP conflict lookup. They test a reusable relational memory primitive,
//! not transitive graph reachability or general constraint solving.

use anyhow::{bail, Result};
use burn::{
    module::{Module, ModuleVisitor, Param},
    nn::{loss::BinaryCrossEntropyLossConfig, Linear, LinearConfig},
    optim::AdamConfig,
    tensor::{activation, Device, Tensor, TensorData},
};
use clap::Parser;
use cogfabric_jev_lab::jev_model::JevCore;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf, time::Instant};

// Six CSP variables times four values require 24 distinct symbol IDs; graph
// node IDs use only the first 16 entries.
const SYMBOLS: usize = 28;
const MAX_FACTS: usize = 32;
const DOMAIN: usize = 2;
const QUERY_WIDTH: usize = SYMBOLS * 2 + DOMAIN;
const FACT_WIDTH: usize = SYMBOLS * 2 + DOMAIN + 1;

#[derive(Parser)]
#[command(
    about = "Compare learned Jev relational memory against an MLP on held-out relation tasks"
)]
struct Args {
    #[arg(long, default_value_t = 2048)]
    train_examples: usize,
    #[arg(long, default_value_t = 512)]
    validation_examples: usize,
    #[arg(long, default_value_t = 512)]
    test_examples: usize,
    #[arg(long, default_value_t = 40)]
    epochs: usize,
    #[arg(long, default_value_t = 20)]
    overfit_epochs: usize,
    #[arg(long, default_value_t = 64)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0x4a455652454c3031)]
    seed: u64,
    #[arg(long)]
    report: Option<PathBuf>,
}

#[derive(Clone, Serialize)]
struct Example {
    domain: usize,
    facts: Vec<(usize, usize)>,
    query: (usize, usize),
    label: f32,
}

#[derive(Clone, Copy)]
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn index(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
    fn chance(&mut self, numerator: usize, denominator: usize) -> bool {
        self.index(denominator) < numerator
    }
    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            let j = self.index(i + 1);
            values.swap(i, j);
        }
    }
}

#[derive(Module, Debug)]
struct RelationalMemory {
    query: Linear,
    key: Linear,
    value: Linear,
    core: JevCore,
    output: Linear,
}
impl RelationalMemory {
    fn new(device: &Device) -> Self {
        let width = 32;
        Self {
            query: LinearConfig::new(QUERY_WIDTH, width).init(device),
            key: LinearConfig::new(FACT_WIDTH, width).init(device),
            value: LinearConfig::new(FACT_WIDTH, width).init(device),
            core: JevCore::new(QUERY_WIDTH, width, width, device)
                .expect("fixed relational Jev core dimensions are valid"),
            output: LinearConfig::new(width * 2 + DOMAIN, 1).init(device),
        }
    }
    fn forward(&self, query: Tensor<2>, facts: Tensor<2>) -> Tensor<2> {
        let batch = query.shape()[0];
        let device = query.device();
        let q = self.query.forward(query.clone()).tanh();
        let mut logits = Vec::with_capacity(MAX_FACTS);
        let mut values = Vec::with_capacity(MAX_FACTS);
        for slot in 0..MAX_FACTS {
            let start = slot * FACT_WIDTH;
            let fact = facts.clone().slice([0..batch, start..start + FACT_WIDTH]);
            let active = fact.clone().slice([0..batch, FACT_WIDTH - 1..FACT_WIDTH]);
            let key = self.key.forward(fact.clone()).tanh();
            let score = (key * q.clone()).sum_dim(1) / 5.657 + (active.clone() - 1.0) * 1000.0;
            logits.push(score);
            values.push(self.value.forward(fact).tanh());
        }
        let probabilities = activation::softmax(Tensor::cat(logits, 1), 1);
        let mut read = Tensor::zeros([batch, 32], &device);
        for (slot, value) in values.into_iter().enumerate() {
            let weight = probabilities.clone().slice([0..batch, slot..slot + 1]);
            read = read + value * weight;
        }
        let domain = query.clone().slice([0..batch, SYMBOLS * 2..QUERY_WIDTH]);
        let state = Tensor::zeros([batch, 32], &device);
        let latent = self
            .core
            .step(query, state, read.clone())
            .expect("relational query and memory tensors follow the JevCore contract");
        self.output
            .forward(Tensor::cat(vec![latent, read, domain], 1))
    }
    fn params(&self) -> usize {
        self.query.num_params()
            + self.key.num_params()
            + self.value.num_params()
            + self.core.parameter_count()
            + self.output.num_params()
    }
}

#[derive(Module, Debug)]
struct MlpControl {
    hidden: Linear,
    output: Linear,
}
impl MlpControl {
    fn new(device: &Device) -> Self {
        let input = SYMBOLS * SYMBOLS + QUERY_WIDTH;
        Self {
            hidden: LinearConfig::new(input, 48).init(device),
            output: LinearConfig::new(48, 1).init(device),
        }
    }
    fn forward(&self, query: Tensor<2>, facts: Tensor<2>) -> Tensor<2> {
        let batch = query.shape()[0];
        let mut relation = vec![0.0f32; batch * SYMBOLS * SYMBOLS];
        for slot in 0..MAX_FACTS {
            let start = slot * FACT_WIDTH;
            let row = facts.clone().slice([0..batch, start..start + FACT_WIDTH]);
            let data = row
                .into_data()
                .try_to_vec::<f32>()
                .expect("CPU fixture tensors");
            for b in 0..batch {
                if data[b * FACT_WIDTH + FACT_WIDTH - 1] > 0.5 {
                    let a = data[b * FACT_WIDTH..b * FACT_WIDTH + SYMBOLS]
                        .iter()
                        .position(|v| *v > 0.5)
                        .unwrap_or(0);
                    let c = data[b * FACT_WIDTH + SYMBOLS..b * FACT_WIDTH + SYMBOLS * 2]
                        .iter()
                        .position(|v| *v > 0.5)
                        .unwrap_or(0);
                    relation[b * SYMBOLS * SYMBOLS + a * SYMBOLS + c] = 1.0;
                }
            }
        }
        let relation = Tensor::from_data(
            TensorData::new(relation, [batch, SYMBOLS * SYMBOLS]),
            &query.device(),
        );
        self.output.forward(
            self.hidden
                .forward(Tensor::cat(vec![relation, query], 1))
                .tanh(),
        )
    }
    fn params(&self) -> usize {
        self.hidden.num_params() + self.output.num_params()
    }
}

#[derive(Serialize)]
struct Metrics {
    loss: f64,
    accuracy: f64,
    graph_edge_accuracy: f64,
    csp_conflict_accuracy: f64,
}
#[derive(Serialize)]
struct Variant {
    architecture: &'static str,
    parameters: usize,
    training_seconds: f64,
    training_loss_first_last: [f64; 2],
    first_batch_gradient_l2: f64,
    validation: Metrics,
    fresh_test: Metrics,
    overfit_loss_first_last: [f64; 2],
    trainable_steps: usize,
}
#[derive(Serialize)]
struct Report {
    purpose: &'static str,
    seed: u64,
    train_examples: usize,
    validation_examples: usize,
    fresh_test_examples: usize,
    overfit_epochs: usize,
    epochs: usize,
    batch_size: usize,
    learning_rate: f64,
    optimizer: &'static str,
    device: &'static str,
    train_sha256: String,
    validation_sha256: String,
    test_sha256: String,
    variants: Vec<Variant>,
    peak_rss_kib: Option<u64>,
    provider_calls: usize,
    caveat: &'static str,
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.train_examples < 64
        || args.train_examples > 50_000
        || args.epochs == 0
        || args.epochs > 500
    {
        bail!("train_examples must be 64..=50000 and epochs 1..=500")
    }
    if args.validation_examples == 0
        || args.test_examples == 0
        || args.batch_size == 0
        || args.overfit_epochs == 0
        || args.overfit_epochs > 500
    {
        bail!("validation/test counts and batch size must be positive")
    }
    let train = dataset(args.train_examples, args.seed ^ 0x1357_9bdf, false);
    let validation = dataset(args.validation_examples, args.seed ^ 0x2468_ace0, false);
    let test = dataset(args.test_examples, args.seed ^ 0xa5a5_5a5a, true);
    let train_hash = hash_json(&train)?;
    let validation_hash = hash_json(&validation)?;
    let test_hash = hash_json(&test)?;
    let device = Device::flex();
    let started = Instant::now();
    let mlp = train_mlp(&train, &validation, &test, &args, &device)?;
    let memory = train_memory(&train, &validation, &test, &args, &device)?;
    let report = Report {
        purpose: "learned keyed relational retrieval primitive; not general reasoning",
        seed: args.seed,
        train_examples: train.len(),
        validation_examples: validation.len(),
        fresh_test_examples: test.len(),
        overfit_epochs: args.overfit_epochs,
        epochs: args.epochs,
        batch_size: args.batch_size,
        learning_rate: args.learning_rate,
        optimizer: "Adam",
        device: "CPU (Burn flex)",
        train_sha256: train_hash,
        validation_sha256: validation_hash,
        test_sha256: test_hash,
        variants: vec![mlp, memory],
        peak_rss_kib: peak_rss_kib(),
        provider_calls: 0,
        caveat: "Graph task is direct edge membership, not transitive reachability. CSP task checks one queried forbidden assignment pair, not complete CSP solving. Test uses a separate seed and denser/longer contexts; this is a narrow retrieval benchmark.",
    };
    let json = serde_json::to_string_pretty(&report)?;
    println!("{json}");
    if let Some(path) = args.report {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&path, &json)?;
        eprintln!("report: {}", path.display());
    }
    eprintln!(
        "elapsed wall seconds: {:.3}",
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn train_mlp(
    train: &[Example],
    validation: &[Example],
    test: &[Example],
    args: &Args,
    device: &Device,
) -> Result<Variant> {
    device.seed(args.seed ^ 0x4d4c_505f_5452_4149);
    let train_device = device.clone().autodiff();
    let mut model = MlpControl::new(&train_device);
    let loss_fn = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&train_device);
    let mut optimizer = AdamConfig::new().init();
    let first = mean_loss_mlp(&model, train, &loss_fn, &train_device)?;
    let gradient = gradient_l2_mlp(
        &model,
        &train[..args.batch_size.min(train.len())],
        &loss_fn,
        &train_device,
    )?;
    let small = train.iter().take(32).cloned().collect::<Vec<_>>();
    device.seed(args.seed ^ 0x4d4c_505f_4f56_4552);
    let mut overfit_model = MlpControl::new(&train_device);
    let overfit_first = mean_loss_mlp(&overfit_model, &small, &loss_fn, &train_device)?;
    let mut overfit_optimizer = AdamConfig::new().init();
    for _ in 0..args.overfit_epochs {
        overfit_model = fit_mlp(
            &overfit_model,
            &small,
            &args.batch_size.min(32),
            args.learning_rate,
            &mut overfit_optimizer,
            &loss_fn,
            &train_device,
        )?;
    }
    let overfit_last = mean_loss_mlp(&overfit_model, &small, &loss_fn, &train_device)?;
    let begin = Instant::now();
    for _ in 0..args.epochs {
        model = fit_mlp(
            &model,
            train,
            &args.batch_size,
            args.learning_rate,
            &mut optimizer,
            &loss_fn,
            &train_device,
        )?;
    }
    let seconds = begin.elapsed().as_secs_f64();
    let last = mean_loss_mlp(&model, train, &loss_fn, &train_device)?;
    let model = model.valid();
    Ok(Variant {
        architecture: "MLP control over dense relation matrix + query",
        parameters: model.params(),
        training_seconds: seconds,
        training_loss_first_last: [first, last],
        first_batch_gradient_l2: gradient,
        validation: metrics_mlp(&model, validation, &loss_fn, device)?,
        fresh_test: metrics_mlp(&model, test, &loss_fn, device)?,
        overfit_loss_first_last: [overfit_first, overfit_last],
        trainable_steps: args.epochs * train.len().div_ceil(args.batch_size),
    })
}

fn train_memory(
    train: &[Example],
    validation: &[Example],
    test: &[Example],
    args: &Args,
    device: &Device,
) -> Result<Variant> {
    device.seed(args.seed ^ 0x4d45_4d5f_5452_4149);
    let train_device = device.clone().autodiff();
    let mut model = RelationalMemory::new(&train_device);
    let loss_fn = BinaryCrossEntropyLossConfig::new()
        .with_logits(true)
        .init(&train_device);
    let mut optimizer = AdamConfig::new().init();
    let first = mean_loss_memory(&model, train, &loss_fn, &train_device)?;
    let gradient = gradient_l2_memory(
        &model,
        &train[..args.batch_size.min(train.len())],
        &loss_fn,
        &train_device,
    )?;
    let small = train.iter().take(32).cloned().collect::<Vec<_>>();
    device.seed(args.seed ^ 0x4d45_4d5f_4f56_4552);
    let mut overfit_model = RelationalMemory::new(&train_device);
    let overfit_first = mean_loss_memory(&overfit_model, &small, &loss_fn, &train_device)?;
    let mut overfit_optimizer = AdamConfig::new().init();
    for _ in 0..args.overfit_epochs {
        overfit_model = fit_memory(
            &overfit_model,
            &small,
            &args.batch_size.min(32),
            args.learning_rate,
            &mut overfit_optimizer,
            &loss_fn,
            &train_device,
        )?;
    }
    let overfit_last = mean_loss_memory(&overfit_model, &small, &loss_fn, &train_device)?;
    let begin = Instant::now();
    for _ in 0..args.epochs {
        model = fit_memory(
            &model,
            train,
            &args.batch_size,
            args.learning_rate,
            &mut optimizer,
            &loss_fn,
            &train_device,
        )?;
    }
    let seconds = begin.elapsed().as_secs_f64();
    let last = mean_loss_memory(&model, train, &loss_fn, &train_device)?;
    let model = model.valid();
    Ok(Variant {
        architecture: "learned query/key/value external memory with masked soft attention",
        parameters: model.params(),
        training_seconds: seconds,
        training_loss_first_last: [first, last],
        first_batch_gradient_l2: gradient,
        validation: metrics_memory(&model, validation, &loss_fn, device)?,
        fresh_test: metrics_memory(&model, test, &loss_fn, device)?,
        overfit_loss_first_last: [overfit_first, overfit_last],
        trainable_steps: args.epochs * train.len().div_ceil(args.batch_size),
    })
}

fn fit_mlp(
    model: &MlpControl,
    data: &[Example],
    batch_size: &usize,
    lr: f64,
    optimizer: &mut burn::optim::ModuleOptimizer,
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<MlpControl> {
    let mut next = model.clone();
    for batch in data.chunks(*batch_size) {
        let (q, f, y) = tensors(batch, device);
        let logits = next.forward(q, f);
        let loss = loss_fn
            .forward(logits, y.cast(burn::tensor::IntDType::I32))
            .mean();
        let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &next);
        next = optimizer.step(lr, next, grads);
    }
    Ok(next)
}
fn fit_memory(
    model: &RelationalMemory,
    data: &[Example],
    batch_size: &usize,
    lr: f64,
    optimizer: &mut burn::optim::ModuleOptimizer,
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<RelationalMemory> {
    let mut next = model.clone();
    for batch in data.chunks(*batch_size) {
        let (q, f, y) = tensors(batch, device);
        let logits = next.forward(q, f);
        let loss = loss_fn
            .forward(logits, y.cast(burn::tensor::IntDType::I32))
            .mean();
        let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &next);
        next = optimizer.step(lr, next, grads);
    }
    Ok(next)
}

fn mean_loss_mlp(
    model: &MlpControl,
    data: &[Example],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    let (q, f, y) = tensors(data, device);
    Ok(loss_fn
        .forward(model.forward(q, f), y.cast(burn::tensor::IntDType::I32))
        .mean()
        .into_data()
        .try_to_vec::<f32>()?[0] as f64)
}
fn mean_loss_memory(
    model: &RelationalMemory,
    data: &[Example],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    let (q, f, y) = tensors(data, device);
    Ok(loss_fn
        .forward(model.forward(q, f), y.cast(burn::tensor::IntDType::I32))
        .mean()
        .into_data()
        .try_to_vec::<f32>()?[0] as f64)
}

fn gradient_l2_mlp(
    model: &MlpControl,
    data: &[Example],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    let (q, f, y) = tensors(data, device);
    let objective = loss_fn
        .forward(model.forward(q, f), y.cast(burn::tensor::IntDType::I32))
        .mean();
    let gradients = objective.backward();
    Ok(gradient_norm(model, &gradients))
}

fn gradient_l2_memory(
    model: &RelationalMemory,
    data: &[Example],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<f64> {
    let (q, f, y) = tensors(data, device);
    let objective = loss_fn
        .forward(model.forward(q, f), y.cast(burn::tensor::IntDType::I32))
        .mean();
    let gradients = objective.backward();
    Ok(gradient_norm(model, &gradients))
}

fn gradient_norm(model: &impl Module, gradients: &burn::tensor::Gradients) -> f64 {
    struct Norm<'a> {
        gradients: &'a burn::tensor::Gradients,
        squared: f64,
    }
    impl ModuleVisitor for Norm<'_> {
        fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<D>>) {
            if let Some(gradient) = parameter.val().grad(self.gradients) {
                if let Ok(values) = gradient.into_data().try_to_vec::<f32>() {
                    self.squared += values
                        .iter()
                        .map(|value| (*value as f64).powi(2))
                        .sum::<f64>();
                }
            }
        }
    }
    let mut norm = Norm {
        gradients,
        squared: 0.0,
    };
    model.visit(&mut norm);
    norm.squared.sqrt()
}

fn metrics_mlp(
    model: &MlpControl,
    data: &[Example],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Metrics> {
    metrics(
        data,
        model.forward(tensors(data, device).0, tensors(data, device).1),
        loss_fn,
        device,
    )
}
fn metrics_memory(
    model: &RelationalMemory,
    data: &[Example],
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Metrics> {
    let (q, f, _) = tensors(data, device);
    metrics(data, model.forward(q, f), loss_fn, device)
}
fn metrics(
    data: &[Example],
    logits: Tensor<2>,
    loss_fn: &burn::nn::loss::BinaryCrossEntropyLoss,
    device: &Device,
) -> Result<Metrics> {
    let (_, _, labels) = tensors(data, device);
    let loss = loss_fn
        .forward(logits.clone(), labels.cast(burn::tensor::IntDType::I32))
        .mean()
        .into_data()
        .try_to_vec::<f32>()?[0] as f64;
    let predicted = logits.into_data().try_to_vec::<f32>()?;
    let mut correct = [0usize; 3];
    let mut totals = [0usize; 3];
    for (i, example) in data.iter().enumerate() {
        let guess = (predicted[i] >= 0.0) as u8 as f32;
        let group = example.domain + 1;
        correct[0] += (guess == example.label) as usize;
        totals[0] += 1;
        correct[group] += (guess == example.label) as usize;
        totals[group] += 1;
    }
    Ok(Metrics {
        loss,
        accuracy: ratio(correct[0], totals[0]),
        graph_edge_accuracy: ratio(correct[1], totals[1]),
        csp_conflict_accuracy: ratio(correct[2], totals[2]),
    })
}
fn ratio(a: usize, b: usize) -> f64 {
    if b == 0 {
        0.0
    } else {
        a as f64 / b as f64
    }
}

fn tensors(data: &[Example], device: &Device) -> (Tensor<2>, Tensor<2>, Tensor<2>) {
    let mut query = Vec::with_capacity(data.len() * QUERY_WIDTH);
    let mut facts = vec![0.0f32; data.len() * MAX_FACTS * FACT_WIDTH];
    let mut labels = Vec::with_capacity(data.len());
    for (b, example) in data.iter().enumerate() {
        let mut q = vec![0.0f32; QUERY_WIDTH];
        q[example.query.0] = 1.0;
        q[SYMBOLS + example.query.1] = 1.0;
        q[SYMBOLS * 2 + example.domain] = 1.0;
        query.extend(q);
        for (slot, &(a, c)) in example.facts.iter().take(MAX_FACTS).enumerate() {
            let base = (b * MAX_FACTS + slot) * FACT_WIDTH;
            facts[base + a] = 1.0;
            facts[base + SYMBOLS + c] = 1.0;
            facts[base + SYMBOLS * 2 + example.domain] = 1.0;
            facts[base + FACT_WIDTH - 1] = 1.0;
        }
        labels.push(example.label);
    }
    (
        Tensor::from_data(TensorData::new(query, [data.len(), QUERY_WIDTH]), device),
        Tensor::from_data(
            TensorData::new(facts, [data.len(), MAX_FACTS * FACT_WIDTH]),
            device,
        ),
        Tensor::from_data(TensorData::new(labels, [data.len(), 1]), device),
    )
}

fn dataset(count: usize, seed: u64, shifted: bool) -> Vec<Example> {
    let mut rng = Rng(seed);
    (0..count)
        .map(|i| {
            if i % 2 == 0 {
                graph_example(&mut rng, shifted)
            } else {
                csp_example(&mut rng, shifted)
            }
        })
        .collect()
}
fn graph_example(rng: &mut Rng, shifted: bool) -> Example {
    let nodes = if shifted {
        8 + rng.index(9)
    } else {
        4 + rng.index(9)
    };
    let mut node_symbols = (0..SYMBOLS).collect::<Vec<_>>();
    rng.shuffle(&mut node_symbols);
    node_symbols.truncate(nodes);
    let mut facts = Vec::new();
    let density = if shifted { 5 } else { 3 };
    for a in 0..nodes {
        for b in 0..nodes {
            if a != b && rng.chance(density, 16) {
                facts.push((node_symbols[a], node_symbols[b]));
            }
        }
    }
    if facts.len() > MAX_FACTS {
        rng.shuffle(&mut facts);
        facts.truncate(MAX_FACTS);
    }
    let positive = rng.chance(1, 2) && !facts.is_empty();
    let query = if positive {
        facts[rng.index(facts.len())]
    } else {
        let absent = (0..nodes * nodes)
            .map(|index| (node_symbols[index / nodes], node_symbols[index % nodes]))
            .filter(|pair| !facts.contains(pair))
            .collect::<Vec<_>>();
        absent[rng.index(absent.len())]
    };
    let label = facts.contains(&query) as u8 as f32;
    Example {
        domain: 0,
        facts,
        query,
        label,
    }
}
fn csp_example(rng: &mut Rng, shifted: bool) -> Example {
    let variables = if shifted {
        5 + rng.index(2)
    } else {
        3 + rng.index(3)
    };
    let mut symbol_ids = (0..SYMBOLS).collect::<Vec<_>>();
    rng.shuffle(&mut symbol_ids);
    let value_symbols = symbol_ids[..variables * 4].to_vec();
    let token = |variable: usize, value: usize| value_symbols[variable * 4 + value];
    let mut facts = Vec::new();
    for a in 0..variables {
        for b in a + 1..variables {
            for va in 0..4 {
                for vb in 0..4 {
                    if rng.chance(if shifted { 4 } else { 3 }, 32) {
                        facts.push((token(a, va), token(b, vb)));
                    }
                }
            }
        }
    }
    if facts.len() > MAX_FACTS {
        rng.shuffle(&mut facts);
        facts.truncate(MAX_FACTS);
    }
    let first = rng.index(variables);
    let second = (first + 1 + rng.index(variables - 1)) % variables;
    let (a, b) = if first < second {
        (first, second)
    } else {
        (second, first)
    };
    let positive = rng.chance(1, 2) && !facts.is_empty();
    let pair = if positive {
        facts[rng.index(facts.len())]
    } else {
        let absent = (0..4)
            .flat_map(|va| (0..4).map(move |vb| (token(a, va), token(b, vb))))
            .filter(|pair| !facts.contains(pair))
            .collect::<Vec<_>>();
        absent[rng.index(absent.len())]
    };
    let label = facts.contains(&pair) as u8 as f32;
    Example {
        domain: 1,
        facts,
        query: pair,
        label,
    }
}
fn hash_json<T: Serialize>(value: &T) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(value)?)))
}
fn peak_rss_kib() -> Option<u64> {
    let text = fs::read_to_string("/proc/self/status").ok()?;
    text.lines()
        .find(|line| line.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_splits_are_deterministic_and_domain_balanced() {
        let first = dataset(128, 71, false);
        let second = dataset(128, 71, false);
        assert_eq!(hash_json(&first).unwrap(), hash_json(&second).unwrap());
        assert_eq!(first.iter().filter(|item| item.domain == 0).count(), 64);
        assert_eq!(first.iter().filter(|item| item.domain == 1).count(), 64);
    }

    #[test]
    fn generated_labels_match_the_declared_relation_lookup() {
        for shifted in [false, true] {
            let examples = dataset(512, 0x5eed, shifted);
            for example in examples {
                assert!(example.facts.len() <= MAX_FACTS);
                assert!(example.query.0 < SYMBOLS && example.query.1 < SYMBOLS);
                assert!(example
                    .facts
                    .iter()
                    .all(|(left, right)| *left < SYMBOLS && *right < SYMBOLS));
                assert_eq!(
                    example.label,
                    example.facts.contains(&example.query) as u8 as f32
                );
            }
        }
    }

    #[test]
    fn shifted_split_has_longer_graphs_and_more_csp_constraints() {
        let train = dataset(2000, 991, false);
        let shifted = dataset(2000, 992, true);
        let mean_facts = |examples: &[Example], domain| {
            let values = examples
                .iter()
                .filter(|item| item.domain == domain)
                .map(|item| item.facts.len())
                .collect::<Vec<_>>();
            values.iter().sum::<usize>() as f64 / values.len() as f64
        };
        assert!(mean_facts(&shifted, 0) > mean_facts(&train, 0));
        assert!(mean_facts(&shifted, 1) > mean_facts(&train, 1));
    }
}
