//! HRM/TRM-inspired fast/slow recurrent Noesis candidate.
//!
//! This is an isolated research baseline, not a production model or a claim of
//! reflection. A fast node-state transition runs several times per cycle; a
//! slower global workspace is updated between cycles and persists across them.
//! All graph supervision is the final CLRS distance vector; labels are never
//! included in model inputs.

use anyhow::{bail, Context, Result};
use burn::{
    module::Module,
    nn::{Linear, LinearConfig, Tanh},
    optim::AdamConfig,
    tensor::{Device, Tensor, TensorData},
};
use clap::Parser;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::{Path, PathBuf},
    time::Instant,
};

const H: usize = 16;
const STATIC: usize = 6;
const MAX_CYCLES: usize = 8;
const FAST_STEPS: usize = 2;
const MAX_SPLIT_BYTES: u64 = 512 * 1024 * 1024;
const MAX_LINE_BYTES: usize = 2_000_000;

#[derive(Module, Debug)]
struct HierarchicalNoesis {
    fast: Linear,
    slow: Linear,
    readout: Linear,
    halt: Linear,
    tanh: Tanh,
}

impl HierarchicalNoesis {
    fn new(device: &Device) -> Self {
        Self {
            fast: LinearConfig::new(STATIC + H * 2, H).init(device),
            slow: LinearConfig::new(H * 2, H).init(device),
            readout: LinearConfig::new(H * 2, 1).init(device),
            halt: LinearConfig::new(H, 1).init(device),
            tanh: Tanh::new(),
        }
    }

    fn initial(&self, n: usize, device: &Device) -> (Tensor<2>, Tensor<2>) {
        (Tensor::zeros([n, H], device), Tensor::zeros([1, H], device))
    }

    fn fast_step(
        &self,
        state: Tensor<2>,
        slow: &Tensor<2>,
        static_features: &Tensor<2>,
    ) -> Tensor<2> {
        let slow_rows = slow.clone().repeat_dim(0, static_features.dims()[0]);
        let input = Tensor::cat(vec![static_features.clone(), state, slow_rows], 1);
        self.tanh.forward(self.fast.forward(input))
    }

    fn output(&self, state: Tensor<2>, slow: &Tensor<2>) -> Tensor<2> {
        let n = state.dims()[0];
        let slow_rows = slow.clone().repeat_dim(0, n);
        self.readout.forward(Tensor::cat(vec![state, slow_rows], 1))
    }

    fn cycle(
        &self,
        mut fast: Tensor<2>,
        mut slow: Tensor<2>,
        features: &Tensor<2>,
    ) -> (Tensor<2>, Tensor<2>, Tensor<2>, Tensor<2>) {
        for _ in 0..FAST_STEPS {
            fast = self.fast_step(fast, &slow, features);
        }
        let pooled = fast.clone().mean_dim(0);
        slow = self
            .tanh
            .forward(self.slow.forward(Tensor::cat(vec![slow, pooled], 1)));
        let prediction = self.output(fast.clone(), &slow);
        let halt_logit = self.halt.forward(slow.clone());
        (fast, slow, prediction, halt_logit)
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "jev-hierarchical-noesis",
    about = "Train/evaluate an isolated fast/slow recurrent Jev candidate on official CLRS DAG shortest paths"
)]
struct Args {
    #[arg(long, default_value = "/tmp/jev-clrs30-dag")]
    dataset_dir: PathBuf,
    #[arg(long, default_value = "/tmp/jev-hierarchical-noesis.bpk")]
    output: PathBuf,
    #[arg(long, default_value_t = 1000)]
    train_graphs: usize,
    #[arg(long, default_value_t = 12)]
    epochs: usize,
    #[arg(long, default_value_t = 0.002)]
    learning_rate: f64,
    #[arg(long, default_value_t = 0x4a45564849455241)]
    seed: u64,
}

#[derive(Clone, Debug, Deserialize)]
struct Edge {
    from: usize,
    to: usize,
    weight: f32,
}
#[derive(Debug, Deserialize)]
struct Record {
    nodes: usize,
    source: usize,
    edges: Vec<Edge>,
    distances: Vec<Option<f32>>,
}
#[derive(Debug, Deserialize)]
struct Manifest {
    dataset: String,
    version: String,
    archive_sha256: String,
    splits: std::collections::BTreeMap<String, SplitMeta>,
}
#[derive(Debug, Deserialize)]
struct SplitMeta {
    graphs: usize,
    sha256: String,
}
#[derive(Clone)]
struct Prepared {
    features: Vec<f32>,
    labels: Vec<f32>,
    reachable: Vec<f32>,
    nodes: usize,
    exact: Vec<Option<f32>>,
    source: usize,
    edges: Vec<Edge>,
}

fn current_rss_kib() -> Option<u64> {
    let statm = fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(pages * 4)
}
fn sha_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    Ok(format!("{:x}", Sha256::digest(bytes)))
}
fn read_split(
    dir: &Path,
    name: &str,
    manifest: &Manifest,
    limit: usize,
) -> Result<(Vec<Prepared>, String)> {
    let path = dir.join(format!("{name}.jsonl"));
    let metadata = fs::metadata(&path)?;
    if metadata.len() > MAX_SPLIT_BYTES {
        bail!("CLRS split exceeds byte limit")
    }
    let digest = sha_file(&path)?;
    let meta = manifest
        .splits
        .get(name)
        .with_context(|| format!("manifest lacks {name}"))?;
    if digest != meta.sha256 {
        bail!("CLRS {name} checksum mismatch")
    }
    let mut out = Vec::new();
    for (line_no, line) in BufReader::new(File::open(&path)?).lines().enumerate() {
        if line_no >= limit {
            break;
        }
        let line = line?;
        if line.len() > MAX_LINE_BYTES {
            bail!("oversized CLRS line")
        }
        let record: Record = serde_json::from_str(&line)
            .with_context(|| format!("parsing {name} line {}", line_no + 1))?;
        if record.nodes == 0
            || record.source >= record.nodes
            || record.distances.len() != record.nodes
        {
            bail!("invalid CLRS graph shape")
        }
        out.push(prepare(record)?);
    }
    if out.is_empty() {
        bail!("empty CLRS split {name}")
    }
    let expected_loaded = limit.min(meta.graphs);
    if out.len() != expected_loaded {
        bail!("CLRS {name} row count does not match manifest selection")
    }
    Ok((out, digest))
}

fn prepare(record: Record) -> Result<Prepared> {
    let n = record.nodes;
    let mut incoming = vec![0usize; n];
    let mut outgoing = vec![0usize; n];
    let mut in_sum = vec![0.0f32; n];
    let mut in_min = vec![f32::INFINITY; n];
    let mut out_sum = vec![0.0f32; n];
    // Keep only precomputed per-node incident-edge statistics in the fast input.
    for edge in &record.edges {
        if edge.from >= n || edge.to >= n || !edge.weight.is_finite() {
            bail!("invalid CLRS edge")
        }
        incoming[edge.to] += 1;
        outgoing[edge.from] += 1;
        in_sum[edge.to] += edge.weight;
        in_min[edge.to] = in_min[edge.to].min(edge.weight);
        out_sum[edge.from] += edge.weight;
    }
    let mut features = Vec::with_capacity(n * STATIC);
    let max_degree = n.max(1) as f32;
    for i in 0..n {
        features.extend_from_slice(&[
            (i == record.source) as u8 as f32,
            incoming[i] as f32 / max_degree,
            outgoing[i] as f32 / max_degree,
            if incoming[i] > 0 {
                in_sum[i] / incoming[i] as f32
            } else {
                0.0
            },
            if incoming[i] > 0 { in_min[i] } else { 0.0 },
            if outgoing[i] > 0 {
                out_sum[i] / outgoing[i] as f32
            } else {
                0.0
            },
        ]);
    }
    let mut labels = Vec::with_capacity(n);
    let mut reachable = Vec::with_capacity(n);
    for d in &record.distances {
        match d {
            Some(v) if v.is_finite() => {
                labels.push(*v);
                reachable.push(1.0);
            }
            _ => {
                labels.push(0.0);
                reachable.push(0.0);
            }
        }
    }
    if record.distances[record.source] != Some(0.0) {
        bail!("source target is not zero")
    }
    Ok(Prepared {
        features,
        labels,
        reachable,
        nodes: n,
        exact: record.distances,
        source: record.source,
        edges: record.edges,
    })
}

fn tensor2(values: Vec<f32>, dims: [usize; 2], device: &Device) -> Tensor<2> {
    Tensor::from_data(TensorData::new(values, dims), device)
}
fn mse_masked(pred: Tensor<2>, labels: Tensor<2>, mask: Tensor<2>) -> Tensor<2> {
    let diff = pred - labels;
    ((diff.clone() * diff * mask).mean()).reshape([1, 1])
}
fn loss_for_graph(model: &HierarchicalNoesis, graph: &Prepared, device: &Device) -> Tensor<2> {
    let x = tensor2(graph.features.clone(), [graph.nodes, STATIC], device);
    let y = tensor2(graph.labels.clone(), [graph.nodes, 1], device);
    let mask = tensor2(graph.reachable.clone(), [graph.nodes, 1], device);
    let (mut fast, mut slow) = model.initial(graph.nodes, device);
    let mut losses = Vec::with_capacity(MAX_CYCLES);
    for _ in 0..MAX_CYCLES {
        let (f, s, prediction, halt_logit) = model.cycle(fast, slow, &x);
        fast = f;
        slow = s;
        let masked_error = (prediction.clone() - y.clone()).abs() * mask.clone();
        let mean_error = (masked_error.mean() * graph.nodes as f32
            / graph.reachable.iter().sum::<f32>().max(1.0))
        .into_data()
        .try_to_vec::<f32>()
        .ok()
        .and_then(|values| values.first().copied())
        .unwrap_or(f32::INFINITY);
        let halt_target = tensor2(vec![(mean_error <= 0.05) as u8 as f32], [1, 1], device);
        let probability = burn::tensor::activation::sigmoid(halt_logit);
        let one = Tensor::ones([1, 1], device);
        let halt_loss = -((halt_target.clone() * probability.clone().log())
            + ((one.clone() - halt_target) * (one - probability).log()))
        .mean()
        .reshape([1, 1]);
        losses.push(mse_masked(prediction, y.clone(), mask.clone()) + halt_loss * 0.1);
    }
    // Deep supervision across recursive cycles improves early predictions and
    // trains recurrent parameters without an external solver in the forward pass.
    losses
        .into_iter()
        .fold(Tensor::zeros([1, 1], device), |sum, loss| sum + loss)
        / MAX_CYCLES as f32
}

fn predict(
    model: &HierarchicalNoesis,
    graph: &Prepared,
    device: &Device,
    adaptive: bool,
) -> (Vec<f32>, usize) {
    let x = tensor2(graph.features.clone(), [graph.nodes, STATIC], device);
    let (mut fast, mut slow) = model.initial(graph.nodes, device);
    let mut pred = vec![0.0; graph.nodes];
    let mut used = MAX_CYCLES;
    let mut prev = None::<Vec<f32>>;
    for cycle in 1..=MAX_CYCLES {
        let (f, s, p, halt) = model.cycle(fast, slow, &x);
        fast = f;
        slow = s;
        let values = p
            .reshape([graph.nodes])
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default();
        let halt_value = halt
            .into_data()
            .try_to_vec::<f32>()
            .unwrap_or_default()
            .first()
            .copied()
            .unwrap_or(0.0);
        pred = values;
        if adaptive && cycle >= 2 {
            // The halt head is trained to stop when supervised mean error on
            // training examples falls below 0.05; stability remains a safe cap.
            let stable = prev
                .as_ref()
                .map(|old| old.iter().zip(&pred).all(|(a, b)| (a - b).abs() < 0.015))
                .unwrap_or(false);
            let learned_halt = halt_value > 0.0;
            if stable || learned_halt {
                used = cycle;
                break;
            }
        }
        prev = Some(pred.clone());
    }
    (pred, used)
}

fn exact_solver(graph: &Prepared) -> Vec<Option<f32>> {
    // Bellman-Ford is the external exact baseline. CLRS shortest-path edges
    // are nonnegative, but the bounded relaxation also handles general weights.
    let mut distance = vec![f32::INFINITY; graph.nodes];
    distance[graph.source] = 0.0;
    for _ in 0..graph.nodes.saturating_sub(1) {
        let mut changed = false;
        for edge in &graph.edges {
            if distance[edge.from].is_finite() {
                let candidate = distance[edge.from] + edge.weight;
                if candidate < distance[edge.to] {
                    distance[edge.to] = candidate;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    distance
        .into_iter()
        .map(|d| d.is_finite().then_some(d))
        .collect()
}

fn evaluate(
    model: &HierarchicalNoesis,
    graphs: &[Prepared],
    device: &Device,
    adaptive: bool,
) -> (f64, f64, f64, f64) {
    let mut abs = 0.0f64;
    let mut count = 0usize;
    let mut exact = 0usize;
    let mut reachable_count = 0usize;
    let mut depth = 0usize;
    for graph in graphs {
        let (pred, used) = predict(model, graph, device, adaptive);
        depth += used;
        for i in 0..graph.nodes {
            if graph.reachable[i] > 0.5 {
                let err = (pred.get(i).copied().unwrap_or(f32::NAN) - graph.labels[i]).abs() as f64;
                abs += err;
                count += 1;
                if err <= 0.05 {
                    exact += 1;
                }
                reachable_count += 1;
            }
        }
        let solved = exact_solver(graph);
        if solved.len() != graph.exact.len()
            || solved
                .iter()
                .zip(&graph.exact)
                .any(|(actual, expected)| match (actual, expected) {
                    (Some(a), Some(b)) => (a - b).abs() > 1e-5,
                    (None, None) => false,
                    _ => true,
                })
        {
            panic!("Bellman-Ford exact baseline disagrees with CLRS labels");
        }
    }
    (
        abs / count.max(1) as f64,
        exact as f64 / reachable_count.max(1) as f64,
        depth as f64 / graphs.len().max(1) as f64,
        exact as f64,
    )
}

fn main() -> Result<()> {
    let args = Args::parse();
    let prep_rss_before = current_rss_kib();
    let manifest_path = args.dataset_dir.join("manifest.json");
    let manifest: Manifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
    if !manifest.dataset.contains("CLRS-30") || manifest.version != "1.0.0" {
        bail!("unexpected CLRS manifest identity")
    }
    let manifest_sha = sha_file(&manifest_path)?;
    let ((train, train_sha), (val, val_sha), (test, test_sha)) = (
        read_split(&args.dataset_dir, "train", &manifest, args.train_graphs)?,
        read_split(&args.dataset_dir, "val", &manifest, usize::MAX)?,
        read_split(&args.dataset_dir, "test", &manifest, usize::MAX)?,
    );
    let prep_rss = current_rss_kib();
    if !train.iter().all(|g| g.nodes == 16)
        || !val.iter().all(|g| g.nodes == 16)
        || !test.iter().all(|g| g.nodes == 64)
    {
        bail!("expected 16-node train/validation and 64-node held-out test")
    }
    let device = Device::flex();
    device.seed(args.seed);
    let train_rss_before = current_rss_kib();
    let train_started = Instant::now();
    let mut model = HierarchicalNoesis::new(&device.clone().autodiff());
    let mut optimizer = AdamConfig::new().init();
    for epoch in 0..args.epochs {
        // deterministic shuffle by rotate, avoiding another dataset-sized copy.
        let offset = (epoch * 127) % train.len();
        for j in 0..train.len() {
            let graph = &train[(j + offset) % train.len()];
            let loss = loss_for_graph(&model, graph, &device.clone().autodiff());
            let grads = burn::optim::GradientsParams::from_grads(loss.backward(), &model);
            model = optimizer.step(args.learning_rate, model, grads);
        }
        eprintln!(
            "epoch={} train_graphs={} elapsed_s={:.2}",
            epoch + 1,
            train.len(),
            train_started.elapsed().as_secs_f32()
        );
    }
    let train_elapsed = train_started.elapsed();
    let model = model.valid();
    let train_rss = current_rss_kib();
    if args.output.exists() {
        bail!(
            "refusing to overwrite an existing immutable checkpoint: {}",
            args.output.display()
        );
    }
    if let Some(parent) = args.output.parent() {
        fs::create_dir_all(parent)?;
    }
    model.clone().save_file(&args.output)?;
    let checkpoint_sha = sha_file(&args.output)?;
    let inference_rss_before = current_rss_kib();
    let infer_started = Instant::now();
    let fixed_val = evaluate(&model, &val, &device, false);
    let adaptive_val = evaluate(&model, &val, &device, true);
    let fixed_test = evaluate(&model, &test, &device, false);
    let adaptive_test = evaluate(&model, &test, &device, true);
    let inference_elapsed = infer_started.elapsed();
    let inference_rss = current_rss_kib();
    let max_params = H * (STATIC + H * 2 + 1) + H * (H * 2 + 1) + (H * 2 + 1) + (H + 1);
    println!("{{\"candidate\":\"fast_slow_recursive_workspace_v1\",\"architecture\":\"shared node-local fast recurrence ({} steps/cycle) plus pooled persistent slow global workspace, no edge-wise latent message passing; learned halt head targets training-only mean absolute error <= 0.05; fixed cap {} cycles\",\"reflection_claim\":false,\"dataset\":\"{} {}\",\"manifest_sha256\":\"{}\",\"archive_sha256\":\"{}\",\"split_sha256\":{{\"train\":\"{}\",\"val\":\"{}\",\"test\":\"{}\"}},\"graphs\":{{\"train\":{},\"val\":{},\"test\":{}}},\"params\":{},\"epochs\":{},\"train_s\":{:.3},\"inference_s\":{:.3},\"stage_rss_snapshots_kib\":{{\"before_prepare\":{},\"after_prepare\":{},\"before_train\":{},\"after_train\":{},\"before_inference\":{},\"after_inference\":{}}},\"checkpoint\":{{\"path\":\"{}\",\"sha256\":\"{}\"}},\"validation\":{{\"fixed_mae\":{:.6},\"fixed_within_0_05\":{:.6},\"fixed_cycles\":{:.2},\"adaptive_mae\":{:.6},\"adaptive_within_0_05\":{:.6},\"adaptive_cycles\":{:.2}}},\"held_out_64\":{{\"fixed_mae\":{:.6},\"fixed_within_0_05\":{:.6},\"fixed_cycles\":{:.2},\"adaptive_mae\":{:.6},\"adaptive_within_0_05\":{:.6},\"adaptive_cycles\":{:.2}}},\"task_families_evaluated\":1,\"task_family_limit\":\"Only shortest paths are materialized by this verified exporter; the source archive also contains CLRS BFS, a feasible follow-up task family not included in this run.\",\"exact_solver\":{{\"algorithm\":\"Bellman-Ford over preserved input edges\",\"test_graphs_verified\":{},\"distance_agreement\":1.0}},\"caveat\":\"Experimental neural candidate only; CLRS shortest-path generalization is narrow and is not evidence of general reasoning or learned reflection.\"}}",
        FAST_STEPS, MAX_CYCLES, manifest.dataset, manifest.version, manifest_sha, manifest.archive_sha256, train_sha,val_sha,test_sha, train.len(),val.len(),test.len(),max_params,args.epochs,train_elapsed.as_secs_f64(),inference_elapsed.as_secs_f64(),prep_rss_before.unwrap_or(0),prep_rss.unwrap_or(0),train_rss_before.unwrap_or(0),train_rss.unwrap_or(0),inference_rss_before.unwrap_or(0),inference_rss.unwrap_or(0),args.output.display(),checkpoint_sha,fixed_val.0,fixed_val.1,fixed_val.2,adaptive_val.0,adaptive_val.1,adaptive_val.2,fixed_test.0,fixed_test.1,fixed_test.2,adaptive_test.0,adaptive_test.1,adaptive_test.2,test.len());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> Record {
        Record {
            nodes: 3,
            source: 0,
            edges: vec![
                Edge {
                    from: 0,
                    to: 1,
                    weight: 0.4,
                },
                Edge {
                    from: 1,
                    to: 2,
                    weight: 0.5,
                },
            ],
            distances: vec![Some(0.0), Some(0.4), Some(0.9)],
        }
    }
    #[test]
    fn prepared_features_exclude_target_distances_and_encode_graph_only() {
        let a = record();
        let mut b = record();
        b.distances = vec![Some(0.0), Some(99.0), Some(99.5)];
        let pa = prepare(a).unwrap();
        let pb = prepare(b).unwrap();
        assert_eq!(pa.features, pb.features);
        assert_ne!(pa.labels, pb.labels);
        assert_eq!(pa.source, 0);
        assert_eq!(pa.edges.len(), 2);
    }
    #[test]
    fn bellman_ford_matches_fixture_labels_without_reading_them() {
        let graph = prepare(record()).unwrap();
        let result = exact_solver(&graph);
        assert_eq!(result, vec![Some(0.0), Some(0.4), Some(0.9)]);
    }

    #[test]
    fn recurrent_candidate_has_independent_fast_and_slow_state_transitions() {
        let model = HierarchicalNoesis::new(&Device::flex());
        let (mut fast, mut slow) = model.initial(3, &Device::flex());
        let features = tensor2(vec![0.0; 3 * STATIC], [3, STATIC], &Device::flex());
        let original_fast = fast.clone().into_data().try_to_vec::<f32>().unwrap();
        let original_slow = slow.clone().into_data().try_to_vec::<f32>().unwrap();
        let (f, s, _, _) = model.cycle(fast, slow, &features);
        fast = f;
        slow = s;
        assert_ne!(original_fast, fast.into_data().try_to_vec::<f32>().unwrap());
        assert_ne!(original_slow, slow.into_data().try_to_vec::<f32>().unwrap());
    }
    #[test]
    fn official_manifest_checksums_match_local_clrs_files() {
        let dir = PathBuf::from("/tmp/jev-clrs30-dag");
        if !dir.exists() {
            return;
        }
        let m: Manifest =
            serde_json::from_slice(&fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        for name in ["train", "val", "test"] {
            let actual = sha_file(&dir.join(format!("{name}.jsonl"))).unwrap();
            assert_eq!(actual, m.splits[name].sha256);
        }
    }
}
