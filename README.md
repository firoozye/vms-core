# VMS Core Subset

This repository contains a self-contained, low-latency core subset of the **Verified Market Simulator (VMS)** matching engine and its associated mathematical proofs of correctness.
This is a subset of the core work by begun as a project with https://github.com/alunity, https://github.com/Maksymilian-Sieklinski, https://github.com/dachenzo.


## Structure

* **`lib/`**: Standalone OCaml modules containing:
  * `corridor_protocol`: Lock-free atomic shared-memory state sharing.
  * `risk_gate`: Order size risk gates enforcing strict position limits.
  * `mm_utils`: Slicing/pricing utility helpers.
* **`proof/`**: Mathematical specification and inductive correctness proofs in Rocq (Coq).
* **`test/`**: Pure OCaml unit tests validating boundary quoter execution.
* **`extension/queue_position/`**: Standalone L2 queue-position estimation extension (unverified research code, separate from the verified core).

## Building the OCaml Library

To build the project and execute the tests, ensure you have OCaml (5.x recommended) and Dune installed:

```bash
# Build the library
dune build

# Run the quoter boundary tests
dune exec test/test_quoter.exe
```

## Verifying the Proofs & Compiling to OCaml

The correctness proofs are written in Rocq. To check the proofs and extract OCaml code:

```bash
cd proof/
# Verify core components
coqc RiskGate.v
coqc SafetyProofs.v

# Extract Coq proof specifications to OCaml code
coqc Extraction.v
```

The output of `coqc SafetyProofs.v` should complete silently without errors, proving that the risk gate is mathematically guaranteed to prevent position limit violations. Running `coqc Extraction.v` will dynamically generate a clean OCaml file `extracted_risk_gate.ml` that maps precisely to our verified Coq model.

## Running the End-to-End Python-OCaml Pipeline

The simulator relies on a Python preprocessing stage to pack raw CSV feeds into high-speed binary formats, and a lock-free corridor layout for communication:

1. **Python Shared Memory Corridor**: Look at `lib/corridor_protocol.py`, which mirrors the memory-mapped layout in `lib/corridor_protocol.ml` to parse states.
2. **Convert CSV data**: Run our packing script on the mock LOBSTER data files included in the test directory:
   ```bash
   python3 scripts/csv_to_tvms.py test/message_mock.csv test/orderbook_mock.csv data.tvms
   ```
   This generates `data.tvms`, a packed binary file that the OCaml backtester can map directly into memory.

## Accessing Real LOBSTER Market Data

To run full simulations, you can obtain free, high-density Level 3 LOBSTER data samples directly from the official LOBSTER catalog:

1. Visit [LOBSTER Data Samples](https://lobsterdata.com/info/DataSamples.php).
2. Download the free sample CSV files containing the `message` and `orderbook` logs (e.g., for AAPL or AMZN).
3. Convert them using the same python script:
   ```bash
   python3 scripts/csv_to_tvms.py message.csv orderbook.csv data.tvms
   ```

## Extension: L2 Queue-Position Estimation (`extension/queue_position/`)

This extension provides nanosecond online L2 queue-position estimators trained on L3 ground-truth labels via DAgger, without depending on the full private VMS repository. It is **unverified empirical/ML research code** and is kept separate from the verified core in `lib/` and `proof/`.

### Layout

* **`ocaml/`**: Zero-allocation `Queue_estimator` library (`lib/queue_estimator.ml`), unit test (`test/test_queue_estimator.ml`), and replay benchmark (`bench/bench_queue_estimator.ml`). Supports both cancel models (`Pessimistic`, `Proportional`, `Optimistic`, `Size_match`, `Table`, `Logistic`, `Rff`, `Mlp`) and trade-print models (`Visible_fifo`, `Phi_const`, `Depth_match`, `Print_logistic`, `Print_mlp`).
* **`python/`**: Standalone LOBSTER L3-to-L2 probe labeller (`lobster_labels.py`), DAgger training and evaluation (`estimators.py`, `universality.py`), and parameter exporter (`export_params_txt.py`).
* **`scripts/`**: LOBSTER data utilities (`request_lobster.py`, `download_lobster.py`, `batch_lobster.py`, `label_archive.sh`) using the user's own `LOBSTER_USER` / `LOBSTER_PWD` credentials (see [scripts/README.md](extension/queue_position/scripts/README.md) for the step-by-step pipeline).
* **`weights/aapl_2026-08/`**: Pre-trained AAPL model weights (`params.json`, `params.txt`) that transfer across US equities and ES futures.
* **`results/`**: Aggregate evaluation metrics (`metrics*.json`, `universality.csv`). No licensed market data or per-event sample files are included.

### Building and Testing the Extension

From the `vms-core/` root:

```bash
# Build both vms-core and the queue_position extension
dune build

# Run the queue-position unit tests
dune exec extension/queue_position/ocaml/test/test_queue_estimator.exe

# Run the OCaml replay benchmark on a labelled LOBSTER CSV
dune exec extension/queue_position/ocaml/bench/bench_queue_estimator.exe -- \
  <labels.csv> extension/queue_position/weights/aapl_2026-08/params.txt 5
```

### Running the Python Pipeline on LOBSTER Data

```bash
pip install -r extension/queue_position/python/requirements.txt

# 1. Generate L3->L2 probe labels from a LOBSTER message CSV
python3 extension/queue_position/python/lobster_labels.py \
  <message.csv> labels.csv

# 2. Train via DAgger rollouts and evaluate on held-out days
python3 extension/queue_position/python/estimators.py \
  --train <train_labels.csv> --test <test_labels.csv> --out results_out/

# 3. Export fitted weights to plain text for the OCaml estimator
python3 extension/queue_position/python/export_params_txt.py \
  results_out/params.json params.txt
```
