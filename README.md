# quantum-py-cli

A lightweight, zero-dependency Python CLI quantum statevector simulator using only the Python standard library.

## Features

- Supports `I`, `X`, `Y`, `Z`, `H`, `S`, `T`, `RX`, `RY`, `RZ`, `CNOT`, `CZ`, and `SWAP`.
- Reads inline circuit strings, `.qc` text files, or standard input.
- Prints an ASCII table of amplitudes, probabilities, and sampled counts, or `--json`.

## Usage

Clone and run directly with Python 3 (no external packages required):

```bash
git clone https://github.com/NextGenQuantumAI/quantum-py-cli.git
cd quantum-py-cli
python3 -m qsim "H 0; CNOT 0 1" --shots 1000
```

Run from a file:

```bash
python3 -m qsim examples/ghz.qc --shots 1000 --seed 42
```

## Run Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
