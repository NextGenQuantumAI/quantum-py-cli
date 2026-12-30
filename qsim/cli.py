import argparse
import json
import sys
from pathlib import Path

from .simulator import parse_program


def format_complex(c: complex) -> str:
    re = 0.0 if abs(c.real) < 1e-9 else c.real
    im = 0.0 if abs(c.imag) < 1e-9 else c.imag
    if im == 0.0:
        return f"{re: .4f}"
    if re == 0.0:
        return f"{im: .4f}i"
    sign = "+" if im >= 0 else "-"
    return f"{re: .3f}{sign}{abs(im):.3f}i"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="qsim",
        description="Run simple quantum circuits from the command line.",
    )
    parser.add_argument(
        "circuit",
        nargs="?",
        help='Inline circuit string (e.g. "H 0; CNOT 0 1") or path to a .qc file.',
    )
    parser.add_argument("-q", "--qubits", type=int, default=None, help="Number of qubits")
    parser.add_argument("-s", "--shots", type=int, default=1000, help="Measurement shots")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for sampling")
    parser.add_argument("--all", action="store_true", help="Show zero-probability states too")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of ASCII table")
    args = parser.parse_args(argv)

    if args.circuit:
        candidate = Path(args.circuit)
        text = candidate.read_text(encoding="utf-8") if candidate.is_file() else args.circuit
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.print_help()
        return 1

    qc = parse_program(text, num_qubits=args.qubits)
    labels = qc.basis_labels()
    probs = qc.probabilities()
    counts = qc.sample(shots=args.shots, seed=args.seed)

    if args.json:
        payload = {
            "num_qubits": qc.num_qubits,
            "shots": args.shots,
            "states": [
                {
                    "basis": label,
                    "amplitude": [amp.real, amp.imag],
                    "probability": round(prob, 8),
                    "count": count,
                }
                for label, amp, prob, count in zip(labels, qc.state, probs, counts)
                if args.all or prob > 1e-9 or count > 0
            ],
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Qubits: {qc.num_qubits} | Gates: {len(qc.ops)} | Shots: {args.shots}")
    print(f"{'State':<10} {'Amplitude':<18} {'Prob':>8} {'Counts':>8}")
    print("-" * 48)
    for label, amp, prob, count in zip(labels, qc.state, probs, counts):
        if not args.all and prob <= 1e-9 and count == 0:
            continue
        print(f"|{label}>   {format_complex(amp):<18} {prob * 100:7.2f}% {count:8d}")
    return 0
