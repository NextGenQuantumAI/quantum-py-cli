import cmath
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

SQRT1_2 = math.sqrt(0.5)

Matrix2x2 = Tuple[Tuple[complex, complex], Tuple[complex, complex]]

SINGLE_GATES = {
    "I": ((1 + 0j, 0j), (0j, 1 + 0j)),
    "X": ((0j, 1 + 0j), (1 + 0j, 0j)),
    "Y": ((0j, -1j), (1j, 0j)),
    "Z": ((1 + 0j, 0j), (0j, -1 + 0j)),
    "H": ((SQRT1_2 + 0j, SQRT1_2 + 0j), (SQRT1_2 + 0j, -SQRT1_2 + 0j)),
    "S": ((1 + 0j, 0j), (0j, 1j)),
    "T": ((1 + 0j, 0j), (0j, cmath.exp(1j * math.pi / 4))),
}


def rotation_matrix(gate: str, theta: float) -> Matrix2x2:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    if gate == "RX":
        return ((complex(c, 0), complex(0, -s)), (complex(0, -s), complex(c, 0)))
    if gate == "RY":
        return ((complex(c, 0), complex(-s, 0)), (complex(s, 0), complex(c, 0)))
    if gate == "RZ":
        return ((cmath.exp(-0.5j * theta), 0j), (0j, cmath.exp(0.5j * theta)))
    raise ValueError(f"Unsupported rotation gate: {gate}")


@dataclass(frozen=True)
class GateOp:
    gate: str
    targets: Tuple[int, ...]
    angle: Optional[float] = None


class QuantumCircuit:
    """Lightweight big-endian statevector quantum circuit simulator."""

    def __init__(self, num_qubits: int):
        if num_qubits < 1 or num_qubits > 12:
            raise ValueError("num_qubits must be between 1 and 12")
        self.num_qubits = num_qubits
        self.dim = 1 << num_qubits
        self.state: List[complex] = [0j] * self.dim
        self.state[0] = 1 + 0j
        self.ops: List[GateOp] = []

    def apply(self, op: GateOp) -> "QuantumCircuit":
        for q in op.targets:
            if q < 0 or q >= self.num_qubits:
                raise ValueError(f"Qubit index {q} out of range for {self.num_qubits} qubits")

        name = op.gate.upper()
        if name in SINGLE_GATES:
            if len(op.targets) != 1:
                raise ValueError(f"{name} takes 1 qubit")
            self._apply_single(SINGLE_GATES[name], op.targets[0])
        elif name in ("RX", "RY", "RZ"):
            if len(op.targets) != 1 or op.angle is None:
                raise ValueError(f"{name} takes 1 qubit and an angle in radians")
            self._apply_single(rotation_matrix(name, op.angle), op.targets[0])
        elif name in ("CNOT", "CX"):
            if len(op.targets) != 2 or op.targets[0] == op.targets[1]:
                raise ValueError("CNOT takes 2 distinct qubits: control target")
            self._apply_cnot(op.targets[0], op.targets[1])
        elif name == "CZ":
            if len(op.targets) != 2 or op.targets[0] == op.targets[1]:
                raise ValueError("CZ takes 2 distinct qubits: control target")
            self._apply_cz(op.targets[0], op.targets[1])
        elif name == "SWAP":
            if len(op.targets) != 2 or op.targets[0] == op.targets[1]:
                raise ValueError("SWAP takes 2 distinct qubits")
            self._apply_swap(op.targets[0], op.targets[1])
        else:
            raise ValueError(f"Unknown gate: {op.gate}")

        self.ops.append(op)
        return self

    def _apply_single(self, matrix: Matrix2x2, target: int) -> None:
        mask = 1 << (self.num_qubits - 1 - target)
        (u00, u01), (u10, u11) = matrix
        next_state = list(self.state)
        for i in range(self.dim):
            if (i & mask) == 0:
                j = i | mask
                a0, a1 = self.state[i], self.state[j]
                next_state[i] = u00 * a0 + u01 * a1
                next_state[j] = u10 * a0 + u11 * a1
        self.state = next_state

    def _apply_cnot(self, control: int, target: int) -> None:
        c_mask = 1 << (self.num_qubits - 1 - control)
        t_mask = 1 << (self.num_qubits - 1 - target)
        next_state = list(self.state)
        for i in range(self.dim):
            if (i & c_mask) != 0 and (i & t_mask) == 0:
                j = i | t_mask
                next_state[i], next_state[j] = self.state[j], self.state[i]
        self.state = next_state

    def _apply_cz(self, control: int, target: int) -> None:
        c_mask = 1 << (self.num_qubits - 1 - control)
        t_mask = 1 << (self.num_qubits - 1 - target)
        for i in range(self.dim):
            if (i & c_mask) != 0 and (i & t_mask) != 0:
                self.state[i] = -self.state[i]

    def _apply_swap(self, qa: int, qb: int) -> None:
        mask_a = 1 << (self.num_qubits - 1 - qa)
        mask_b = 1 << (self.num_qubits - 1 - qb)
        next_state = list(self.state)
        for i in range(self.dim):
            bit_a = (i & mask_a) != 0
            bit_b = (i & mask_b) != 0
            if not bit_a and bit_b:
                j = (i | mask_a) & ~mask_b
                next_state[i], next_state[j] = self.state[j], self.state[i]
        self.state = next_state

    def probabilities(self) -> List[float]:
        return [abs(amp) ** 2 for amp in self.state]

    def basis_labels(self) -> List[str]:
        return [format(i, f"0{self.num_qubits}b") for i in range(self.dim)]

    def sample(self, shots: int = 1000, seed: Optional[int] = None) -> List[int]:
        if shots < 1:
            raise ValueError("shots must be >= 1")
        rng = random.Random(seed)
        probs = self.probabilities()
        indices = list(range(self.dim))
        picks = rng.choices(indices, weights=probs, k=shots)
        counts = [0] * self.dim
        for idx in picks:
            counts[idx] += 1
        return counts


def parse_program(text: str, num_qubits: Optional[int] = None) -> QuantumCircuit:
    """Parse a semicolon or newline separated list of gate instructions."""
    raw_lines: List[str] = []
    for line in text.splitlines():
        clean = line.split("#", 1)[0].strip()
        if not clean:
            continue
        for part in clean.split(";"):
            stmt = part.strip()
            if stmt:
                raw_lines.append(stmt)

    parsed_ops: List[GateOp] = []
    max_qubit = 0

    for stmt in raw_lines:
        tokens = stmt.split()
        gate = tokens[0].upper()
        if gate in SINGLE_GATES:
            if len(tokens) != 2:
                raise ValueError(f"Expected '{gate} <qubit>', got: {stmt}")
            q = int(tokens[1])
            max_qubit = max(max_qubit, q)
            parsed_ops.append(GateOp(gate, (q,)))
        elif gate in ("RX", "RY", "RZ"):
            if len(tokens) != 3:
                raise ValueError(f"Expected '{gate} <qubit> <radians>', got: {stmt}")
            q = int(tokens[1])
            angle = float(tokens[2])
            max_qubit = max(max_qubit, q)
            parsed_ops.append(GateOp(gate, (q,), angle=angle))
        elif gate in ("CNOT", "CX", "CZ", "SWAP"):
            if len(tokens) != 3:
                raise ValueError(f"Expected '{gate} <q1> <q2>', got: {stmt}")
            q1, q2 = int(tokens[1]), int(tokens[2])
            max_qubit = max(max_qubit, q1, q2)
            parsed_ops.append(GateOp(gate, (q1, q2)))
        else:
            raise ValueError(f"Unknown instruction: {stmt}")

    inferred_qubits = max_qubit + 1 if parsed_ops else 1
    total_qubits = num_qubits if num_qubits is not None else inferred_qubits
    if total_qubits < inferred_qubits:
        raise ValueError(f"Circuit uses qubit {max_qubit}, need at least {inferred_qubits} qubits")

    qc = QuantumCircuit(total_qubits)
    for op in parsed_ops:
        qc.apply(op)
    return qc
