import json
import math
import unittest

from qsim.cli import main as cli_main
from qsim.simulator import QuantumCircuit, parse_program


class SimulatorTests(unittest.TestCase):
    def test_bell_state(self):
        qc = parse_program("H 0; CNOT 0 1")
        probs = qc.probabilities()
        self.assertEqual(qc.num_qubits, 2)
        self.assertAlmostEqual(probs[0], 0.5, places=7)
        self.assertAlmostEqual(probs[1], 0.0, places=7)
        self.assertAlmostEqual(probs[2], 0.0, places=7)
        self.assertAlmostEqual(probs[3], 0.5, places=7)

    def test_interference_h_z_h(self):
        qc = parse_program("H 0; Z 0; H 0")
        probs = qc.probabilities()
        self.assertAlmostEqual(probs[0], 0.0, places=7)
        self.assertAlmostEqual(probs[1], 1.0, places=7)

    def test_rx_pi_flips_qubit(self):
        qc = parse_program(f"RX 0 {math.pi}")
        probs = qc.probabilities()
        self.assertAlmostEqual(probs[0], 0.0, places=7)
        self.assertAlmostEqual(probs[1], 1.0, places=7)

    def test_swap_big_endian(self):
        qc = parse_program("X 0; SWAP 0 1")
        probs = qc.probabilities()
        self.assertAlmostEqual(probs[1], 1.0, places=7)
        self.assertAlmostEqual(probs[2], 0.0, places=7)

    def test_sample_seed_reproducible(self):
        qc = QuantumCircuit(1)
        qc = parse_program("H 0")
        c1 = qc.sample(shots=500, seed=42)
        c2 = qc.sample(shots=500, seed=42)
        self.assertEqual(c1, c2)
        self.assertEqual(sum(c1), 500)

    def test_cli_json_output(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["H 0; CNOT 0 1", "--shots", "200", "--seed", "7", "--json"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["num_qubits"], 2)
        self.assertEqual(sum(s["count"] for s in data["states"]), 200)


if __name__ == "__main__":
    unittest.main()
