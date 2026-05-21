import requests
import json
from collections import Counter

BASE_URL = 'http://localhost:5000'

def test_health_check():
    print("=== Testing Health Check ===")
    response = requests.get(f'{BASE_URL}/health')
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_get_gates():
    print("=== Testing Get Available Gates ===")
    response = requests.get(f'{BASE_URL}/gates')
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_bell_state():
    print("=== Testing Bell State Simulation (H + CNOT) ===")
    circuit = {
        "num_qubits": 2,
        "gates": [
            {"name": "H", "target": 0},
            {"name": "CNOT", "control": 0, "target": 1}
        ]
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Response: {json.dumps(result, indent=2)}")
    
    if 'state_vector' in result:
        real = result['state_vector']['real']
        imag = result['state_vector']['imag']
        print("\nState Vector:")
        for i, (r, im) in enumerate(zip(real, imag)):
            basis = result['basis_states'][i]
            prob = result['probabilities'][i]
            print(f"  {basis}: {r:.4f} + {im:.4f}i (prob: {prob:.4f})")
    print()

def test_single_qubit_hadamard():
    print("=== Testing Single Qubit Hadamard ===")
    circuit = {
        "num_qubits": 1,
        "gates": [
            {"name": "H", "target": 0}
        ]
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Response: {json.dumps(result, indent=2)}")
    print()

def test_three_qubit_circuit():
    print("=== Testing Three Qubit Circuit ===")
    circuit = {
        "num_qubits": 3,
        "gates": [
            {"name": "H", "target": 0},
            {"name": "CNOT", "control": 0, "target": 1},
            {"name": "CNOT", "control": 1, "target": 2},
            {"name": "X", "target": 2}
        ]
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    print(f"Response: {json.dumps(result, indent=2)}")
    print()

def test_invalid_circuit():
    print("=== Testing Invalid Circuit (Error Handling) ===")
    circuit = {
        "num_qubits": 2,
        "gates": [
            {"name": "INVALID_GATE", "target": 0}
        ]
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_quantum_measurement_probabilistic():
    print("=== Testing Probabilistic Quantum Measurement ===")
    print("Running Hadamard + Measure 20 times to show randomness...")
    print()
    
    all_results = []
    for i in range(20):
        circuit = {
            "num_qubits": 1,
            "operations": [
                {"name": "H", "target": 0},
                {"name": "MEASURE", "target": 0, "classical_bit": 0}
            ],
            "shots": 1
        }
        response = requests.post(f'{BASE_URL}/simulate', json=circuit)
        result = response.json()
        measurement = result['measurement_results'][0]
        all_results.append(measurement.get(0, '?'))
        print(f"  Run {i+1}: Measurement result = {measurement.get(0, '?')}")
    
    print()
    count_0 = all_results.count(0)
    count_1 = all_results.count(1)
    print(f"Summary: |0⟩: {count_0} times, |1⟩: {count_1} times")
    print(f"Expected roughly 50/50 for Hadamard state")
    print()

def test_bell_state_measurement():
    print("=== Testing Bell State Measurement (1000 shots) ===")
    circuit = {
        "num_qubits": 2,
        "operations": [
            {"name": "H", "target": 0},
            {"name": "CNOT", "control": 0, "target": 1},
            {"name": "MEASURE_ALL"}
        ],
        "shots": 1000
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    
    print(f"\nCounts from 1000 shots:")
    for bitstring, count in sorted(result['counts'].items()):
        percentage = (count / 1000) * 100
        print(f"  |{bitstring}⟩: {count} times ({percentage:.1f}%)")
    
    print("\nExpected: Roughly 50% |00⟩ and 50% |11⟩ (Bell state correlation)")
    print("Notice: |01⟩ and |10⟩ should have zero or near-zero counts!")
    print()

def test_single_qubit_measure_multishot():
    print("=== Testing Single Qubit Measurement with Multiple Shots ===")
    circuit = {
        "num_qubits": 1,
        "operations": [
            {"name": "H", "target": 0},
            {"name": "MEASURE", "target": 0, "classical_bit": 0}
        ],
        "shots": 1000
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    
    print(f"\nCounts from 1000 shots:")
    for bitstring, count in sorted(result['counts'].items()):
        percentage = (count / 1000) * 100
        print(f"  |{bitstring}⟩: {count} times ({percentage:.1f}%)")
    
    print("\nExpected: Roughly 50% |0⟩ and 50% |1⟩")
    print()

def test_deterministic_measurement():
    print("=== Testing Deterministic Measurement (|0⟩ state) ===")
    circuit = {
        "num_qubits": 1,
        "operations": [
            {"name": "MEASURE", "target": 0, "classical_bit": 0}
        ],
        "shots": 100
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    
    print(f"\nCounts from 100 shots on |0⟩ state:")
    for bitstring, count in sorted(result['counts'].items()):
        percentage = (count / 100) * 100
        print(f"  |{bitstring}⟩: {count} times ({percentage:.1f}%)")
    
    print("\nExpected: 100% |0⟩ (deterministic, no superposition)")
    print()

def test_noise_model():
    print("=== Testing Noise Model Simulation ===")
    
    circuit = {
        "num_qubits": 1,
        "operations": [
            {"name": "H", "target": 0}
        ],
        "shots": 1,
        "noise": {
            "enabled": True,
            "t1": 5.0,
            "t2": 3.0,
            "gate_time": 1.0
        }
    }
    
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    
    print("\nDensity Matrix (real part):")
    real_matrix = result['density_matrix']['real']
    for i, row in enumerate(real_matrix):
        row_str = "  ".join([f"{val:7.4f}" for val in row])
        print(f"  {row_str}")
    
    print("\nDensity Matrix (imaginary part):")
    imag_matrix = result['density_matrix']['imag']
    for i, row in enumerate(imag_matrix):
        row_str = "  ".join([f"{val:7.4f}" for val in row])
        print(f"  {row_str}")
    
    print(f"\nPurity: {result['purity']:.6f}")
    print("Population:")
    for i, pop in enumerate(result['population']):
        basis = result['basis_states'][i]
        print(f"  {basis}: {pop:.6f}")
    
    print("\nNote: Purity < 1.0 indicates a mixed state due to noise")
    print("      For a pure state, purity should be 1.0")
    print()

def test_noise_vs_noiseless():
    print("=== Comparing Noisy vs Noiseless Simulation ===")
    
    print("--- Noiseless (ideal) ---")
    circuit_ideal = {
        "num_qubits": 2,
        "operations": [
            {"name": "H", "target": 0},
            {"name": "CNOT", "control": 0, "target": 1}
        ],
        "shots": 1000,
        "noise": {
            "enabled": False
        }
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit_ideal)
    result_ideal = response.json()
    
    print("State vector probabilities:")
    for i, (basis, prob) in enumerate(zip(result_ideal['basis_states'], result_ideal['probabilities'])):
        print(f"  {basis}: {prob:.6f}")
    print(f"  (Pure state, no noise)")
    
    print("\n--- With T1/T2 Noise ---")
    circuit_noisy = {
        "num_qubits": 2,
        "operations": [
            {"name": "H", "target": 0},
            {"name": "CNOT", "control": 0, "target": 1}
        ],
        "shots": 1000,
        "noise": {
            "enabled": True,
            "t1": 10.0,
            "t2": 5.0,
            "gate_time": 1.0
        }
    }
    response = requests.post(f'{BASE_URL}/simulate', json=circuit_noisy)
    result_noisy = response.json()
    
    print("Density matrix diagonal (population):")
    for i, (basis, pop) in enumerate(zip(result_noisy['basis_states'], result_noisy['population'])):
        print(f"  {basis}: {pop:.6f}")
    print(f"  Purity: {result_noisy['purity']:.6f}")
    
    print("\nMeasurement counts (1000 shots):")
    for bitstring, count in sorted(result_noisy['counts'].items()):
        percentage = (count / 1000) * 100
        print(f"  |{bitstring}⟩: {count} times ({percentage:.1f}%)")
    
    print("\nNote: Noise causes population to leak from |00⟩ and |11⟩ to |01⟩ and |10⟩")
    print("      In the ideal case, |01⟩ and |10⟩ should have 0 counts")
    print()

def test_noise_with_measurement():
    print("=== Testing Noise with Measurement Operations ===")
    
    circuit = {
        "num_qubits": 1,
        "operations": [
            {"name": "H", "target": 0},
            {"name": "MEASURE", "target": 0, "classical_bit": 0}
        ],
        "shots": 1000,
        "noise": {
            "enabled": True,
            "t1": 2.0,
            "t2": 1.0,
            "gate_time": 0.5
        }
    }
    
    response = requests.post(f'{BASE_URL}/simulate', json=circuit)
    print(f"Status: {response.status_code}")
    result = response.json()
    
    print(f"\nPurity: {result['purity']:.6f}")
    print("Population:")
    for i, pop in enumerate(result['population']):
        basis = result['basis_states'][i]
        print(f"  {basis}: {pop:.6f}")
    
    print("\nMeasurement counts (1000 shots):")
    for bitstring, count in sorted(result['counts'].items()):
        percentage = (count / 1000) * 100
        print(f"  |{bitstring}⟩: {count} times ({percentage:.1f}%)")
    
    print("\nNote: With strong noise, the superposition is destroyed and")
    print("      the measurement results may deviate from 50/50")
    print()

if __name__ == '__main__':
    try:
        test_health_check()
        test_get_gates()
        test_bell_state()
        test_single_qubit_hadamard()
        test_three_qubit_circuit()
        test_invalid_circuit()
        test_quantum_measurement_probabilistic()
        test_bell_state_measurement()
        test_single_qubit_measure_multishot()
        test_deterministic_measurement()
        test_noise_model()
        test_noise_vs_noiseless()
        test_noise_with_measurement()
        print("All tests completed!")
    except requests.exceptions.ConnectionError:
        print("Error: Could not connect to the server. Make sure the server is running on port 5000.")
        print("Run: python app.py")
