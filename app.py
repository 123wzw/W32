from flask import Flask, request, jsonify
from flask_cors import CORS
import qutip as qt
import numpy as np
import random

app = Flask(__name__)
CORS(app)

GATE_MAP = {
    'H': qt.hadamard_transform,
    'X': qt.sigmax,
    'Y': qt.sigmay,
    'Z': qt.sigmaz,
    'S': qt.s_gate,
    'T': qt.t_gate,
}

TWO_QUBIT_GATES = ['CNOT', 'SWAP', 'CZ']
MEASURE_OPERATIONS = ['MEASURE', 'MEASURE_ALL']

def apply_single_qubit_gate(gate_name, target_qubit, num_qubits):
    gate_func = GATE_MAP[gate_name]
    operators = [qt.qeye(2)] * num_qubits
    operators[target_qubit] = gate_func()
    return qt.tensor(operators)

def apply_cnot(control_qubit, target_qubit, num_qubits):
    return qt.cnot(num_qubits, control_qubit, target_qubit)

def apply_swap(qubit1, qubit2, num_qubits):
    return qt.swap(num_qubits, qubit1, qubit2)

def apply_cz(control_qubit, target_qubit, num_qubits):
    return qt.cz(num_qubits, control_qubit, target_qubit)

def create_amplitude_damping_channel(gamma, target_qubit, num_qubits):
    if gamma <= 0:
        return qt.qeye(2**num_qubits)
    ad = qt.amplitude_damping_channel(gamma, targets=[target_qubit], N=num_qubits)
    return ad

def create_phase_damping_channel(gamma_phase, target_qubit, num_qubits):
    if gamma_phase <= 0:
        return qt.qeye(2**num_qubits)
    pd = qt.phase_damping_channel(gamma_phase, targets=[target_qubit], N=num_qubits)
    return pd

def apply_noise_channel(rho, target_qubit, num_qubits, t1, t2, gate_time):
    if t1 is None and t2 is None:
        return rho
    
    if t1 is not None and t1 > 0:
        gamma_amp = 1 - np.exp(-gate_time / t1)
        ad_channel = create_amplitude_damping_channel(gamma_amp, target_qubit, num_qubits)
        rho = ad_channel(rho)
    
    if t2 is not None and t2 > 0:
        gamma_phase = 1 - np.exp(-gate_time / t2)
        pd_channel = create_phase_damping_channel(gamma_phase, target_qubit, num_qubits)
        rho = pd_channel(rho)
    
    return rho

def measure_single_qubit_pure(state, target_qubit, num_qubits):
    state_vector = state.full().flatten()
    dim = 2 ** num_qubits
    
    prob_0 = 0.0
    prob_1 = 0.0
    
    for i in range(dim):
        bit_value = (i >> (num_qubits - 1 - target_qubit)) & 1
        amplitude = state_vector[i]
        prob = abs(amplitude) ** 2
        if bit_value == 0:
            prob_0 += prob
        else:
            prob_1 += prob
    
    random_value = random.random()
    if random_value < prob_0:
        result = 0
        renorm_factor = np.sqrt(prob_0) if prob_0 > 0 else 1.0
    else:
        result = 1
        renorm_factor = np.sqrt(prob_1) if prob_1 > 0 else 1.0
    
    new_state_vector = np.zeros(dim, dtype=complex)
    for i in range(dim):
        bit_value = (i >> (num_qubits - 1 - target_qubit)) & 1
        if bit_value == result:
            new_state_vector[i] = state_vector[i] / renorm_factor
    
    new_state = qt.Qobj(new_state_vector.reshape(dim, 1))
    return new_state, result

def measure_single_qubit_mixed(rho, target_qubit, num_qubits):
    dim = 2 ** num_qubits
    P0 = qt.qeye(2)
    P0.data[1, 1] = 0
    P1 = qt.qeye(2)
    P1.data[0, 0] = 0
    
    projectors_0 = [qt.qeye(2)] * num_qubits
    projectors_0[target_qubit] = P0
    P0_full = qt.tensor(projectors_0)
    
    projectors_1 = [qt.qeye(2)] * num_qubits
    projectors_1[target_qubit] = P1
    P1_full = qt.tensor(projectors_1)
    
    prob_0 = (P0_full * rho * P0_full.dag()).tr().real
    prob_1 = (P1_full * rho * P1_full.dag()).tr().real
    
    total_prob = prob_0 + prob_1
    if total_prob < 1e-10:
        prob_0 = 0.5
        prob_1 = 0.5
    
    random_value = random.random()
    if random_value < prob_0:
        result = 0
        new_rho = P0_full * rho * P0_full.dag()
        if prob_0 > 1e-10:
            new_rho = new_rho / prob_0
    else:
        result = 1
        new_rho = P1_full * rho * P1_full.dag()
        if prob_1 > 1e-10:
            new_rho = new_rho / prob_1
    
    return new_rho, result

def measure_all_qubits_pure(state, num_qubits):
    state_vector = state.full().flatten()
    probabilities = [abs(amp) ** 2 for amp in state_vector]
    
    random_value = random.random()
    cumulative = 0.0
    result_index = 0
    
    for i, prob in enumerate(probabilities):
        cumulative += prob
        if random_value < cumulative:
            result_index = i
            break
    
    result_bits = [(result_index >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)]
    
    new_state_vector = np.zeros_like(state_vector)
    new_state_vector[result_index] = 1.0
    new_state = qt.Qobj(new_state_vector.reshape(len(new_state_vector), 1))
    
    return new_state, result_bits

def measure_all_qubits_mixed(rho, num_qubits):
    dim = 2 ** num_qubits
    probabilities = np.abs(np.diag(rho.full())).real
    probabilities = probabilities / np.sum(probabilities) if np.sum(probabilities) > 0 else probabilities
    
    random_value = random.random()
    cumulative = 0.0
    result_index = 0
    
    for i, prob in enumerate(probabilities):
        cumulative += prob
        if random_value < cumulative:
            result_index = i
            break
    
    result_bits = [(result_index >> (num_qubits - 1 - q)) & 1 for q in range(num_qubits)]
    
    new_rho = qt.fock_dm(dim, result_index)
    
    return new_rho, result_bits

def simulate_circuit(num_qubits, operations, shots=1, noise_config=None):
    has_noise = noise_config is not None and noise_config.get('enabled', False)
    
    if has_noise:
        return simulate_circuit_mixed(num_qubits, operations, shots, noise_config)
    else:
        return simulate_circuit_pure(num_qubits, operations, shots), None

def simulate_circuit_pure(num_qubits, operations, shots=1):
    all_measurement_results = []
    final_state = None
    
    for shot_idx in range(shots):
        state = qt.tensor([qt.basis(2, 0)] * num_qubits)
        measurement_results = {}
        
        for op in operations:
            op_name = op.get('name', '').upper()
            
            if op_name in GATE_MAP:
                target = op.get('target', 0)
                if target >= num_qubits:
                    raise ValueError(f"Target qubit {target} out of range for {num_qubits}-qubit circuit")
                operator = apply_single_qubit_gate(op_name, target, num_qubits)
                state = operator * state
            
            elif op_name == 'CNOT':
                control = op.get('control', 0)
                target = op.get('target', 1)
                if control >= num_qubits or target >= num_qubits:
                    raise ValueError(f"Qubit index out of range for {num_qubits}-qubit circuit")
                operator = apply_cnot(control, target, num_qubits)
                state = operator * state
            
            elif op_name == 'SWAP':
                qubit1 = op.get('qubit1', 0)
                qubit2 = op.get('qubit2', 1)
                if qubit1 >= num_qubits or qubit2 >= num_qubits:
                    raise ValueError(f"Qubit index out of range for {num_qubits}-qubit circuit")
                operator = apply_swap(qubit1, qubit2, num_qubits)
                state = operator * state
            
            elif op_name == 'CZ':
                control = op.get('control', 0)
                target = op.get('target', 1)
                if control >= num_qubits or target >= num_qubits:
                    raise ValueError(f"Qubit index out of range for {num_qubits}-qubit circuit")
                operator = apply_cz(control, target, num_qubits)
                state = operator * state
            
            elif op_name == 'MEASURE':
                target = op.get('target', 0)
                classical_bit = op.get('classical_bit', target)
                if target >= num_qubits:
                    raise ValueError(f"Target qubit {target} out of range for {num_qubits}-qubit circuit")
                state, result = measure_single_qubit_pure(state, target, num_qubits)
                measurement_results[classical_bit] = result
            
            elif op_name == 'MEASURE_ALL':
                state, results = measure_all_qubits_pure(state, num_qubits)
                for i, r in enumerate(results):
                    measurement_results[i] = r
            
            else:
                raise ValueError(f"Unsupported operation: {op_name}")
        
        all_measurement_results.append(measurement_results)
        if shot_idx == 0:
            final_state = state
    
    return final_state, all_measurement_results

def simulate_circuit_mixed(num_qubits, operations, shots=1, noise_config=None):
    t1 = noise_config.get('t1')
    t2 = noise_config.get('t2')
    gate_time = noise_config.get('gate_time', 1.0)
    
    all_measurement_results = []
    final_rho = None
    
    for shot_idx in range(shots):
        rho = qt.tensor([qt.fock_dm(2, 0)] * num_qubits)
        measurement_results = {}
        
        for op in operations:
            op_name = op.get('name', '').upper()
            affected_qubits = []
            
            if op_name in GATE_MAP:
                target = op.get('target', 0)
                if target >= num_qubits:
                    raise ValueError(f"Target qubit {target} out of range for {num_qubits}-qubit circuit")
                operator = apply_single_qubit_gate(op_name, target, num_qubits)
                rho = operator * rho * operator.dag()
                affected_qubits = [target]
            
            elif op_name == 'CNOT':
                control = op.get('control', 0)
                target = op.get('target', 1)
                if control >= num_qubits or target >= num_qubits:
                    raise ValueError(f"Qubit index out of range for {num_qubits}-qubit circuit")
                operator = apply_cnot(control, target, num_qubits)
                rho = operator * rho * operator.dag()
                affected_qubits = [control, target]
            
            elif op_name == 'SWAP':
                qubit1 = op.get('qubit1', 0)
                qubit2 = op.get('qubit2', 1)
                if qubit1 >= num_qubits or qubit2 >= num_qubits:
                    raise ValueError(f"Qubit index out of range for {num_qubits}-qubit circuit")
                operator = apply_swap(qubit1, qubit2, num_qubits)
                rho = operator * rho * operator.dag()
                affected_qubits = [qubit1, qubit2]
            
            elif op_name == 'CZ':
                control = op.get('control', 0)
                target = op.get('target', 1)
                if control >= num_qubits or target >= num_qubits:
                    raise ValueError(f"Qubit index out of range for {num_qubits}-qubit circuit")
                operator = apply_cz(control, target, num_qubits)
                rho = operator * rho * operator.dag()
                affected_qubits = [control, target]
            
            elif op_name == 'MEASURE':
                target = op.get('target', 0)
                classical_bit = op.get('classical_bit', target)
                if target >= num_qubits:
                    raise ValueError(f"Target qubit {target} out of range for {num_qubits}-qubit circuit")
                rho, result = measure_single_qubit_mixed(rho, target, num_qubits)
                measurement_results[classical_bit] = result
                affected_qubits = []
            
            elif op_name == 'MEASURE_ALL':
                rho, results = measure_all_qubits_mixed(rho, num_qubits)
                for i, r in enumerate(results):
                    measurement_results[i] = r
                affected_qubits = []
            
            else:
                raise ValueError(f"Unsupported operation: {op_name}")
            
            for qubit in affected_qubits:
                rho = apply_noise_channel(rho, qubit, num_qubits, t1, t2, gate_time)
        
        all_measurement_results.append(measurement_results)
        if shot_idx == 0:
            final_rho = rho
    
    return final_rho, all_measurement_results

@app.route('/simulate', methods=['POST'])
def simulate():
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No JSON data provided'}), 400
        
        num_qubits = data.get('num_qubits', 2)
        operations = data.get('operations', data.get('gates', []))
        shots = data.get('shots', 1)
        noise_config = data.get('noise')
        
        if num_qubits < 1 or num_qubits > 10:
            return jsonify({'error': 'Number of qubits must be between 1 and 10'}), 400
        
        if not isinstance(operations, list):
            return jsonify({'error': 'Operations must be a list'}), 400
        
        if shots < 1 or shots > 100000:
            return jsonify({'error': 'Number of shots must be between 1 and 100000'}), 400
        
        final_state, measurement_results = simulate_circuit(num_qubits, operations, shots, noise_config)
        
        counts = {}
        for result in measurement_results:
            bitstring = ''.join([str(result.get(i, 0)) for i in range(num_qubits)])
            counts[bitstring] = counts.get(bitstring, 0) + 1
        
        response = {
            'num_qubits': num_qubits,
            'shots': shots,
            'basis_states': [f"|{bin(i)[2:].zfill(num_qubits)}⟩" for i in range(2**num_qubits)],
            'measurement_results': measurement_results,
            'counts': counts
        }
        
        if noise_config and noise_config.get('enabled', False):
            rho_matrix = final_state.full()
            response['density_matrix'] = {
                'real': [[float(c.real) for c in row] for row in rho_matrix],
                'imag': [[float(c.imag) for c in row] for row in rho_matrix]
            }
            response['population'] = [float(np.abs(rho_matrix[i, i])) for i in range(2**num_qubits)]
            response['purity'] = float((final_state * final_state).tr().real)
            response['noise_config'] = noise_config
        else:
            state_vector = final_state.full().flatten()
            response['state_vector'] = {
                'real': [float(c.real) for c in state_vector],
                'imag': [float(c.imag) for c in state_vector]
            }
            response['probabilities'] = [float(abs(c)**2) for c in state_vector]
        
        return jsonify(response)
    
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Simulation error: {str(e)}'}), 500

@app.route('/gates', methods=['GET'])
def get_available_gates():
    return jsonify({
        'single_qubit_gates': list(GATE_MAP.keys()),
        'two_qubit_gates': TWO_QUBIT_GATES,
        'measurement_operations': MEASURE_OPERATIONS
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'qutip_version': qt.__version__})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
