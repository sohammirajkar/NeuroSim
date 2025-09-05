# Thanatos NeuroSim 2

A computational neuroscience simulation framework for modeling near-death neurotransmitter surges using data from the Allen Brain Atlas. This project combines pharmacokinetic/pharmacodynamic (PK/PD) modeling with neural network simulation to study brain activity during critical states.

## Features

- **PK/PD Modeling**: Simulates compound pharmacokinetics and receptor occupancy
- **ChEMBL Integration**: Fetches real compound-target binding data from ChEMBL REST API
- **Clinical Trial Simulation**: Models randomized controlled trials with effect size calculations
- **Network-Safe**: Gracefully handles API failures with fallback synthetic parameters
- **Extensible Architecture**: Modular design supporting additional simulation components

## Project Structure

- `src/` : Core Python modules
  - `pkpd.py` : PK/PD utilities and ChEMBL API integration
  - `trial_sim.py` : Clinical trial simulation framework
  - `surge_propagation.py` : Neural surge propagation simulation (optional)
- `outputs/` : Generated simulation results and visualizations
- `requirements.txt` : Python dependencies

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd "Thanatos_NeuroSim 2"
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### Run Trial Simulation

```bash
python src/trial_sim.py
```

This will simulate clinical trials for psilocin and ketamine compounds, outputting:

- Effect sizes (Cohen's d)
- Statistical significance (p-values)
- Treatment vs. control comparisons

### Test PK/PD Functions

```bash
python src/pkpd.py
```

## Usage Examples

### Basic Compound Profile

```python
from src.pkpd import get_compound_profile, occupancy_time_from_profile
import numpy as np

# Get compound pharmacological profile
prof = get_compound_profile('psilocin')
print(f"Targets: {prof['targets']}")
print(f"PK parameters: {prof['pk']}")

# Simulate receptor occupancy over time
times = np.linspace(0, 24, 49)  # 24 hours
occupancy = occupancy_time_from_profile(prof, dose_mg=10.0, times_hr=times)
```

### Clinical Trial Simulation

```python
from src.trial_sim import run_trial

# Simulate a trial comparing compound vs placebo
results = run_trial('ketamine', dose=50.0, n_per_arm=50)
print(f"Effect size: {results['cohen_d']:.2f}")
print(f"P-value: {results['pval']:.2e}")
```

## Dependencies

- Python 3.x
- NumPy - numerical computing
- Pandas - data manipulation
- Matplotlib - plotting
- NetworkX - network analysis
- SciPy - scientific computing
- Requests - HTTP requests for ChEMBL API

## Architecture

The project follows a modular architecture:

1. **Data Layer**: ChEMBL API integration with fallback synthetic data
2. **Modeling Layer**: PK/PD models and neural simulation engines
3. **Analysis Layer**: Clinical trial simulation and statistical analysis
4. **Output Layer**: Results generation and visualization

## Contributing

Contributions are welcome! Please ensure your code follows the existing style and includes appropriate documentation.

## License

[Add your license information here]
