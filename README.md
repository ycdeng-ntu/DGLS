## Overview

The codebase provides:
- **Problem Generation**: Scripts to generate DCOPs with different network structures
- **Solver**: Anytime DGLS algorithm for solving DCOPs in a distributed manner
- **Benchmarks**: Standard benchmark problems for algorithm evaluation

## Project Structure

```
├── algo/                    # Algorithm implementations
│   └── anytime_gls.py      # Anytime Guided Local Search algorithm
├── core/                   # Core problem definitions
│   └── problem.py          # problem class and utilities
├── dcop/                   # DCOP framework
│   ├── agent.py           # Agent implementation
│   └── mailer.py          # Communication framework
├── entry/                  # Entry point scripts
│   ├── generate_*.py      # Problem generation scripts
│   └── main_gls_parallel.py # Main solver script
```

## Setup

### Prerequisites
- Python 3.7+
- Conda environment with PyTorch, NetworkX, NumPy

### Environment Setup
```bash
conda activate \[Your env\]
export PYTHONPATH=/path/to/dgls
```

## Problem Generation

### 1. Scale-Free Networks
Generate DCOPs with scale-free network topology using the Barabási-Albert model:

```bash
python entry/generate_scale_free_DCOPs.py \
    --num_variables 120 \
    --domain_size 10 \
    --m 2 \
    --min_cost 0 \
    --max_cost 100 \
    --num_problems 10 \
    --output_dir benchmarks/scale_free
```

**Parameters:**
- `--num_variables, -n`: Number of variables/agents
- `--domain_size, -d`: Domain size for each variable
- `--m`: Number of edges to attach from new node (Barabási-Albert parameter)
- `--min_cost`, `--max_cost`: Cost range for constraints
- `--num_problems`: Number of problem instances to generate
- `--output_dir, -o`: Output directory

### 2. Random DCOPs (Uniform Graphs)
Generate DCOPs with uniform random graphs (Erdős-Rényi model):

```bash
python entry/generate_random_DCOPs.py \
    --num_variables 120 \
    --domain_size 10 \
    --edge_probability 0.1 \
    --min_cost 0 \
    --max_cost 100 \
    --num_problems 10 \
    --output_dir benchmarks/random_sparse
```

**Parameters:**
- `--edge_probability, -p`: Edge probability for uniform graph

### 3. 2D Lattice DCOPs
Generate DCOPs on 2D grid topology:

```bash
python entry/generate_lattice_DCOPs.py \
    --lattice_size 10 \
    --domain_size 10 \
    --min_cost 0 \
    --max_cost 100 \
    --num_problems 10 \
    --output_dir benchmarks/lattice_2d
```

**Parameters:**
- `--lattice_size, -l`: Size of square lattice (creates lattice_size × lattice_size grid)

### 4. Graph Coloring Problems
Generate weighted graph coloring DCOPs:

```bash
python entry/generate_graph_coloring_DCOPs.py \
    --num_variables 120 \
    --domain_size 3 \
    --edge_probability 0.05 \
    --min_cost 1 \
    --max_cost 100 \
    --num_problems 10 \
    --output_dir benchmarks/graph_coloring
```

### 5. Meeting Scheduling Problems
Generate meeting scheduling DCOPs with travel time constraints:

```bash
python entry/generate_meeting_scheduling_DCOPs.py \
    --num_meetings 20 \
    --num_people 90 \
    --num_slots 20 \
    --meetings_per_person 2 \
    --min_travel_time 6 \
    --max_travel_time 10 \
    --num_problems 10 \
    --output_dir benchmarks/meeting_scheduling
```

**Parameters:**
- `--num_meetings, -m`: Number of meetings to schedule
- `--num_people, -p`: Number of people
- `--num_slots, -s`: Number of available time slots
- `--meetings_per_person`: How many meetings each person attends
- `--min_travel_time`, `--max_travel_time`: Travel time range between meetings

## Solving DCOPs

### Running the GLS Solver
Use the parallel GLS solver to solve generated problems:

```bash
python entry/main_gls_parallel.py \
    --problem_dir benchmarks/scale_free \
    --manner multiplicative \
    --scope column \
    --evaporate 0.5 \
    --attempts 10 \
    --max_rounds 1000
```

**Parameters:**
- `--problem_dir`: Directory containing DCOP JSON files
- `--manner`: Penalty application method (`additive` or `multiplicative`)
- `--scope`: Penalty scope (`cell`, `table`, `row`, or `column`)
- `--evaporate`: Evaporation rate for penalties (0.0-1.0)
- `--attempts`: Number of independent runs per problem
- `--max_rounds`: Maximum number of optimization rounds
- `--n_processes`: Number of parallel processes (default: CPU count)
- `--normalize_costs`: Normalize costs by number of constraints

### Recommended Parameters by Problem Type

**Standard Problems** (Random, Scale-free, Lattice):
```bash
--manner multiplicative --scope column --evaporate 0.5
```

**Graph Coloring and Meeting Scheduling**:
```bash
--manner multiplicative --scope column --evaporate 0.9
```

## Output Format

### Problem Files
Generated problems are saved as JSON files with the following structure:
```json
{
    "variables": {"1": 10, "2": 10, ...},  // Variable ID -> domain size
    "constraints": [
        {
            "scope": [1],           // Unary constraint
            "costs": [5, 3, 8, ...]
        },
        {
            "scope": [1, 2],        // Binary constraint
            "costs": [[1, 2], [3, 4], ...]
        }
    ],
    "meta_data": {              // Optional metadata
        "graph_type": "scale_free",
        "num_variables": 120,
        ...
    }
}
```

### Results
Solver results are saved in each benchmark directory:
- `record.json`: Experiment metadata and average costs
- `raw_data/`: Raw cost data in NumPy format
  - `*_costs.npy`: Final costs for each run
  - `*_anytime_costs.npy`: Anytime cost progression

## Standard Benchmarks

The repository includes standard benchmark suites:

1. **Random Sparse**: 120 agents, domain size 10, graph density 0.1
2. **Random Dense**: 120 agents, domain size 10, graph density 0.6
3. **Scale-free**: 120 agents, domain size 10, m=3
4. **2D Lattice**: 10×10 grid, domain size 10
5. **Graph Coloring**: 120 agents, 3 colors, graph density 0.05
6. **Meeting Scheduling**: 20 meetings, 90 people, 20 time slots

## Example Workflow

1. **Generate problems**:
```bash
# Generate scale-free DCOPs
python entry/generate_scale_free_DCOPs.py -n 50 -d 5 --m 2 --num_problems 5 -o my_problems/

# Generate graph coloring problems
python entry/generate_graph_coloring_DCOPs.py -n 30 -d 3 -p 0.1 --num_problems 5 -o my_coloring/
```

2. **Solve problems**:
```bash
# Solve scale-free problems
python entry/main_gls_parallel.py \
    --problem_dir my_problems/ \
    --manner multiplicative --scope column --evaporate 0.5 --attempts 5

# Solve graph coloring problems
python entry/main_gls_parallel.py \
    --problem_dir my_coloring/ \
    --manner multiplicative --scope column --evaporate 0.9 --attempts 5
```

3. **Analyze results**:
Results are automatically saved in `record.json` and `raw_data/` within each problem directory.
