import argparse
import numpy as np
import os
from pathlib import Path
import json
import random
from multiprocessing import Pool, cpu_count
from functools import partial

from core.problem import WCSP
from algo.anytime_gls import AnytimeGLS, aggregate_results
from dcop.mailer import Mailer, create_mailer

def parse_args():
    parser = argparse.ArgumentParser(description="Run GLS on WCSP problems with parallel support.")
    parser.add_argument('--max_rounds', type=int, default=1000, help='Maximum number of rounds.')
    parser.add_argument('--manner', type=str, default='additive', choices=['additive', 'multiplicative'], 
                        help='How to apply penalties (additive or multiplicative).')
    parser.add_argument('--scope', type=str, default='cell', choices=['cell', 'table', 'row', 'column'],
                        help='Penalty scope (cell, table, row, column).')
    parser.add_argument('--evaporate', type=float, default=0.995, help='Evaporation rate for penalties.')
    parser.add_argument('--problem_dir', type=str, required=True, help='Path to WCSP files.')
    parser.add_argument('--experiment_name', type=str, default=None, help='Experiment name.')
    parser.add_argument('--attempts', type=int, default=1, help='Number of attempts to run the experiment.')
    parser.add_argument('--n_processes', type=int, default=None, help='Number of parallel processes (default: CPU count).')
    parser.add_argument('--normalize_costs', action='store_true', help='Normalize costs by number of constraints (default: use raw costs).')
    return parser.parse_args()

def run_single_simulation(args_tuple):
    """Run a single simulation for a given problem file and attempt."""
    wcsp_path, attempt, max_rounds, manner, scope, evaporate = args_tuple
    
    # Load problem to get constraint count
    num_constraints = WCSP.load(wcsp_path).constraints.sz
    
    # Create mailer and run simulation
    mailer = create_mailer(wcsp_path, AnytimeGLS, args=dict(
        max_rounds=max_rounds, 
        manner=manner, 
        scope=scope, 
        evaporate=evaporate
    ))
    mailer.simulate()
    
    # Get results
    costs, _ = aggregate_results(mailer.agents.values())
    
    return {
        'costs': costs,
        'num_constraints': num_constraints,
        'file': wcsp_path.name,
        'attempt': attempt
    }

def main(args):
    experiment_records = dict()
    record_path = f'{args.problem_dir}/record.json'
    if os.path.exists(record_path):
        with open(record_path, 'r') as f:
            experiment_records = json.load(f)
    if args.experiment_name is None:
        norm_suffix = '_norm' if args.normalize_costs else '_raw'
        args.experiment_name = f'gls_manner{args.manner}_scope{args.scope}_evap{args.evaporate}_max_rounds{args.max_rounds}{norm_suffix}'
    experiment_records[args.experiment_name] = {
        'max_rounds': args.max_rounds,
        'manner': args.manner,
        'scope': args.scope,
        'evaporate': args.evaporate,
        'attempts': args.attempts,
        'normalize_costs': args.normalize_costs
    }

    raw_data_dir = f'{args.problem_dir}/raw_data'
    os.makedirs(raw_data_dir, exist_ok=True)

    # Collect all problem files
    problem_files = []
    for file in os.listdir(args.problem_dir):
        if file.endswith('.json') and not file.startswith('record'):
            problem_files.append(Path(args.problem_dir) / file)
    
    # Create argument tuples for all simulations
    simulation_args = []
    for wcsp_path in problem_files:
        for attempt in range(args.attempts):
            simulation_args.append((wcsp_path, attempt, args.max_rounds, args.manner, args.scope, args.evaporate))
    
    # Determine number of processes
    n_processes = args.n_processes if args.n_processes is not None else cpu_count()
    print(f'Running {len(simulation_args)} simulations using {n_processes} processes')
    
    # Run simulations in parallel
    with Pool(processes=n_processes) as pool:
        results = pool.map(run_single_simulation, simulation_args)
    
    # Process results
    costs = []
    sz = []
    
    for result in results:
        print(f'Completed {result["file"]} attempt {result["attempt"] + 1}')
        costs.append(result['costs'])
        sz.append(result['num_constraints'])
    
    # Apply normalization if requested
    costs = np.array(costs)
    if args.normalize_costs:
        costs = costs / np.array(sz).reshape(-1, 1)  # Normalize costs by number of constraints
    
    # Compute statistics
    avg_costs = np.mean(costs, axis=0).tolist()
    anytime_costs = np.minimum.accumulate(costs, axis=1)
    avg_anytime_costs = np.mean(anytime_costs, axis=0).tolist()
    experiment_records[args.experiment_name]['avg_costs'] = avg_costs
    experiment_records[args.experiment_name]['avg_anytime_costs'] = avg_anytime_costs
    
    # Save results
    with open(record_path, 'w') as f:
        json.dump(experiment_records, f, indent=4)
    np.save(f'{raw_data_dir}/{args.experiment_name}_costs.npy', costs)
    np.save(f'{raw_data_dir}/{args.experiment_name}_anytime_costs.npy', anytime_costs)

if __name__ == '__main__':
    args = parse_args()
    main(args)
