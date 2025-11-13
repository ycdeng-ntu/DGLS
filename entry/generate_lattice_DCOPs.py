#!/usr/bin/env python3
"""
Simple CLI wrapper for generating 2D lattice DCOPs.
"""

import argparse
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.problem import WCSP


def main():
    parser = argparse.ArgumentParser(description='Generate 2D lattice DCOPs')
    
    parser.add_argument('--lattice_size', '-l', type=int, required=True,
                       help='Size of square lattice (lattice_size x lattice_size)')
    parser.add_argument('--domain_size', '-d', type=int, required=True,
                       help='Domain size for each variable')
    parser.add_argument('--num_problems', type=int, default=1,
                       help='Number of problems to generate (default: 1)')
    parser.add_argument('--min_cost', type=int, default=0,
                       help='Minimum constraint cost (default: 0)')
    parser.add_argument('--max_cost', type=int, default=100,
                       help='Maximum constraint cost (default: 100)')
    parser.add_argument('--output_dir', '-o', type=str, default='.',
                       help='Output directory (default: current directory)')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    for i in range(args.num_problems):
        # Generate 2D lattice DCOP
        wcsp = WCSP.random_instance(
            num_variables=args.lattice_size * args.lattice_size,  # Will be overridden by lattice
            domain_size=args.domain_size,
            min_cost=args.min_cost,
            max_cost=args.max_cost,
            graph_type='lattice',
            graph_arguments={'lattice_size': args.lattice_size}
        )
        
        # Save to file
        output_file = os.path.join(args.output_dir, f"{i+1:03d}.json")
        wcsp.dump(output_file)
        print(f"Generated 2D lattice DCOP {i+1} saved to {output_file}")


if __name__ == '__main__':
    main()
