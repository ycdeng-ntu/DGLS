#!/usr/bin/env python3
"""
Simple CLI wrapper for generating meeting scheduling DCOPs.
"""

import argparse
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.problem import WCSP


def main():
    parser = argparse.ArgumentParser(description='Generate meeting scheduling DCOPs')
    
    parser.add_argument('--num_meetings', '-m', type=int, required=True,
                       help='Number of meetings')
    parser.add_argument('--num_people', '-p', type=int, required=True,
                       help='Number of people')
    parser.add_argument('--num_slots', '-s', type=int, required=True,
                       help='Number of time slots')
    parser.add_argument('--num_problems', type=int, default=1,
                       help='Number of problems to generate (default: 1)')
    parser.add_argument('--meetings_per_person', type=int, default=2,
                       help='Number of meetings per person (default: 2)')
    parser.add_argument('--min_travel_time', type=int, default=6,
                       help='Minimum travel time between meetings (default: 6)')
    parser.add_argument('--max_travel_time', type=int, default=10,
                       help='Maximum travel time between meetings (default: 10)')
    parser.add_argument('--output_dir', '-o', type=str, default='.',
                       help='Output directory (default: current directory)')
    
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    for i in range(args.num_problems):
        # Generate meeting scheduling DCOP
        wcsp = WCSP.random_meeting_scheduling(
            num_meetings=args.num_meetings,
            num_peoples=args.num_people,
            num_meetings_per_person=args.meetings_per_person,
            num_slots=args.num_slots,
            min_travel_time=args.min_travel_time,
            max_travel_time=args.max_travel_time
        )
        
        # Save to file
        output_file = os.path.join(args.output_dir, f"{i+1:03d}.json")
        wcsp.dump(output_file)
        print(f"Generated meeting scheduling DCOP {i+1} saved to {output_file}")


if __name__ == '__main__':
    main()
