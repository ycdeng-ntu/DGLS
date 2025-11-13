import json
import random
from collections import defaultdict
from copy import deepcopy
from typing import Dict, List

import networkx as nx
import torch
import numpy as np


class Constraints:
    def __init__(self):
        self.constraint_dict = defaultdict(dict)
        self.sz = 0
        self.binary_sz = 0
        self.adj = defaultdict(list)

    def shift(self):
        min_val = 0
        for var1, cost_dict in self.constraint_dict.items():
            for var2, costs in cost_dict.items():
                min_val = min(min_val, np.min(costs).item())

        if min_val < 0:
            for var1, cost_dict in self.constraint_dict.items():
                for var2, costs in cost_dict.items():
                    self.constraint_dict[var1][var2] = (np.array(costs) - min_val).tolist()

    def add_unary(self, var, costs: List[float]):
        if var not in self.constraint_dict[var]:
            self.constraint_dict[var][var] = costs
            self.sz += 1
        else:
            old_costs = self.constraint_dict[var][var]
            self.constraint_dict[var][var] = [old_costs[i] + costs[i] for i in range(len(costs))]

    def add_binary(self, var1, var2, costs: List[List[float]]):
        assert var1 != var2
        if var2 < var1:
            costs = torch.tensor(costs).transpose(1, 0).tolist()
            var1, var2 = var2, var1
        if var2 not in self.constraint_dict[var1]:
            self.constraint_dict[var1][var2] = costs
            self.sz += 1
            self.binary_sz += 1
            self.adj[var1].append(var2)
            self.adj[var2].append(var1)
        else:
            old_costs = self.constraint_dict[var1][var2]
            self.constraint_dict[var1][var2] = (torch.tensor(old_costs) + torch.tensor(costs)).tolist()

    def __getitem__(self, var_id):
        constraints = dict()
        if var_id in self.constraint_dict[var_id]:
            constraints[var_id] = self.constraint_dict[var_id][var_id]
        for var2 in self.adj[var_id]:
            if var2 in self.constraint_dict[var_id]:
                constraints[var2] = self.constraint_dict[var_id][var2]
            else:
                constraints[var2] = torch.tensor(self.constraint_dict[var2][var_id]).transpose(1, 0).tolist()
        return constraints


class WCSP:
    def __init__(self, variables: List[int], domains: Dict[int, int], constraints):
        self.variables = variables
        self.domains = domains
        self.meta_data = None
        self.constraints = constraints

    def dump(self, filename):
        data = {'variables': {x: self.domains[x] for x in self.variables}}
        constraints = list()
        for var1, cost_dict in self.constraints.constraint_dict.items():
            for var2, costs in cost_dict.items():
                if var1 == var2:
                    constraints.append({'scope': [var1], 'costs': costs})
                else:
                    constraints.append({'scope': [var1, var2], 'costs': costs})
        data['constraints'] = constraints
        if self.meta_data:
            data['meta_data'] = self.meta_data

        with open(filename, 'w') as f:
            json.dump(data, f, indent=4)

    @classmethod
    def load(cls, filename):
        with open(filename, 'r') as f:
            data = json.load(f)
        domains = {int(x): d for x, d in data['variables'].items()}
        variables = sorted(domains.keys())
        constraints = Constraints()
        for constraint in data['constraints']:
            scope = constraint['scope']
            costs = constraint['costs']
            if len(scope) == 1:
                constraints.add_unary(scope[0], costs)
            else:
                constraints.add_binary(scope[0], scope[1], costs)
        wcsp = cls(variables, domains, constraints)
        if 'meta_data' in data:
            wcsp.meta_data = data['meta_data']
        return wcsp

    def condition_on(self, partial_assignment: Dict[int, int]):
        constraints = Constraints()
        instantiated_cost = 0
        variables = [x for x in self.variables if x not in partial_assignment]
        domains = {x: self.domains[x] for x in variables}
        for var1, cost_dict in self.constraints.constraint_dict.items():
            for var2, costs in cost_dict.items():
                if var1 == var2:
                    if var1 in partial_assignment:
                        instantiated_cost += costs[partial_assignment[var1]]
                    else:
                        constraints.add_unary(var1, costs)
                else:
                    if var1 in partial_assignment and var2 in partial_assignment:
                        i, j = partial_assignment[var1], partial_assignment[var2]
                        instantiated_cost += costs[i][j]
                    elif var1 in partial_assignment and var2 not in partial_assignment:
                        i = partial_assignment[var1]
                        constraints.add_unary(var2, costs[i])
                    elif var1 not in partial_assignment and var2 in partial_assignment:
                        j = partial_assignment[var2]
                        constraints.add_unary(var1, [costs[i][j] for i in range(domains[var1])])
                    else:
                        constraints.add_binary(var1, var2, costs)
        if variables:
            wcsp = WCSP(variables, domains, constraints)
            return wcsp, instantiated_cost
        return None, instantiated_cost

    def build_tree(self, root=None, heuristic='max_deg'):
        tree = dict()
        adj = deepcopy(self.constraints.adj)
        if not root:
            if heuristic == 'max_deg':
                root = max(self.variables, key=lambda x: (len(adj[x]), x))
            else:
                root = random.choice(self.variables)
        visited = set()

        def dfs(node, level):
            visited.add(node)
            tree[node] = level
            if heuristic == 'max_deg':
                neighbors = sorted(adj[node], key=lambda x: (len(adj[x]), x), reverse=True)
            else:
                neighbors = sorted(adj[node], key=lambda x: random.random())
            for neighbor in neighbors:
                if neighbor not in visited:
                    dfs(neighbor, level + 1)

        dfs(root, 0)
        assert len(tree) == len(self.variables)
        return tree

    def dpop(self, induced_width_lim=8, device='cpu', root=None):
        tree = self.build_tree(root=root)
        adj = deepcopy(self.constraints.adj)

        messages = defaultdict(list)
        local_tensors = dict()
        reversed_index = defaultdict(list)
        for var, depth in tree.items():
            reversed_index[depth].append(var)

        # UTIL phase: bottom-up message passing
        for depth in reversed(sorted(reversed_index.keys())):
            for var in reversed_index[depth]:
                local_factors = []
                parent = None

                if var in self.constraints.constraint_dict.get(var, {}):
                    local_factors.append(
                        torch.tensor(self.constraints.constraint_dict[var][var],
                                     dtype=torch.float64, device=device).rename(f'v{var}'))

                # Process neighbors and identify parent
                for var2 in adj[var]:
                    if tree[var2] > depth:
                        continue
                    if tree[var2] == depth - 1:
                        parent = var2

                    # Add binary constraints
                    if var < var2:
                        costs = self.constraints.constraint_dict[var][var2]
                        local_factors.append(
                            torch.tensor(costs, dtype=torch.float64, device=device).rename(f'v{var}', f'v{var2}'))
                    else:
                        costs = self.constraints.constraint_dict[var2][var]
                        local_factors.append(
                            torch.tensor(costs, dtype=torch.float64, device=device).rename(f'v{var2}', f'v{var}'))

                # Combine with incoming messages
                all_factors = local_factors + messages[var]

                # Get all dimensions
                all_dim = set()
                for f in all_factors:
                    all_dim.update(f.names)

                # Check induced width limit
                if len(all_dim) > induced_width_lim:
                    return None

                all_dim = sorted(all_dim, key=lambda x: int(x[1:]))

                # Align and sum factors
                aligned_factors = [f.align_to(*all_dim) for f in all_factors]
                summed_tensor = sum(aligned_factors)
                local_tensors[var] = summed_tensor

                # Eliminate current variable and send message to parent
                new_tensor, _ = torch.min(summed_tensor, dim=f'v{var}')
                if parent:
                    messages[parent].append(new_tensor)

        # VALUE phase: top-down assignment
        assignment = dict()
        for depth in sorted(reversed_index.keys()):
            for var in reversed_index[depth]:
                tensor = local_tensors[var]

                for dim_name in tensor.names:
                    if dim_name != f'v{var}':
                        var_num = int(dim_name[1:])
                        if var_num in assignment:
                            tensor = tensor.select(dim_name, assignment[var_num])

                # Find best assignment for current variable
                idx = tensor.rename(None).argmin().item()
                assignment[var] = idx

        return assignment

    def bucket_elimination(self, induced_width_lim=8, device='cpu') -> int:
        flatten_constraints = []
        for var1, cost_dict in self.constraints.constraint_dict.items():
            for var2, costs in cost_dict.items():
                if var1 == var2:
                    flatten_constraints.append((var1, costs))
                else:
                    flatten_constraints.append((var1, var2, costs))

        # Build initial factor scopes from constraints.
        factor_scopes = []
        ordering = []
        for constraint in flatten_constraints:
            if len(constraint) == 3:  # Binary constraint
                i, j, _ = constraint
                factor_scopes.append({f'v{i}', f'v{j}'})
            elif len(constraint) == 2:  # Unary constraint
                i, _ = constraint
                factor_scopes.append({f'v{i}'})

        # Represent remaining variables as their names.
        remaining_vars = {f'v{x}' for x in self.variables}
        while remaining_vars:
            best_var = None
            best_width = float('inf')
            best_scope_union = set()
            # Select a variable whose elimination would yield the smallest bucket.
            for var in remaining_vars:
                union_scope = set()
                for scope in factor_scopes:
                    if var in scope:
                        union_scope |= scope
                if len(union_scope) < best_width:
                    best_width = len(union_scope)
                    best_scope_union = union_scope
                    best_var = var
            assert best_var
            ordering.append(best_var)
            # If the union (bucket) is too large, abort the elimination.
            if len(best_scope_union) > induced_width_lim + 1:
                return float('inf')
            # Update the factor scopes:
            # Remove all factors that mention the chosen variable and add a new factor for its elimination.
            new_scope = best_scope_union - {best_var}
            factor_scopes = [scope for scope in factor_scopes if best_var not in scope]
            if new_scope:
                factor_scopes.append(new_scope)
            remaining_vars.remove(best_var)

        # Initialize active factors from constraints
        active_factors = []
        for constraint in flatten_constraints:
            if len(constraint) == 3:  # Binary constraint
                i, j, cost_table = constraint
                tensor = torch.tensor(cost_table, dtype=torch.float64, device=device).rename('v' + str(i), 'v' + str(j))
                active_factors.append(tensor)
            elif len(constraint) == 2:  # Unary constraint
                i, cost_table = constraint
                tensor = torch.tensor(cost_table, dtype=torch.float64, device=device).rename('v' + str(i))
                active_factors.append(tensor)

        for var_name in ordering:
            collected_factors = [f for f in active_factors if var_name in f.names]
            if collected_factors:
                # Get all unique dimension names and sort them
                all_dims = set()
                for f in collected_factors:
                    all_dims.update(f.names)
                sorted_dims = sorted(all_dims, key=lambda x: int(x[1:]))  # Sort by variable number
                assert len(sorted_dims) <= induced_width_lim + 1

                # Align all factors to the sorted dimension order
                # PyTorch will automatically add new axis if a dimension is missing
                aligned_factors = [f.align_to(*sorted_dims) for f in collected_factors]

                # Sum the aligned factors
                summed_tensor = sum(aligned_factors)

                # Eliminate the variable
                new_tensor, _ = torch.min(summed_tensor, dim=var_name)

                # Update active factors
                active_factors = [f for f in active_factors if var_name not in f.names]
                active_factors.append(new_tensor)

        # Return the optimal cost
        assert all(x.numel() == 1 for x in active_factors)  # All dims should be eliminated
        return sum(x.cpu().item() for x in active_factors) if active_factors else 0

    def get_optimal_costs(self, variable, induced_width_lim=8, device='cpu'):
        assert variable in self.variables
        costs = []
        for value in range(self.domains[variable]):
            wcsp, cost = self.condition_on({variable: value})
            for sub_wcsp in wcsp.decompose():
                cost += sub_wcsp.bucket_elimination(induced_width_lim, device)
            costs.append(cost)
        return costs

    def decompose(self):
        adj = deepcopy(self.constraints.adj)
        partitions = []
        remaining = set(self.variables)

        def dfs(var):
            if var not in remaining:
                return
            remaining.remove(var)
            partitions[-1].append(var)
            for var_2 in adj[var]:
                dfs(var_2)

        while remaining:
            partitions.append([])
            dfs(next(iter(remaining)))

        wcsps = []
        for variables in partitions:
            variables = sorted(variables)
            domains = {v: self.domains[v] for v in variables}
            constraints = Constraints()
            for var in variables:
                for var2, costs in self.constraints.constraint_dict[var].items():
                    if var == var2:
                        constraints.add_unary(var, costs)
                    else:
                        assert var2 in variables
                        constraints.add_binary(var, var2, costs)
            wcsps.append(WCSP(variables, domains, constraints))
        return wcsps

    @classmethod
    def random_instance(cls, num_variables, domain_size, min_cost=1, max_cost=100, graph_type='scale_free',
                        graph_arguments=None, graph_coloring=False):
        if num_variables < 2:
            raise ValueError("num_variables must be at least 2 to avoid isolated variables")
        if min_cost < 0:
            raise ValueError("min_cost must be non-negative")

        # Generate constraint graph
        if graph_type == 'scale_free':
            m = graph_arguments['m']
            G = nx.barabasi_albert_graph(num_variables, m)
        elif graph_type == 'small_world':
            k = graph_arguments['k']
            p = graph_arguments['p']
            G = nx.watts_strogatz_graph(num_variables, k, p)
        elif graph_type == 'uniform':
            p = graph_arguments['p']
            G = nx.erdos_renyi_graph(num_variables, p)
        elif graph_type == 'lattice':
            # Get lattice size from graph_arguments
            lattice_size = graph_arguments['lattice_size']
            
            # Override num_variables to match the square lattice
            num_variables = lattice_size ** 2
            
            # Create 2D grid graph
            G = nx.grid_2d_graph(lattice_size, lattice_size)
        else:
            raise ValueError(f"Unknown graph type: {graph_type}")

        variables = list(range(1, num_variables + 1))
        domains = {var: domain_size for var in variables}

        # Ensure no isolated component
        connected_components = list(nx.connected_components(G))
        for i in range(1, len(connected_components)):
            G.add_edge(random.choice(list(connected_components[i])), random.choice(list(connected_components[i - 1])))
        assert len(list(nx.connected_components(G))) == 1

        # Relabel nodes to 1-based
        if graph_type == 'lattice':
            # For lattice, nodes are tuples (i, j), convert to 1-based integers
            mapping = {}
            node_id = 1
            for node in sorted(G.nodes):
                mapping[node] = node_id
                node_id += 1
            G = nx.relabel_nodes(G, mapping)
        else:
            # For other graph types, nodes are already integers
            mapping = {n: n + 1 for n in G.nodes}
            G = nx.relabel_nodes(G, mapping)

        # Collect unique edges
        edges = set()
        for u, v in G.edges():
            edges.add((min(u, v), max(u, v)))

        # Generate constraints
        constraints = Constraints()
        for u, v in edges:
            if not graph_coloring:
                f = [[random.randint(min_cost, max_cost) for _ in range(domain_size)] for _ in range(domain_size)]
            else:
                f = [[0.0001 * random.random() if i != j else random.randint(min_cost, max_cost) for j in range(domain_size)]
                     for i in range(domain_size)]
            constraints.add_binary(u, v, f)

        return cls(variables, domains, constraints)
    
    @classmethod
    def random_ising_model(cls, lattice_size, min_interaction_strength, max_interaction_strength, min_field_strength, max_field_strength):
        """
        Generate a random Ising model on a 2D lattice.
        
        Args:
            lattice_size: Size of the square lattice (lattice_size x lattice_size)
            min_interaction_strength: Minimum interaction strength J between neighboring spins
            max_interaction_strength: Maximum interaction strength J between neighboring spins
            min_field_strength: Minimum external field strength h
            max_field_strength: Maximum external field strength h
            
        Returns:
            WCSP instance representing the Ising model
        """
        if lattice_size < 1:
            raise ValueError("lattice_size must be at least 1")
            
        # Create variables for each lattice site
        # Variable IDs are assigned as: row * lattice_size + col + 1 (1-based indexing)
        variables = []
        for i in range(lattice_size):
            for j in range(lattice_size):
                var_id = i * lattice_size + j + 1
                variables.append(var_id)
        
        # All variables have binary domain {0, 1} representing spins {-1, +1}
        domains = {var: 2 for var in variables}
        
        constraints = Constraints()
        
        # Add binary constraints for neighboring pairs (interaction terms)
        for i in range(lattice_size):
            for j in range(lattice_size):
                current_var = i * lattice_size + j + 1
                
                # Add horizontal neighbor constraint (right neighbor)
                if j < lattice_size - 1:
                    right_var = i * lattice_size + (j + 1) + 1
                    # Random interaction strength
                    J = random.uniform(min_interaction_strength, max_interaction_strength)
                    
                    # Ising interaction energy: -J * s_i * s_j
                    # For binary variables {0,1} representing spins {-1,+1}:
                    # cost[0][0] = -J * (-1) * (-1) = -J  (both spins down)
                    # cost[0][1] = -J * (-1) * (+1) = +J  (opposite spins)
                    # cost[1][0] = -J * (+1) * (-1) = +J  (opposite spins)  
                    # cost[1][1] = -J * (+1) * (+1) = -J  (both spins up)
                    interaction_costs = [[-J, J], [J, -J]]
                    constraints.add_binary(current_var, right_var, interaction_costs)
                
                # Add vertical neighbor constraint (down neighbor)
                if i < lattice_size - 1:
                    down_var = (i + 1) * lattice_size + j + 1
                    # Random interaction strength
                    J = random.uniform(min_interaction_strength, max_interaction_strength)
                    
                    # Same interaction cost structure
                    interaction_costs = [[-J, J], [J, -J]]
                    constraints.add_binary(current_var, down_var, interaction_costs)
        
        # Add unary constraints for external field terms
        for var in variables:
            # Random field strength
            h = random.uniform(min_field_strength, max_field_strength)
            
            # External field energy: -h * s_i
            # For binary variable {0,1} representing spin {-1,+1}:
            # cost[0] = -h * (-1) = +h  (spin down)
            # cost[1] = -h * (+1) = -h  (spin up)
            field_costs = [h, -h]
            constraints.add_unary(var, field_costs)
        constraints.shift()  # Shift costs to ensure non-negative costs
        return cls(variables, domains, constraints)

    @classmethod
    def random_meeting_scheduling(cls, num_meetings, num_peoples, num_meetings_per_person, num_slots,
                                  min_travel_time=6, max_travel_time=10, min_preference=0.001, max_preference=0.01):
        while True:
            meeting_to_people = dict()
            constraints = Constraints()
            for i in range(1, 1 + num_peoples):
                for m in random.sample(range(1, 1 + num_meetings), num_meetings_per_person):
                    if m not in meeting_to_people:
                        meeting_to_people[m] = set()
                    meeting_to_people[m].add(i)

            empty_meeting_present = False        
            for meeting_id in range(1, num_meetings + 1):
                people_for_meeting = meeting_to_people[meeting_id]
                if len(people_for_meeting) == 0:
                    empty_meeting_present = True
                    break
                costs = []
                for _ in range(num_slots):
                    c = 0
                    for _ in range(len(people_for_meeting)):
                        c += random.uniform(min_preference, max_preference)
                    costs.append(c)
                constraints.add_unary(meeting_id, costs)
            if empty_meeting_present:
                continue
            for meeting_i in range(1, num_meetings + 1):
                for meeting_j in range(meeting_i + 1, num_meetings + 1):
                    common = meeting_to_people[meeting_i].intersection(meeting_to_people[meeting_j])
                    if not common:
                        continue
                    travel_time = random.randint(min_travel_time, max_travel_time)
                    costs = []
                    for slot_i in range(num_slots):
                        costs.append([])
                        for slot_j in range(num_slots):
                            if abs(slot_i - slot_j) <= travel_time:
                                costs[-1].append(len(common))
                            else:
                                costs[-1].append(0)
                    constraints.add_binary(meeting_i, meeting_j, costs)
            variables = list(range(1, 1 + num_meetings))
            domains = {x: num_slots for x in variables}
            wcsp = cls(variables, domains, constraints)
            if len(wcsp.decompose()) == 1:
                return wcsp