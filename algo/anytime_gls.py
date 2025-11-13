from dcop.agent import Agent, AnytimeAgent
import numpy as np
import random

print("Initializing AnytimeGLS agent...")

class AnytimeGLS(Agent):
    """
    Anytime version of Guided Local Search (GLS) Agent for Distributed Constraint Optimization Problems (DCOPs).
    
    This implementation wraps the original GLS algorithm with anytime capabilities,
    allowing it to maintain and report the best solution found so far at any point during execution.
    
    The algorithm operates in the same three phases as regular GLS:
    1. VALUE: Agents exchange current values and compute best responses
    2. GAIN: Agents exchange potential gains and detect quasi-local minima
    3. INCREMENT: Penalty updates are applied to escape local optima
    
    Additionally, it integrates with the AnytimeAgent framework to track the best solution found.
    """
    
    def __init__(self, iD: int, domain_size: int, constraints, max_rounds: int, 
                 manner: str = 'additive', scope: str = 'cell', evaporate: float = 0.995):
        """
        Initialize the Anytime GLS agent.
        
        Args:
            iD: Unique agent identifier
            domain_size: Number of possible values this agent can take
            constraints: Dictionary mapping neighbor_id -> cost_matrix
            max_rounds: Maximum number of search rounds before termination
            manner: How to apply penalties ('additive' or 'multiplicative')
            scope: Penalty scope ('cell', 'table', 'row', 'column')
            evaporate: Evaporation rate for penalties (0 < evaporate < 1)
        """
        super().__init__(iD, domain_size, constraints)
        
        # Algorithm control parameters
        self.max_rounds = max_rounds
        self.rounds = 0
        
        # GLS-specific parameters
        self.manner = manner      # How penalties modify costs
        self.scope = scope        # Granularity of penalty application
        self.evaporate = evaporate  # Penalty decay rate
        
        # Current potential improvement if agent changes value
        self.gain = 0
        
        # Penalty matrices: modifier[neighbor_id][my_value, neighbor_value] = penalty
        # These track accumulated penalties for constraint violations
        self.modifier = dict()
        for a_j in self.neighbors:
            domain_size_j = len(self.constraints[a_j][0])  # Neighbor's domain size
            self.modifier[a_j] = np.zeros((domain_size, domain_size_j))

        if self.id in self.constraints:
            self.modifier[self.id] = np.zeros((domain_size,))

        # Pre-compute cost ranges for each constraint (used in penalty probability)
        # Higher cost constraints are more likely to be penalized
        self.cost_ranges = dict()
        for a_j in self.neighbors:
            matrix = self.constraints[a_j]
            max_cost = np.max(matrix).item()
            min_cost = np.min(matrix).item()
            self.cost_ranges[a_j] = (min_cost, max_cost)
        
        if self.id in self.constraints:
            self.cost_ranges[self.id] = (min(self.constraints[self.id]), max(self.constraints[self.id]))

        # Agent state variables
        self.val = -1                    # Current value assignment
        self.proposed_val = -1           # Best value found in current round
        self.local_view = dict()         # Last known values of neighbors
        self.phase = 'VALUE'             # Current phase in the three-phase protocol
        
        # Set of constraints to increment penalties for (determined in quasi-local minimum)
        self.increment_constraints = set()
        
        # Anytime agent integration
        self.anytime_agent = AnytimeAgent(iD, self, is_root=(iD == 1))  # Agent with id 1 is root
        self.started = False

    def on_start(self):
        """
        Initialize the agent when the algorithm starts.
        First initialize the anytime agent, then start GLS when ready.
        """
        self.anytime_agent.on_start()

    def eff_cost(self, val):
        """
        Calculate the effective cost for a given value assignment.
        Effective cost = base constraint cost + penalty modifications.
        
        Args:
            val: The value to evaluate
            
        Returns:
            Total effective cost considering both original constraints and accumulated penalties
        """
        cost = 0
        for a_j in self.neighbors:
            # Base cost from original constraint
            base_cost = self.constraints[a_j][val][self.local_view[a_j]]
            # Accumulated penalty for this value combination
            penalty = self.modifier[a_j][val, self.local_view[a_j]]
            
            # Apply penalty according to specified manner
            if self.manner == 'additive':
                # Simple addition: cost = base + penalty
                cost += base_cost + penalty
            elif self.manner == 'multiplicative':
                # Multiplicative scaling: cost = base * (1 + penalty)
                cost += base_cost * (1 + penalty)

        if self.id in self.constraints:
            base_cost = self.constraints[self.id][val]
            penalty = self.modifier[self.id][val]
            if self.manner == 'additive':
                cost += base_cost + penalty
            elif self.manner == 'multiplicative':
                cost += base_cost * (1 + penalty)
        return cost.item()
    
    def handle_value_phase(self, messages):
        """
        Phase 1: VALUE phase processing.
        
        - Receive values from all neighbors
        - Update local view of neighbor assignments
        - Compute best response and potential gain
        - Broadcast gain to neighbors
        """
        assert self.phase == 'VALUE'
        
        # Clear previous local view and update with received values
        self.local_view.clear()
        for a_j, message in messages:
            typ, val = message
            assert typ == 'VALUE', f"Expected VALUE message, got {typ}"
            self.local_view[a_j] = val
        
        # Evaluate all possible values using effective cost (including penalties)
        costs = [self.eff_cost(val) for val in range(self.domain_size)]
        
        # Find the best value (minimum cost)
        self.proposed_val = np.argmin(costs).item()
        
        # Calculate potential gain from switching to best value
        # Gain = current_cost - best_cost (always >= 0 for rational agents)
        self.gain = costs[self.val] - costs[self.proposed_val]
        assert self.gain >= 0, f'Invalid gain: {self.gain} (current: {costs[self.val]}, best: {costs[self.proposed_val]})'
        
        # Broadcast gain to neighbors for quasi-local minimum detection
        self.broadcast_message(('GAIN', self.gain))
        self.phase = 'GAIN'

        # Calculate local cost for anytime logging
        local_cost = 0 if self.id not in self.constraints else self.constraints[self.id][self.val]
        for a_j, val_j in self.local_view.items():
            if self.id < a_j:
                local_cost += self.constraints[a_j][self.val][val_j]
        self.anytime_agent.log_value(self.val, local_cost)

    def handle_gain_phase(self, messages):
        """
        Phase 2: GAIN phase processing.
        
        - Collect gains from all agents
        - Detect quasi-local minimum (QLM): state where no agent can improve significantly
        - If not QLM: agent with highest gain updates its value
        - If QLM: select constraints for penalty increment based on cost
        """
        assert self.phase == 'GAIN'
        
        # Collect all gains (including own) with agent IDs
        # Use negative gain for sorting (highest gain first)
        gain_view = [(-self.gain, self.id)]
        for a_j, message in messages:
            typ, gain = message
            assert typ == 'GAIN', f"Expected GAIN message, got {typ}"
            gain_view.append((-gain, a_j))
        
        # Sort by gain (descending) then by agent ID (for tie-breaking)
        gain_view.sort()
        
        # Quasi-local minimum detection: highest gain is approximately zero
        # This means no agent can improve significantly
        qlm = -gain_view[0][0] < 1e-6  # Threshold for numerical stability
        
        self.increment_constraints.clear()
        
        if not qlm:
            # Normal case: agent with highest gain updates its value
            if gain_view[0][1] == self.id:
                # This agent has the highest gain, so update value
                self.val = self.proposed_val
        else:
            # Quasi-local minimum: select constraints to penalize
            # Higher cost constraints are more likely to be selected
            for a_j in self.neighbors:
                # Current cost on this constraint
                cost = self.constraints[a_j][self.val][self.local_view[a_j]]
                min_cost, max_cost = self.cost_ranges[a_j]
                
                # Probability of penalizing is proportional to normalized cost
                # Higher costs have higher probability of being penalized
                if max_cost > min_cost:  # Avoid division by zero
                    prob = (cost - min_cost) / (max_cost - min_cost)
                    if random.random() < prob:
                        self.increment_constraints.add(a_j)
                        # Inform neighbor about penalty increment
                        self.post_message(a_j, ('INCREMENT', self.val))
            if self.id in self.constraints:
                cost = self.constraints[self.id][self.val]
                min_cost, max_cost = self.cost_ranges[self.id]
                if max_cost > min_cost:
                    prob = (cost - min_cost) / (max_cost - min_cost)
                    if random.random() < prob:
                        self.increment_constraints.add(self.id)
        
        self.phase = 'INCREMENT'

    def handle_increment_phase(self, messages):
        """
        Phase 3: INCREMENT phase processing.
        
        - Receive increment notifications from neighbors
        - Apply penalty increments to selected constraints
        - Apply evaporation to all penalties
        - Broadcast updated value for next round
        
        Penalty update maintains symmetry: if agent i penalizes constraint with j,
        agent j also records the same penalty.
        """
        assert self.phase == 'INCREMENT'

        increment_from_neighbors = set()
        increment_from_self = set(self.increment_constraints)
        
        # Process increment messages from neighbors
        # These indicate which constraints the neighbors want to penalize
        for sender, message in messages:
            typ, val = message
            assert typ == 'INCREMENT', f"Expected INCREMENT message, got {typ}"
            # Verify consistency: the value should match our local view
            assert val == self.local_view[sender], f"Inconsistent value: expected {self.local_view[sender]}, got {val}"
            self.increment_constraints.add(sender)
            increment_from_neighbors.add(sender)
        
        # Update penalty modifiers based on scope
        # Strategy: Always apply evaporation first, then add penalty increments
        for a_j in self.neighbors:
            # Apply evaporation to all penalties (simulates decay over time)
            self.modifier[a_j] *= self.evaporate
            
            # Add penalty increment if this constraint was selected
            if a_j in self.increment_constraints:
                if self.scope == 'cell':
                    # Cell scope: penalize only the specific value combination
                    self.modifier[a_j][self.val, self.local_view[a_j]] += 1
                elif self.scope == 'table':
                    # Table scope: penalize entire constraint table
                    self.modifier[a_j] += 1
                elif self.scope == 'row':
                    if a_j in increment_from_self:
                        self.modifier[a_j][self.val, :] += 1
                    if a_j in increment_from_neighbors:
                        self.modifier[a_j][:, self.local_view[a_j]] += 1
                    if a_j in increment_from_self and a_j in increment_from_neighbors:
                        self.modifier[a_j][self.val, self.local_view[a_j]] -= 1 # Avoid double counting
                elif self.scope == 'column':
                    if a_j in increment_from_self:
                        self.modifier[a_j][:, self.local_view[a_j]] += 1
                    if a_j in increment_from_neighbors:
                        self.modifier[a_j][self.val, :] += 1
                    if a_j in increment_from_self and a_j in increment_from_neighbors:
                        self.modifier[a_j][self.val, self.local_view[a_j]] -= 1
        
        if self.id in self.constraints:
            self.modifier[self.id] *= self.evaporate
            
            if self.id in increment_from_self:
                if self.scope == 'cell' or self.scope == 'row':
                    self.modifier[self.id][self.val] += 1
                elif self.scope == 'table' or self.scope == 'column':
                    self.modifier[self.id] += 1

        
        # Broadcast current value for next round and return to VALUE phase
        self.broadcast_message(('VALUE', self.val))
        self.phase = 'VALUE'

    def compute(self):
        """
        Main computation method called once per round.
        
        Integrates anytime agent processing with the three-phase GLS protocol:
        VALUE -> GAIN -> INCREMENT -> (next round)
        
        The algorithm terminates after max_rounds iterations.
        """
        # First handle anytime agent processing
        messages = self.anytime_agent.compute(self.received_messages)
        
        # Check if we should start the main GLS algorithm
        if not self.started and self.anytime_agent.anytime_ready():
            self.started = True
            self.val = random.randrange(self.domain_size)
            self.broadcast_message(('VALUE', self.val))
            self.received_messages.clear()
            return
        
        # Run main GLS algorithm if started and not exceeded max rounds
        if self.started and self.rounds < self.max_rounds:
            # Process the current phase of the three-phase protocol
            if self.phase == 'VALUE':
                self.handle_value_phase(messages)
            elif self.phase == 'GAIN':
                self.handle_gain_phase(messages)
            elif self.phase == 'INCREMENT':
                self.handle_increment_phase(messages)
                # Increment round counter only after completing full cycle
                self.rounds += 1
        
        # Clear processed messages
        self.received_messages.clear()
        
        # Check termination condition
        if len(self.anytime_agent.anytime_val_history) == self.max_rounds:  # Wait for anytime to finish
            self.terminate()


def aggregate_results(agents):
    """
    Aggregate the results from all agents to compute both regular and anytime total costs over time.
    
    Args:
        agents: List of agent instances
        
    Returns:
        Tuple of (regular_costs, anytime_costs) - lists of total costs for each round
    """
    if not agents:
        return [], []
    
    agents = sorted(agents, key=lambda x: x.id)
    assert agents[0].id == 1
    
    costs = []
    anytime_costs = []
    max_t = list(agents)[0].max_rounds
    
    for t in range(max_t):
        # Get regular assignment
        full_assignment = {}
        full_anytime_assignment = {}
        
        for agent in agents:
            full_assignment[agent.id] = agent.anytime_agent.val_history[t]
            full_anytime_assignment[agent.id] = agent.anytime_agent.anytime_val_history[t]
        
        # Calculate regular cost
        total_cost = 0
        anytime_total_cost = 0
        
        for agent in agents:
            # Add unary constraint costs
            if agent.id in agent.constraints:
                total_cost += agent.constraints[agent.id][full_assignment[agent.id]]
                anytime_total_cost += agent.constraints[agent.id][full_anytime_assignment[agent.id]]
            
            # Add binary constraint costs (avoid double counting)
            for neighbor in agent.neighbors:
                if agent.id < neighbor:
                    cost = agent.constraints[neighbor][full_assignment[agent.id]][full_assignment[neighbor]]
                    anytime_cost = agent.constraints[neighbor][full_anytime_assignment[agent.id]][full_anytime_assignment[neighbor]]
                    total_cost += cost
                    anytime_total_cost += anytime_cost
        assert abs(total_cost - agents[0].anytime_agent.accumulated_cost_history[t]) < 1e-4
        
        costs.append(total_cost)
        anytime_costs.append(anytime_total_cost)
    
    # Verify that final anytime cost matches minimum of regular costs
    assert abs(anytime_costs[-1] - min(costs)) < 1e-4, f"Anytime costs do not match: {anytime_costs[-1]} vs. {min(costs)}"
    
    return costs, anytime_costs
