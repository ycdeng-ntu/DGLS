import random


class Agent:
    def __init__(self, iD: int, domain_size: int, constraints):
        self.id = iD
        self.terminated = False
        self.domain_size = domain_size
        self.constraints = constraints
        self.neighbors = list(self.constraints.keys() - {iD})
        self.received_messages = []
        self.mailer = None

    def register_mailer(self, mailer):
        self.mailer = mailer

    def on_start(self):
        pass

    def compute(self):
        pass

    def post_message(self, target_id: int, message):
        self.mailer.post_message(self.id, target_id, message)

    def broadcast_message(self, message):
        for neighbor in self.neighbors:
            self.post_message(neighbor, message)

    def on_message_received(self, sender_id: int, message):
        if not self.terminated:
            self.received_messages.append((sender_id, message))

    def on_finish(self):
        pass

    def terminate(self):
        self.terminated = True


class AnytimeAgent:
    def __init__(self, iD: int, agent, is_root: bool = False):
        self.id = iD
        self.neighbors = list(agent.neighbors)
        self.is_root = is_root
        self.level = -1
        self.parent = None
        self.children = set()
        self.height = -1
        self.agent = agent
        self.ack_received = set()
        self.level_view = dict()
        self.ack_sent = False
        self.counter = -1
        self.val_history = []
        self.anytime_val_history = []
        self.accumulated_cost_history = []
        self.anytime_cost_received_cnt = []
        self.best_timestep = -1

    
    def on_start(self):
        if self.is_root:
            self.level = 0
            self.agent.broadcast_message(('Exp', self.level))

    def anytime_ready(self):
        return self.counter == 0
    
    def log_value(self, value, local_cost):
        assert self.anytime_ready()
        t = len(self.val_history)
        self.val_history.append(value)
        self.accumulated_cost_history.append(local_cost)
        self.anytime_cost_received_cnt.append(0)
        if len(self.children) == 0:
            self.agent.post_message(self.parent, ('AnytimeCost', (t, local_cost)))
    
    def compute(self, messages):
        if self.counter > 0:
            self.counter -= 1
        
        exp = False
        other_messages = []
        for a_j, msg in messages:
            typ, payload = msg
            if typ == 'Exp':
                self.level_view[a_j] = payload
                if self.level == -1:
                    exp = True
                    self.level = payload + 1
            elif typ == 'Ack':
                self.ack_received.add(a_j)
                child, height = payload
                self.height = max(height + 1, self.height)
                if child:
                    self.children.add(a_j)
            elif typ == 'Start':
                self.counter = payload
                for child in self.children:
                    self.agent.post_message(child, ('Start', self.counter - 1))
            elif typ == 'AnytimeCost':
                t, local_cost = payload
                assert t <= len(self.val_history)
                self.accumulated_cost_history[t] += local_cost
                self.anytime_cost_received_cnt[t] += 1
                if len(self.children) == self.anytime_cost_received_cnt[t]:
                    if self.parent is not None:
                        self.agent.post_message(self.parent, ('AnytimeCost', (t, self.accumulated_cost_history[t])))
                    elif self.best_timestep == -1 or self.accumulated_cost_history[t] < self.accumulated_cost_history[self.best_timestep]:
                        self.best_timestep = t
                    if self.parent is None:
                        self.anytime_val_history.append(self.val_history[self.best_timestep])
                        for child in self.children:
                            self.agent.post_message(child, ('AnytimeAssign', self.best_timestep))
            elif typ == 'AnytimeAssign':
                self.anytime_val_history.append(self.val_history[payload])
                for child in self.children:
                    self.agent.post_message(child, ('AnytimeAssign', payload))
            else:
                other_messages.append((a_j, msg))
        
        if exp:
            self.agent.broadcast_message(('Exp', self.level))
        if not self.ack_sent and len(self.level_view) == len(self.neighbors):
            if all(self.level_view[x] <= self.level for x in self.neighbors):
                upper_level_neighbors = [x for x in self.neighbors if self.level_view[x] < self.level]
                self.parent = random.choice([x for x in self.neighbors if self.level_view[x] == self.level - 1])
                self.height = 0
                self.ack_sent = True
                for a_j in upper_level_neighbors:
                    self.agent.post_message(a_j, ('Ack', (a_j == self.parent, self.height)))
            else:
                lower_level_neighbors = [x for x in self.neighbors if self.level_view[x] > self.level]
                if len(lower_level_neighbors) == len(self.ack_received):
                    self.ack_sent = True
                    if not self.is_root:
                        upper_level_neighbors = [x for x in self.neighbors if self.level_view[x] < self.level]
                        self.parent = random.choice([x for x in self.neighbors if self.level_view[x] == self.level - 1])
                        for a_j in upper_level_neighbors:
                            self.agent.post_message(a_j, ('Ack', (a_j == self.parent, self.height)))
                    else:
                        assert len(lower_level_neighbors) == len(self.neighbors)
                        self.counter = self.height
                        for child in self.children:
                            self.agent.post_message(child, ('Start', self.counter - 1))
        return other_messages

