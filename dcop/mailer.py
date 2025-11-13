from core.problem import WCSP
from time import perf_counter

class Mailer:
    def __init__(self):
        self.agents = dict()
        self.messages = list()
        self.simulated_runtime = []

    def post_message(self, sender_id: int, target_id: int, message):
        if target_id in self.agents:
            self.messages.append((sender_id, target_id, message))
        else:
            raise ValueError(f"Target agent {target_id} not found.")

    def register_agent(self, agent):
        self.agents[agent.id] = agent
        agent.register_mailer(self)

    def simulate(self):
        for agent in self.agents.values():
            agent.on_start()

        round_num = 0
        while not self.is_terminated():
            round_num += 1

            messages = list(self.messages)
            self.messages.clear()
            start_time = perf_counter()
            for sender_id, target_id, message in messages:
                self.agents[target_id].on_message_received(sender_id, message)
            runtime_part1 = perf_counter() - start_time
            runtime_part2 = 0
            for agent in self.agents.values():
                if not agent.terminated:
                    start_time = perf_counter()
                    agent.compute()
                    runtime_part2 = max(runtime_part2, perf_counter() - start_time)
            self.simulated_runtime.append(runtime_part1 + runtime_part2)

        for agent in self.agents.values():
            agent.on_finish()

    def is_terminated(self):
        return all(agent.terminated for agent in self.agents.values())
    

def create_mailer(wcsp_path: str, agent_func, args=None):
    wcsp = WCSP.load(wcsp_path)
    agents = []
    for var in wcsp.variables:
        if not args:
            args_i = dict()
        else:
            args_i = dict(args)
        args_i['iD'] = var
        args_i['domain_size'] = wcsp.domains[var]
        args_i['constraints'] = wcsp.constraints[var]
        agent = agent_func(**args_i)
        agents.append(agent)
    mailer = Mailer()
    for agent in agents:
        mailer.register_agent(agent)
    return mailer
