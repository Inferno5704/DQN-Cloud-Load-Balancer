import streamlit as st
import numpy as np
import random
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# =======================
# DQN Network Definition
# =======================
class DQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)

# =======================
# Environment Definition
# =======================
class CloudEnv:
    def __init__(self, server_speeds):
        self.server_speeds = np.array(server_speeds)
        self.num_servers = len(server_speeds)
        self.reset()

    def reset(self):
        self.server_loads = np.zeros(self.num_servers)
        task = self.generate_task()
        return self.get_state(task), task

    def generate_task(self):
        return round(random.uniform(0.1, 0.5), 2)

    def get_state(self, task):
        return np.concatenate([self.server_loads, [task]])

    def step(self, action, task):
        speed = self.server_speeds[action]
        completion_time = (self.server_loads[action] + task) / speed
        reward = -completion_time

        self.server_loads[action] += task
        self.server_loads = np.clip(self.server_loads - 0.1, 0, None)

        next_task = self.generate_task()
        next_state = self.get_state(next_task)
        return next_state, reward, next_task, completion_time

# =======================
# Replay Memory
# =======================
class ReplayMemory:
    def __init__(self, capacity):
        self.capacity = capacity
        self.memory = []
        self.position = 0

    def push(self, experience):
        if len(self.memory) < self.capacity:
            self.memory.append(None)
        self.memory[self.position] = experience
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)

# =======================
# Training Function
# =======================
def train_dqn(env, episodes, steps, alpha, gamma, epsilon_start, epsilon_decay, epsilon_min):
    state_size = env.num_servers + 1
    action_size = env.num_servers

    policy_net = DQN(state_size, action_size)
    target_net = DQN(state_size, action_size)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=alpha)
    memory = ReplayMemory(10000)

    epsilon = epsilon_start
    rewards_per_episode = []
    avg_completion_times = []

    # Streamlit progress UI
    progress_bar = st.progress(0)
    status_text = st.empty()

    for ep in range(episodes):
        state, task = env.reset()
        state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

        total_reward = 0
        total_time = 0

        for _ in range(steps):
            if random.random() < epsilon:
                action = random.randrange(action_size)
            else:
                with torch.no_grad():
                    action = policy_net(state).argmax().item()

            next_state, reward, next_task, completion_time = env.step(action, task)
            total_reward += reward
            total_time += completion_time

            next_state_tensor = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
            memory.push((state, action, reward, next_state_tensor))

            state = next_state_tensor
            task = next_task

            # Train
            if len(memory) >= 32:
                batch = memory.sample(32)
                states, actions, rewards, next_states = zip(*batch)

                states = torch.cat(states)
                actions = torch.tensor(actions).unsqueeze(1)
                rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
                next_states = torch.cat(next_states)

                q_values = policy_net(states).gather(1, actions)
                next_q_values = target_net(next_states).max(1)[0].detach().unsqueeze(1)
                target_values = rewards + gamma * next_q_values

                loss = nn.MSELoss()(q_values, target_values)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)
        avg_completion_times.append(total_time / steps)

        if ep % 10 == 0:
            target_net.load_state_dict(policy_net.state_dict())

        # Update Streamlit progress bar
        progress_bar.progress((ep + 1) / episodes)
        status_text.text(f"Training... Episode {ep + 1}/{episodes}")

    progress_bar.empty()
    status_text.text("✅ Training complete!")

    return policy_net, rewards_per_episode, avg_completion_times

# =======================
# Explainable Episode
# =======================
def run_explainable_episode(env, model, steps):
    log = []
    state, task = env.reset()
    state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)

    for step in range(steps):
        with torch.no_grad():
            q_values = model(state_tensor).numpy()[0]
        action = np.argmax(q_values)

        completion_time_est = (env.server_loads[action] + task) / env.server_speeds[action]
        reason = f"Server {action} chosen because it has estimated completion time {completion_time_est:.2f}s, which is minimal."

        next_state, reward, next_task, completion_time = env.step(action, task)
        log.append({
            "Step": step + 1,
            "Task Size": task,
            "Chosen Server": action,
            "Server Speeds": env.server_speeds.copy(),
            "Server Loads": env.server_loads.copy(),
            "Reason": reason,
            "Actual Time": completion_time
        })

        state_tensor = torch.tensor(next_state, dtype=torch.float32).unsqueeze(0)
        task = next_task

    return log

# =======================
# Streamlit UI
# =======================
st.title("DQN Cloud Load Balancer with Server Heterogeneity & Explainable Decisions")

# Sidebar inputs
num_servers = st.sidebar.number_input("Number of Servers", min_value=2, max_value=10, value=3)
server_speeds_str = st.sidebar.text_input("Server Speeds (comma-separated)", value="1.0, 0.8, 1.2")
server_speeds = [float(x.strip()) for x in server_speeds_str.split(",")]

episodes = st.sidebar.number_input("Episodes", min_value=10, max_value=2000, value=200)
steps = st.sidebar.number_input("Steps per Episode", min_value=10, max_value=500, value=100)
alpha = st.sidebar.number_input("Learning Rate (alpha)", min_value=0.001, max_value=0.5, value=0.01)
gamma = st.sidebar.number_input("Discount Factor (gamma)", min_value=0.1, max_value=0.99, value=0.9)
epsilon_start = st.sidebar.number_input("Epsilon Start", min_value=0.01, max_value=1.0, value=0.9)
epsilon_decay = st.sidebar.number_input("Epsilon Decay", min_value=0.8, max_value=0.999, value=0.995)
epsilon_min = st.sidebar.number_input("Epsilon Min", min_value=0.01, max_value=0.5, value=0.05)

if st.button("Run Training"):
    env = CloudEnv(server_speeds)
    model, rewards, avg_times = train_dqn(env, episodes, steps, alpha, gamma, epsilon_start, epsilon_decay, epsilon_min)

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(rewards, color='blue')
    ax[0].set_title("Rewards per Episode")
    ax[0].set_xlabel("Episode")
    ax[0].set_ylabel("Total Reward")

    ax[1].plot(avg_times, color='green', label="DQN Agent")
    ax[1].axhline(y=np.mean(avg_times[:10]), color='red', linestyle='--', label="Baseline Approx")
    ax[1].set_title("Avg Completion Time per Episode")
    ax[1].set_xlabel("Episode")
    ax[1].set_ylabel("Time")
    ax[1].legend()

    st.pyplot(fig)
    st.success("Training complete!")

    # Explainable Episode
    st.subheader("Explainable Episode Simulation")
    explanation_log = run_explainable_episode(CloudEnv(server_speeds), model, 10)

    for step_info in explanation_log:
        st.markdown(f"**Step {step_info['Step']}**")
        st.write(f"Task size: {step_info['Task Size']}")
        st.write(f"Chosen Server: {step_info['Chosen Server']}")
        st.write(f"Server Speeds: {step_info['Server Speeds']}")
        st.write(f"Server Loads: {step_info['Server Loads']}")
        st.info(step_info['Reason'])
        st.write(f"Actual Completion Time: {step_info['Actual Time']:.2f}s")
        st.markdown("---")
