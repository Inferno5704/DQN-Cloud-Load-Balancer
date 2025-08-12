# DQN Cloud Load Balancer with Server Heterogeneity & Explainable Decisions

A deep reinforcement learning approach to cloud load balancing using Deep Q-Networks (DQN) with explainable AI capabilities. This application demonstrates how AI agents can learn optimal task distribution strategies across heterogeneous server environments.

## 🚀 Live Demo

**Try it now:** [https://dqn-cloud-load-balancer.streamlit.app/](https://dqn-cloud-load-balancer.streamlit.app/)

## 📋 Overview

This project implements a DQN-based load balancer that learns to distribute computational tasks across servers with different processing speeds and current loads. The system provides real-time explanations for its decision-making process, making the AI's choices transparent and interpretable.

### Key Features

- **Deep Q-Network (DQN)**: Neural network-based reinforcement learning agent
- **Heterogeneous Servers**: Support for servers with different processing capabilities
- **Dynamic Load Management**: Real-time tracking and optimization of server loads
- **Explainable AI**: Step-by-step reasoning for each load balancing decision
- **Interactive Training**: Live training progress with visual feedback
- **Performance Visualization**: Real-time charts showing rewards and completion times

## 🏗️ Architecture

### Components

1. **DQN Agent**: A neural network with 2 hidden layers (64 neurons each) that learns optimal task assignment policies
2. **Cloud Environment**: Simulated cloud infrastructure with configurable server speeds and dynamic load tracking
3. **Replay Memory**: Experience buffer for stable learning using past experiences
4. **Explainable Module**: Generates human-readable explanations for agent decisions

### Algorithm Flow

1. **State Representation**: Current server loads + incoming task size
2. **Action Space**: Choice of which server to assign the task
3. **Reward Function**: Negative completion time (faster = better reward)
4. **Learning**: Experience replay with target network updates every 10 episodes

## 🎯 How It Works

### Training Process

1. **Exploration**: Agent initially makes random decisions (ε-greedy policy)
2. **Experience Collection**: Stores (state, action, reward, next_state) tuples
3. **Learning**: Trains neural network on batches of past experiences
4. **Exploitation**: Gradually shifts from exploration to using learned policy
5. **Target Updates**: Periodically updates target network for stability

### Decision Explanation

For each task assignment, the system provides:
- Current server loads and speeds
- Estimated completion times for each server
- Reasoning behind the chosen server
- Actual completion time achieved

## 🛠️ Installation & Setup

### Requirements

```
streamlit 
torch
numpy
matplotlib
```

### Local Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd dqn-cloud-load-balancer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

## 🎮 Usage

### Configuration Parameters

**Server Setup:**
- **Number of Servers**: 2-10 servers (default: 3)
- **Server Speeds**: Comma-separated processing rates (default: "1.0, 0.8, 1.2")

**Training Parameters:**
- **Episodes**: Number of training episodes (10-2000, default: 200)
- **Steps per Episode**: Task assignments per episode (10-500, default: 100)
- **Learning Rate (α)**: Neural network learning rate (0.001-0.5, default: 0.01)
- **Discount Factor (γ)**: Future reward importance (0.1-0.99, default: 0.9)
- **Epsilon Start**: Initial exploration rate (0.01-1.0, default: 0.9)
- **Epsilon Decay**: Exploration reduction rate (0.8-0.999, default: 0.995)
- **Epsilon Min**: Minimum exploration rate (0.01-0.5, default: 0.05)

### Running Training

1. Configure parameters in the sidebar
2. Click "Run Training" to start the learning process
3. Monitor real-time training progress
4. Analyze performance charts upon completion
5. Review explainable episode simulation

## 📊 Performance Metrics

### Training Visualization

- **Rewards per Episode**: Shows learning progress over time
- **Average Completion Time**: Demonstrates efficiency improvements
- **Baseline Comparison**: Red dashed line shows initial performance reference

### Explainable Output

Each decision includes:
- Task characteristics
- Server status (loads and speeds)
- Decision rationale
- Performance outcome

## 🧠 Technical Details

### Neural Network Architecture

```python
Input Layer: Server loads + Task size
Hidden Layer 1: 64 neurons (ReLU activation)
Hidden Layer 2: 64 neurons (ReLU activation)
Output Layer: Q-values for each server
```

### Environment Dynamics

- **Task Generation**: Random tasks between 0.1-0.5 computational units
- **Load Decay**: Server loads naturally decrease by 0.1 per step
- **Completion Time**: `(current_load + task_size) / server_speed`
- **Reward**: Negative completion time (encourages faster assignments)

## 🔬 Research Applications

This project demonstrates concepts relevant to:
- **Cloud Computing**: Dynamic resource allocation
- **Operations Research**: Optimization in distributed systems
- **Machine Learning**: Reinforcement learning in practical scenarios
- **Explainable AI**: Interpretable decision-making systems

## 🤝 Acknowledgments

Special thanks to **[supremeapollo](https://github.com/supremeapollo)** for their invaluable help and contributions to this project.

## 📝 License

This project is open source. Feel free to use, modify, and distribute as needed.

## 🐛 Issues & Contributions

If you encounter any issues or have suggestions for improvements, please feel free to contribute or report them.

---

**Built with ❤️ using Streamlit, PyTorch, and Deep Reinforcement Learning**
