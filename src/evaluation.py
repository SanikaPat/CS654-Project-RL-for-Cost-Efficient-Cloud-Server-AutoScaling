# Import the cloud auto-scaling environment
from src.environment.cloud_env import CloudAutoScalingEnv

# Import the traffic configuration class
from src.environment.config import TrafficConfig


# Metrics collected during agent evaluation
METRICS = [
    "reward",
    "cost",
    "dropped",
    "latency_violation_pct",
    "scaling_actions",
]


def make_env(pattern, seed):
    """
    Create and configure a new cloud auto-scaling environment.

    Args:
        pattern: Traffic pattern used by the environment.
        seed: Random seed for reproducible traffic.

    Returns:
        A configured CloudAutoScalingEnv instance.
    """

    # Create a traffic configuration with the selected pattern and seed
    traffic_config = TrafficConfig(
        pattern=pattern,
        seed=seed
    )

    # Create the environment using the traffic configuration
    return CloudAutoScalingEnv(
        traffic_config=traffic_config
    )


def run_episode(env, agent):
    """
    Run one complete episode using the provided agent.

    Returns:
        A dictionary containing the episode's performance metrics.
    """

    # Reset the environment and obtain the initial state
    state = env.reset()
    done = False

    # Initialize metric counters
    total_reward = 0.0
    total_cost = 0.0
    total_dropped = 0
    latency_violations = 0
    scaling_actions = 0
    steps = 0

    # Continue until the episode ends
    while not done:
        # Select an action according to the agent's policy
        action = agent.select_action(state)

        # Actions 0 and 1 represent adding or removing a server
        if action in (0, 1):
            scaling_actions += 1

        # Apply the action and receive the next state and results
        next_state, reward, done, info = env.step(action)

        # Accumulate the reward and other performance measures
        total_reward += reward
        total_cost += info["cost"]
        total_dropped += info["dropped_requests"]

        # Count the step if latency exceeds the target
        if info["latency"] > env.config.latency_target:
            latency_violations += 1

        # Move to the next state
        steps += 1
        state = next_state

    # Return all metrics collected during the episode
    return {
        "reward": total_reward,
        "cost": total_cost,
        "dropped": total_dropped,
        "latency_violation_pct": (
            100 * latency_violations / steps
        ),
        "scaling_actions": scaling_actions,
    }


def evaluate_agent(
    agent,
    pattern,
    num_episodes=30,
    first_seed=1000
):
    """
    Evaluate an agent over multiple episodes.

    Each episode uses a different random seed. The results are averaged
    to provide a more reliable estimate of the agent's performance.

    Returns:
        A dictionary containing the average evaluation metrics.
    """

    # Initialize totals for every metric
    totals = {}

    for metric in METRICS:
        totals[metric] = 0.0

    # Run the requested number of evaluation episodes
    for i in range(num_episodes):
        # Use a different seed for each episode
        env = make_env(
            pattern,
            seed=first_seed + i
        )

        # Run one episode and collect its results
        result = run_episode(env, agent)

        # Add the episode results to the totals
        for metric in METRICS:
            totals[metric] += result[metric]

    # Calculate the average value of each metric
    averages = {}

    for metric in METRICS:
        averages[metric] = (
            totals[metric] / num_episodes
        )

    # Return the average evaluation results
    return averages