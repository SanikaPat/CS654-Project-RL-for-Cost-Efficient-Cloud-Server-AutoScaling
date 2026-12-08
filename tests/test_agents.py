# Import the agents being tested
from src.agents.q_learning import QLearningAgent
from src.agents.sarsa import SarsaAgent
from src.agents.valueIteration import ValueIterationAgent

# Import evaluation and environment helper functions
from src.evaluation import evaluate_agent, make_env

# Import the training function
from src.training import train_agent

# Import state-indexing helper functions
from src.utilities import get_num_states, state_to_index


def test_state_index_is_unique_and_in_range():
    """
    Verify that every possible state receives:
    1. A valid index within the Q-table range.
    2. A unique index.
    """

    # Define the maximum number of servers
    max_servers = 10

    # Store all generated state indices
    seen = set()

    # Test every possible combination of state components
    for traffic in range(3):
        for servers in range(1, max_servers + 1):
            for queue in range(3):
                for latency in range(3):

                    # Convert the state tuple into a unique index
                    index = state_to_index(
                        (traffic, servers, queue, latency),
                        max_servers
                    )

                    # Confirm that the index is within the valid range
                    assert 0 <= index < get_num_states(max_servers)

                    # Add the index to the set
                    seen.add(index)

    # Confirm that every possible state produced a different index
    assert len(seen) == get_num_states(max_servers)


def test_q_learning_update_uses_best_next_action():
    """
    Verify that Q-Learning uses the highest Q-value from the next state,
    regardless of the next_action argument.
    """

    # Create a Q-Learning agent with known parameters
    agent = QLearningAgent(
        alpha=0.5,
        gamma=0.9,
        seed=0
    )

    # Define the current and next states
    state = (0, 2, 0, 0)
    next_state = (0, 3, 0, 0)

    # Find the Q-table row for the next state
    next_row = state_to_index(
        next_state,
        agent.max_servers
    )

    # Set the Q-value for action 0 to the best next-state value
    agent.q_table[next_row][0] = 10.0

    # Update the Q-value for the current state-action pair
    agent.update(
        state,
        2,
        -1.0,
        next_state,
        next_action=2
    )

    # Find the Q-table row for the current state
    row = state_to_index(
        state,
        agent.max_servers
    )

    # Expected calculation:
    # 0.5 * (-1 + 0.9 * 10 - 0) = 4.0
    assert abs(agent.q_table[row][2] - 4.0) < 1e-9


def test_sarsa_update_uses_chosen_next_action():
    """
    Verify that SARSA uses the Q-value of the action actually chosen
    for the next state.
    """

    # Create a SARSA agent with known parameters
    agent = SarsaAgent(
        alpha=0.5,
        gamma=0.9,
        seed=0
    )

    # Define the current and next states
    state = (0, 2, 0, 0)
    next_state = (0, 3, 0, 0)

    # Find the Q-table row for the next state
    next_row = state_to_index(
        next_state,
        agent.max_servers
    )

    # Set the Q-value for action 0 to 10
    # However, next_action is 2, whose Q-value remains 0
    agent.q_table[next_row][0] = 10.0

    # Update using action 2 as the selected next action
    agent.update(
        state,
        2,
        -1.0,
        next_state,
        next_action=2
    )

    # Find the Q-table row for the current state
    row = state_to_index(
        state,
        agent.max_servers
    )

    # Expected calculation:
    # 0.5 * (-1 + 0.9 * 0 - 0) = -0.5
    assert abs(agent.q_table[row][2] - (-0.5)) < 1e-9


def test_epsilon_decays_but_stays_above_minimum():
    """
    Verify that epsilon decreases during training but never goes
    below epsilon_min.
    """

    # Create an agent with a simple decay configuration
    agent = QLearningAgent(
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.5
    )

    # Apply epsilon decay multiple times
    for _ in range(20):
        agent.decay_epsilon()

    # Epsilon should stop at the minimum value
    assert agent.epsilon == 0.05


def test_train_agent_returns_one_reward_per_episode():
    """
    Verify that the training function returns one reward value
    for every training episode.
    """

    # Create the agent and environment
    agent = QLearningAgent(seed=0)
    env = make_env("markov", seed=0)

    # Train the agent for five episodes
    rewards = train_agent(
        agent,
        env,
        num_episodes=5
    )

    # There should be exactly five recorded rewards
    assert len(rewards) == 5


def test_value_iteration_gives_valid_actions():
    """
    Verify that Value Iteration selects a valid environment action.
    """

    # Create the Value Iteration agent and environment
    agent = ValueIterationAgent(seed=0)
    env = make_env("markov", seed=0)

    # Train the agent by collecting environment data
    agent.fit(
        env,
        num_episodes=50
    )

    # Reset the environment and obtain a state
    state = env.reset()

    # Confirm that the selected action is valid
    assert agent.select_action(state) in [0, 1, 2]


def test_evaluate_agent_returns_all_metrics():
    """
    Verify that agent evaluation returns every expected metric.
    """

    # Create a Q-Learning agent
    agent = QLearningAgent(seed=0)

    # Evaluate the agent for two episodes
    results = evaluate_agent(
        agent,
        "markov",
        num_episodes=2
    )

    # Confirm that every required metric is present
    for metric in [
        "reward",
        "cost",
        "dropped",
        "latency_violation_pct",
        "scaling_actions"
    ]:
        assert metric in results


def test_evaluation_is_reproducible():
    """
    Verify that evaluation produces identical results when the same
    agent and seeds are used.
    """

    # Create and train a Value Iteration agent
    agent = ValueIterationAgent(seed=0)
    agent.fit(
        make_env("markov", seed=0),
        num_episodes=50
    )

    # Evaluate the same trained agent twice
    first = evaluate_agent(
        agent,
        "mixed",
        num_episodes=3
    )

    second = evaluate_agent(
        agent,
        "mixed",
        num_episodes=3
    )

    # The results should be identical because the evaluation is seeded
    assert first == second