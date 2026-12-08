import random
import numpy as np

# Import constants and helper functions for states and actions
from src.utilities import (
    KEEP_SERVERS,
    NUM_ACTIONS,
    get_num_states,
    state_to_index,
)


# Penalty assigned to state-action pairs that were never observed
UNSEEN_PENALTY = -100.0


class ValueIterationAgent:
    """
    Value Iteration agent that first learns an approximate environment model
    from collected data and then finds the best policy.
    """

    def __init__(
        self,
        max_servers=10,
        gamma=0.95,
        theta=0.01,
        max_iterations=1000,
        seed=None,
    ):
        # Maximum number of servers supported by the environment
        self.max_servers = max_servers

        # Discount factor for future rewards
        self.gamma = gamma

        # Convergence threshold for value iteration
        self.theta = theta

        # Maximum number of value iteration updates
        self.max_iterations = max_iterations

        # Random number generator used during data collection
        self.random = random.Random(seed)

        # Calculate the number of possible environment states
        num_states = get_num_states(max_servers)

        # Count how many times each transition was observed:
        # current state -> action -> next state
        self.transition_counts = np.zeros(
            (num_states, NUM_ACTIONS, num_states)
        )

        # Store the total rewards observed for each state-action pair
        self.reward_sums = np.zeros((num_states, NUM_ACTIONS))

        # Store how many times each state-action pair was visited
        self.visits = np.zeros((num_states, NUM_ACTIONS))

        # Estimated probability of reaching each next state
        self.transition_probs = np.zeros(
            (num_states, NUM_ACTIONS, num_states)
        )

        # Estimated average reward for each state-action pair
        self.avg_rewards = np.zeros((num_states, NUM_ACTIONS))

        # Value estimate for every state
        self.values = np.zeros(num_states)

        # Initial policy: keep the current number of servers
        self.policy = np.full(num_states, KEEP_SERVERS)

    def collect_data(self, env, num_episodes):
        """
        Collect transition and reward data by interacting with the environment
        using randomly selected actions.
        """

        # Run the environment for the specified number of episodes
        for episode in range(num_episodes):
            # Reset the environment at the beginning of each episode
            state = env.reset()
            done = False

            # Continue until the episode ends
            while not done:
                # Select a random action for exploration
                action = self.random.randrange(NUM_ACTIONS)

                # Take the action and observe the result
                next_state, reward, done, info = env.step(action)

                # Convert states into indices for the arrays
                row = state_to_index(state, self.max_servers)
                next_row = state_to_index(next_state, self.max_servers)

                # Record the observed state transition
                self.transition_counts[row][action][next_row] += 1

                # Add the observed reward to the reward total
                self.reward_sums[row][action] += reward

                # Record that this state-action pair was visited
                self.visits[row][action] += 1

                # Move to the next state
                state = next_state

    def build_model(self):
        """
        Build an estimated model of the environment.

        The model contains:
        - Transition probabilities
        - Average rewards
        """

        # Get the total number of possible states
        num_states = get_num_states(self.max_servers)

        # Estimate transitions and rewards for every state-action pair
        for row in range(num_states):
            for action in range(NUM_ACTIONS):
                # Number of times this state-action pair was observed
                times_seen = self.visits[row][action]

                if times_seen > 0:
                    # Estimate transition probabilities using observed counts
                    self.transition_probs[row][action] = (
                        self.transition_counts[row][action] / times_seen
                    )

                    # Estimate the average reward
                    self.avg_rewards[row][action] = (
                        self.reward_sums[row][action] / times_seen
                    )

                else:
                    # If the pair was never observed, assume the environment
                    # remains in the same state
                    self.transition_probs[row][action][row] = 1.0

                    # Assign a large penalty to discourage this action
                    self.avg_rewards[row][action] = UNSEEN_PENALTY

    def run_value_iteration(self):
        """
        Run the Value Iteration algorithm to calculate the optimal values
        and policy for all states.
        """

        # Initialize the value of every state to zero
        values = np.zeros(get_num_states(self.max_servers))

        # Repeat updates until convergence or until the iteration limit
        # is reached
        for iteration in range(self.max_iterations):
            # Calculate the expected value of the next state:
            #
            # transition probability × value of next state
            expected_next_values = np.dot(
                self.transition_probs,
                values
            )

            # Calculate Q-values for every state-action pair:
            #
            # Q(s, a) = average reward
            #          + gamma × expected future value
            q_values = (
                self.avg_rewards
                + self.gamma * expected_next_values
            )

            # Select the highest Q-value for each state
            new_values = q_values.max(axis=1)

            # Measure the largest change between old and new values
            biggest_change = np.max(np.abs(new_values - values))

            # Update the state values
            values = new_values

            # Stop early if the values have converged
            if biggest_change < self.theta:
                break

        # Store the final state values
        self.values = values

        # Select the action with the highest Q-value for each state
        self.policy = q_values.argmax(axis=1)

        # Use KEEP_SERVERS for states that were never visited
        for row in range(len(self.policy)):
            if self.visits[row].sum() == 0:
                self.policy[row] = KEEP_SERVERS

    def fit(self, env, num_episodes=2000):
        """
        Train the agent.

        The training process:
        1. Collect data from the environment
        2. Build an estimated environment model
        3. Run value iteration
        """

        # Collect transition and reward information
        self.collect_data(env, num_episodes)

        # Estimate transition probabilities and rewards
        self.build_model()

        # Calculate the values and optimal policy
        self.run_value_iteration()

    def select_action(self, state):
        """
        Select the action prescribed by the learned policy.
        """

        # Convert the state into its Q-table/policy index
        row = state_to_index(state, self.max_servers)

        # Return the learned action for that state
        return int(self.policy[row])