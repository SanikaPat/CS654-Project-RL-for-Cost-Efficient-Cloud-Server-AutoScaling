import random
import numpy as np

# Import constants and helper functions used to manage states and actions
from src.utilities import NUM_ACTIONS, get_num_states, state_to_index


class QLearningAgent:
    """
    Q-Learning agent that learns the best action for each state
    using a Q-table.
    """

    def __init__(
        self,
        max_servers=10,
        alpha=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.995,
        seed=None,
    ):
        # Maximum number of servers supported by the environment
        self.max_servers = max_servers

        # Learning rate: controls how quickly the agent updates its knowledge
        self.alpha = alpha

        # Discount factor: determines the importance of future rewards
        self.gamma = gamma

        # Exploration probability: probability of choosing a random action
        self.epsilon = epsilon

        # Minimum exploration probability
        self.epsilon_min = epsilon_min

        # Rate at which epsilon decreases after each training period
        self.epsilon_decay = epsilon_decay

        # Random number generator, optionally initialized with a seed
        # A seed makes experiments reproducible
        self.random = random.Random(seed)

        # Calculate the total number of possible states
        num_states = get_num_states(max_servers)

        # Initialize the Q-table with zeros
        # Rows represent states and columns represent actions
        self.q_table = np.zeros((num_states, NUM_ACTIONS))

    def select_action(self, state):
        """
        Select the best action for a given state.

        If multiple actions have the same highest Q-value,
        one of them is selected randomly.
        """

        # Convert the state into the corresponding Q-table row
        row = state_to_index(state, self.max_servers)

        # Get all Q-values for the current state
        q_values = self.q_table[row]

        # Find the highest Q-value
        best_value = max(q_values)

        # Store all actions that have the highest Q-value
        best_actions = []

        for action in range(NUM_ACTIONS):
            if q_values[action] == best_value:
                best_actions.append(action)

        # Randomly choose among the best actions
        # This prevents always selecting the first action in a tie
        return self.random.choice(best_actions)

    def select_training_action(self, state):
        """
        Select an action during training using an epsilon-greedy policy.

        With probability epsilon, the agent explores by selecting
        a random action. Otherwise, it exploits the best known action.
        """

        # Explore by selecting a random action
        if self.random.random() < self.epsilon:
            return self.random.randrange(NUM_ACTIONS)

        # Exploit by selecting the best known action
        return self.select_action(state)

    def update(self, state, action, reward, next_state, next_action):
        """
        Update the Q-value for a state-action pair.

        The update uses the Q-Learning formula:

        Q(s, a) = Q(s, a) + alpha *
                  [reward + gamma * max(Q(next_state, next_action))
                   - Q(s, a)]
        """

        # Convert the current state and next state into Q-table row indices
        row = state_to_index(state, self.max_servers)
        next_row = state_to_index(next_state, self.max_servers)

        # Find the highest predicted future value for the next state
        best_next_value = max(self.q_table[next_row])

        # Calculate the target Q-value
        target = reward + self.gamma * best_next_value

        # Calculate the difference between the target and current Q-value
        error = target - self.q_table[row][action]

        # Update the Q-value using the learning rate
        self.q_table[row][action] += self.alpha * error

    def decay_epsilon(self):
        """
        Reduce the exploration probability after training.

        Epsilon is never allowed to fall below epsilon_min.
        """

        # Decrease epsilon while keeping it above the minimum value
        self.epsilon = max(
            self.epsilon_min,
            self.epsilon * self.epsilon_decay
        )