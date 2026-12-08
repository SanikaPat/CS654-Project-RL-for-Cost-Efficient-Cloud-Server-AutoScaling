# Import the QLearningAgent class so that SarsaAgent
# can reuse its initialization and action-selection methods
from src.agents.q_learning import QLearningAgent

# Import the function that converts a state into a Q-table row index
from src.utilities import state_to_index


class SarsaAgent(QLearningAgent):
    """
    SARSA agent that learns using the on-policy SARSA algorithm.

    SARSA stands for:
    State, Action, Reward, next State, next Action
    """

    def update(self, state, action, reward, next_state, next_action):
        """
        Update the Q-value using the SARSA update rule.

        The update uses the action that the agent actually selected
        for the next state.
        """

        # Convert the current state into its Q-table row index
        row = state_to_index(state, self.max_servers)

        # Convert the next state into its Q-table row index
        next_row = state_to_index(next_state, self.max_servers)

        # Get the Q-value for the action actually selected
        # in the next state
        next_value = self.q_table[next_row][next_action]

        # Calculate the target Q-value using the SARSA formula:
        #
        # target = reward + gamma * Q(next_state, next_action)
        target = reward + self.gamma * next_value

        # Calculate the temporal-difference error
        # This measures how different the target is from
        # the current Q-value
        error = target - self.q_table[row][action]

        # Update the current state-action Q-value
        self.q_table[row][action] += self.alpha * error