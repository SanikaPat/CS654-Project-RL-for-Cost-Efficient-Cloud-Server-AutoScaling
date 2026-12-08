def train_agent(agent, env, num_episodes):
    """
    Train an agent for a specified number of episodes.

    This training loop supports agents such as SARSA and Q-Learning.
    The agent is responsible for selecting actions and updating its
    learned values.
    """

    # Store the total reward earned during each episode
    episode_rewards = []

    # Repeat training for the requested number of episodes
    for episode in range(num_episodes):

        # Reset the environment and obtain the initial state
        state = env.reset()

        # Select the first action using the agent's exploration policy
        action = agent.select_training_action(state)

        done = False

        # Track the total reward for the current episode
        total_reward = 0.0

        # Continue interacting with the environment until the episode ends
        while not done:

            # Apply the current action and observe the result
            next_state, reward, done, _ = env.step(action)

            # Select the next action using the training policy
            next_action = agent.select_training_action(next_state)

            # Update the agent's knowledge using the transition
            #
            # SARSA uses next_action directly.
            # Q-Learning ignores next_action and instead uses
            # the best possible action for next_state.
            agent.update(
                state,
                action,
                reward,
                next_state,
                next_action
            )

            # Add the reward to the episode total
            total_reward += reward

            # Move to the next state and action
            state = next_state
            action = next_action

        # Reduce exploration after completing the episode
        agent.decay_epsilon()

        # Save the total reward earned in this episode
        episode_rewards.append(total_reward)

    # Return rewards from all training episodes
    return episode_rewards