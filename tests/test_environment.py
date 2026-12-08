# Import the cloud auto-scaling environment
from src.environment.cloud_env import CloudAutoScalingEnv

# Import configuration classes used to customize the environment
from src.environment.config import CloudConfig, TrafficConfig


def test_environment_reset():
    """
    Verify that resetting the environment returns a valid initial state
    and initializes the server count correctly.
    """

    # Create the environment with default settings
    env = CloudAutoScalingEnv()

    # Reset the environment and obtain the initial state
    state = env.reset()

    # The state should contain:
    # traffic level, active servers, queue level, and latency level
    assert len(state) == 4

    # The default initial number of servers should be two
    assert env.active_servers == 2


def test_environment_step():
    """
    Verify that taking an action returns valid state, reward, done,
    and information values.
    """

    # Create and reset the environment
    env = CloudAutoScalingEnv()
    env.reset()

    # Action 2 means KEEP_SERVERS
    next_state, reward, done, info = env.step(2)

    # The next state should contain four components
    assert len(next_state) == 4

    # Check the types of the reward and episode-completion flag
    assert isinstance(reward, float)
    assert isinstance(done, bool)

    # Confirm that important performance metrics are included
    assert "cost" in info
    assert "latency" in info
    assert "dropped_requests" in info
    assert "latency_violation" in info


def test_server_limits():
    """
    Verify that the environment never exceeds the configured minimum
    and maximum server limits.
    """

    # Configure the environment to allow between one and three servers
    config = CloudConfig(
        min_servers=1,
        max_servers=3
    )

    # Create the environment with the custom configuration
    env = CloudAutoScalingEnv(
        cloud_config=config
    )

    env.reset()

    # Repeatedly add servers
    for _ in range(20):
        env.step(0)  # ADD_SERVER

    # The number of servers must not exceed the maximum
    assert env.active_servers <= 3

    # Repeatedly remove servers
    for _ in range(20):
        env.step(1)  # REMOVE_SERVER

    # The number of servers must not go below the minimum
    assert env.active_servers >= 1


def test_invalid_action():
    """
    Verify that an invalid action raises a ValueError.
    """

    # Create and reset the environment
    env = CloudAutoScalingEnv()
    env.reset()

    try:
        # Action 5 is not a valid environment action
        env.step(5)

        # The test should fail if no exception is raised
        assert False, "Invalid action should raise ValueError"

    except ValueError:
        # The expected exception was raised
        pass


def test_episode_length():
    """
    Verify that the environment ends after the configured number
    of time steps.
    """

    # Configure the episode to last five steps
    config = CloudConfig(
        episode_length=5
    )

    # Create and reset the environment
    env = CloudAutoScalingEnv(
        cloud_config=config
    )
    env.reset()

    # Take five actions
    for i in range(5):
        _, _, done, _ = env.step(2)  # KEEP_SERVERS

    # The episode should be complete after five steps
    assert done is True


def test_reproducibility():
    """
    Verify that two environments with the same seed produce identical
    states and results when given the same actions.
    """

    # Create two environments using the same random seed
    env1 = CloudAutoScalingEnv(seed=42)
    env2 = CloudAutoScalingEnv(seed=42)

    # Reset both environments
    state1 = env1.reset()
    state2 = env2.reset()

    # Their initial states should be identical
    assert state1 == state2

    # Take the same action ten times in both environments
    results1 = [
        env1.step(2)
        for _ in range(10)
    ]

    results2 = [
        env2.step(2)
        for _ in range(10)
    ]

    # Every result should be identical
    assert results1 == results2