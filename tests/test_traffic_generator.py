# Import NumPy for numerical comparisons and array operations
import numpy as np

# Import pytest for parameterized tests and exception checking
import pytest

# Import the traffic configuration and generator classes
from src.environment.config import TrafficConfig
from src.environment.traffic_generator import TrafficGenerator


def test_traffic_generator_reset():
    """
    Verify that resetting the traffic generator initializes the
    traffic level and time step correctly.
    """

    # Create a generator with the default configuration
    generator = TrafficGenerator()

    # Reset the generator
    level = generator.reset()

    # The initial traffic level should be Low, represented by 0
    assert level == 0

    # The time step should be reset to zero
    assert generator.time_step == 0


def test_traffic_generation():
    """
    Verify that the generator produces valid traffic values.
    """

    # Create and reset the traffic generator
    generator = TrafficGenerator()
    generator.reset()

    # Generate one traffic step
    level, requests, rate = generator.step()

    # Traffic level must be Low, Medium, or High
    assert level in [0, 1, 2]

    # The number of requests cannot be negative
    assert requests >= 0

    # The traffic rate must be positive
    assert rate > 0


@pytest.mark.parametrize(
    "pattern",
    ["gradual", "daily", "spikes", "mixed", "markov"]
)
def test_all_traffic_patterns(pattern):
    """
    Verify that every supported traffic pattern produces valid output.

    The test is executed once for each traffic pattern.
    """

    # Create a configuration using the selected traffic pattern
    config = TrafficConfig(
        pattern=pattern
    )

    # Create and reset the traffic generator
    generator = TrafficGenerator(config)
    generator.reset()

    # Generate traffic for 100 time steps
    for _ in range(100):
        level, requests, rate = generator.step()

        # Verify that the traffic level is valid
        assert level in [0, 1, 2]

        # Verify that the request count is valid
        assert requests >= 0

        # Verify that the traffic rate is positive
        assert rate > 0


def test_invalid_traffic_pattern():
    """
    Verify that an unsupported traffic pattern raises a ValueError.
    """

    # Create a configuration with an invalid pattern
    config = TrafficConfig(
        pattern="invalid"
    )

    # Creating the generator should raise a ValueError
    with pytest.raises(ValueError):
        TrafficGenerator(config)


def test_reproducible_traffic():
    """
    Verify that two generators with the same configuration and seed
    produce identical traffic sequences.
    """

    # Create two identical Markov traffic configurations
    config1 = TrafficConfig(
        pattern="markov",
        seed=42
    )

    config2 = TrafficConfig(
        pattern="markov",
        seed=42
    )

    # Create two generators using the identical configurations
    generator1 = TrafficGenerator(config1)
    generator2 = TrafficGenerator(config2)

    # Reset both generators before producing traffic
    generator1.reset()
    generator2.reset()

    # Generate 100 traffic values from the first generator
    results1 = [
        generator1.step()
        for _ in range(100)
    ]

    # Generate 100 traffic values from the second generator
    results2 = [
        generator2.step()
        for _ in range(100)
    ]

    # The generated sequences should be identical
    assert results1 == results2


def test_markov_transition_probabilities():
    """
    Verify that the observed Markov transition probabilities are close
    to the configured probabilities for Low traffic.
    """

    # Create a Markov traffic configuration with a fixed seed
    config = TrafficConfig(
        pattern="markov",
        seed=42
    )

    # Create the traffic generator
    generator = TrafficGenerator(config)

    # Reset the generator to initialize its state
    generator.reset()

    # Store observed traffic levels
    observations = []

    # Collect many transitions starting from Low traffic
    for _ in range(10000):

        # Force the current traffic level to Low
        generator.current_traffic_level = 0

        # Generate the next traffic level
        level, _, _ = generator.step()

        # Save only the traffic-level result
        observations.append(level)

    # Count occurrences of each traffic level.
    # minlength=3 ensures entries exist for Low, Medium, and High.
    observed = np.bincount(
        observations,
        minlength=3
    ) / len(observations)

    # Expected transition probabilities from Low traffic
    expected = np.array([
        0.70,  # Low -> Low
        0.25,  # Low -> Medium
        0.05   # Low -> High
    ])

    # Allow a small difference because the values are estimated
    # from random samples
    assert np.allclose(
        observed,
        expected,
        atol=0.02
    )


def test_invalid_markov_transition_matrix():
    """
    Verify that an invalid Markov transition matrix raises a ValueError.

    The first row is invalid because its probabilities sum to 1.5
    instead of 1.0.
    """

    # Create a configuration with invalid transition probabilities
    config = TrafficConfig(
        pattern="markov",
        markov_transition_matrix=[
            [0.5, 0.5, 0.5],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7]
        ]
    )

    # Creating the generator should reject the invalid matrix
    with pytest.raises(ValueError):
        TrafficGenerator(config)