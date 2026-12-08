# Import tools for creating data classes
from dataclasses import dataclass, field


@dataclass
class TrafficConfig:
    """
    Configuration settings for the traffic generator.
    """

    # Traffic pattern used by the environment
    pattern: str = "mixed"

    # Request rates for low-, medium-, and high-traffic conditions
    low_rate: float = 10.0
    medium_rate: float = 25.0
    high_rate: float = 45.0

    # Transition probabilities for the Markov traffic model.
    #
    # Each row represents the current traffic level.
    # Each column represents the probability of moving to:
    # low, medium, or high traffic.
    markov_transition_matrix: list = field(
        default_factory=lambda: [
            [0.70, 0.25, 0.05],  # Low traffic
            [0.20, 0.60, 0.20],  # Medium traffic
            [0.05, 0.25, 0.70]   # High traffic
        ]
    )

    # Probability that a traffic spike will occur
    spike_probability: float = 0.05

    # Multiplier applied to the traffic rate during a spike
    spike_multiplier: float = 2.0

    # Number of time steps that a spike lasts
    spike_duration: int = 3

    # Number of time steps in one daily traffic cycle
    daily_period: int = 24

    # Maximum number of time steps in one episode
    episode_length: int = 100

    # Optional random seed for reproducible traffic generation
    seed: int | None = None


@dataclass
class CloudConfig:
    """
    Configuration settings for the cloud auto-scaling environment.
    """

    # Minimum and maximum number of servers allowed
    min_servers: int = 1
    max_servers: int = 10

    # Number of requests one server can process per time step
    server_capacity: int = 10

    # Operating cost of one active server
    server_cost: float = 1.0

    # Maximum acceptable latency
    latency_target: float = 1.0

    # Maximum number of requests that can wait in the queue
    queue_limit: int = 50

    # Penalty applied when latency exceeds the target
    latency_penalty: float = 5.0

    # Penalty applied for every dropped request
    dropped_request_penalty: float = 20.0

    # Penalty applied whenever servers are added or removed
    scaling_penalty: float = 2

    # Maximum number of time steps in one episode
    episode_length: int = 100