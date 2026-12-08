# Import configuration classes for cloud and traffic settings
from .config import CloudConfig, TrafficConfig

# Import the component that generates incoming traffic
from .traffic_generator import TrafficGenerator


class CloudAutoScalingEnv:
    """
    Environment that simulates cloud server auto-scaling.

    The agent can add servers, remove servers, or keep the current
    number of servers based on the incoming traffic and queue status.
    """

    # Action constants
    ADD_SERVER = 0
    REMOVE_SERVER = 1
    KEEP_SERVERS = 2

    def __init__(
        self,
        cloud_config=None,
        traffic_config=None,
        seed=None
    ):
        # Use the provided cloud configuration or create a default one
        self.config = cloud_config or CloudConfig()

        # Use the provided traffic configuration or create a default one
        self.traffic_config = traffic_config or TrafficConfig()

        # Make the traffic episode length match the cloud configuration
        self.traffic_config.episode_length = self.config.episode_length

        # Use the provided seed for reproducible traffic generation
        if seed is not None:
            self.traffic_config.seed = seed

        # Store the allowed server limits
        self.min_servers = self.config.min_servers
        self.max_servers = self.config.max_servers

        # Validate the server limits
        if not 1 <= self.min_servers <= self.max_servers:
            raise ValueError("Invalid server limits")

        # Validate server capacity
        if self.config.server_capacity <= 0:
            raise ValueError("Server capacity must be positive")

        # Validate the maximum queue size
        if self.config.queue_limit <= 0:
            raise ValueError("Queue limit must be positive")

        # List of valid actions
        self.actions = [
            self.ADD_SERVER,
            self.REMOVE_SERVER,
            self.KEEP_SERVERS
        ]

        # Create the traffic generator
        self.traffic_generator = TrafficGenerator(
            self.traffic_config
        )

        # Initialize the environment state
        self.traffic_level = 0
        self.active_servers = 2
        self.queue_length = 0
        self.time_step = 0

    def reset(self, seed=None):
        """
        Reset the environment to its initial state.

        Returns:
            tuple: The initial environment state.
        """

        # Recreate the traffic generator when a new seed is provided
        if seed is not None:
            self.traffic_generator = TrafficGenerator(
                TrafficConfig(
                    **{
                        **self.traffic_config.__dict__,
                        "seed": seed
                    }
                )
            )

        # Reset traffic generation and get the initial traffic level
        self.traffic_level = self.traffic_generator.reset()

        # Start with at least two servers while respecting the limits
        self.active_servers = min(
            max(2, self.min_servers),
            self.max_servers
        )

        # Clear the request queue and reset the time step
        self.queue_length = 0
        self.time_step = 0

        # Return the initial state
        return self.get_state()

    def get_state(self):
        """
        Convert the current environment information into a discrete state.

        The state contains:
        - Traffic level
        - Number of active servers
        - Queue level
        - Latency level
        """

        # Convert the queue length into three categories
        if self.queue_length < 10:
            queue_level = 0
        elif self.queue_length < 30:
            queue_level = 1
        else:
            queue_level = 2

        # Calculate the total processing capacity
        capacity = (
            self.active_servers *
            self.config.server_capacity
        )

        # Calculate the current latency
        latency = self.queue_length / capacity

        # Convert latency into three categories
        if latency < 0.5:
            latency_level = 0
        elif latency < self.config.latency_target:
            latency_level = 1
        else:
            latency_level = 2

        # Return the complete discrete state
        return (
            self.traffic_level,
            self.active_servers,
            queue_level,
            latency_level
        )

    def step(self, action):
        """
        Apply an action and advance the environment by one time step.

        Returns:
            tuple: next_state, reward, done, info
        """

        # Make sure the selected action is valid
        if action not in self.actions:
            raise ValueError(f"Invalid action: {action}")

        # Store the server count before applying the action
        servers_before = self.active_servers

        # Add one server, without exceeding the maximum
        if action == self.ADD_SERVER:
            self.active_servers = min(
                self.active_servers + 1,
                self.max_servers
            )

        # Remove one server, without going below the minimum
        elif action == self.REMOVE_SERVER:
            self.active_servers = max(
                self.active_servers - 1,
                self.min_servers
            )

        # Generate new incoming requests
        (
            self.traffic_level,
            incoming_requests,
            traffic_rate
        ) = self.traffic_generator.step()

        # Calculate the total processing capacity
        capacity = (
            self.active_servers *
            self.config.server_capacity
        )

        # Combine old queued requests with new incoming requests
        total_requests = (
            self.queue_length + incoming_requests
        )

        # Process as many requests as the servers can handle
        processed = min(total_requests, capacity)

        # Requests that could not be processed remain in the queue
        remaining_queue = total_requests - processed

        # Requests exceeding the queue limit are dropped
        dropped = max(
            0,
            remaining_queue - self.config.queue_limit
        )

        # Update the queue after dropping excess requests
        self.queue_length = remaining_queue - dropped

        # Calculate latency based on the remaining queue
        latency = self.queue_length / capacity

        # Check whether latency exceeds the target
        latency_violation = (
            latency > self.config.latency_target
        )

        # Calculate the cost of operating the active servers
        cost = (
            self.active_servers *
            self.config.server_cost
        )

        # Penalize latency above the target
        latency_penalty = (
            max(0, latency - self.config.latency_target)
            * self.config.latency_penalty
        )

        # Penalize dropped requests
        dropped_penalty = (
            dropped *
            self.config.dropped_request_penalty
        )

        # Apply a penalty whenever the number of servers changes
        if self.active_servers != servers_before:
            scaling_penalty = self.config.scaling_penalty
        else:
            scaling_penalty = 0.0

        # Calculate the reward.
        # All costs and penalties reduce the reward.
        reward = (
            -cost
            -latency_penalty
            -dropped_penalty
            -scaling_penalty
        )

        # Advance the environment clock
        self.time_step += 1

        # End the episode when the configured length is reached
        done = (
            self.time_step >= self.config.episode_length
        )

        # Generate the state after applying the action
        next_state = self.get_state()

        # Store additional information for analysis and debugging
        info = {
            "cost": cost,
            "latency": latency,
            "latency_violation": latency_violation,
            "dropped_requests": dropped,
            "incoming_requests": incoming_requests,
            "traffic_rate": traffic_rate,
            "processed_requests": processed,
            "active_servers": self.active_servers,
            "queue_length": self.queue_length,
            "scaling_action": action
        }

        # Return the result of the environment step
        return next_state, reward, done, info