# Actions used by the environment
ADD_SERVER = 0
REMOVE_SERVER = 1
KEEP_SERVERS = 2

# Total number of possible actions
NUM_ACTIONS = 3


# Number of possible values for each state component
NUM_TRAFFIC_LEVELS = 3
NUM_QUEUE_LEVELS = 3
NUM_LATENCY_LEVELS = 3


def get_num_states(max_servers):
    """
    Calculate the total number of possible states.

    A state consists of:
    - Traffic level
    - Number of active servers
    - Queue level
    - Latency level
    """

    # Multiply the number of possible values for every state component
    return (
        NUM_TRAFFIC_LEVELS
        * max_servers
        * NUM_QUEUE_LEVELS
        * NUM_LATENCY_LEVELS
    )


def state_to_index(state, max_servers):
    """
    Convert a state tuple into a unique Q-table row index.

    Args:
        state: A tuple containing
            (traffic level, number of servers, queue level, latency level).
        max_servers: Maximum number of servers supported.

    Returns:
        An integer index used to access the Q-table.
    """

    # Unpack the state components
    traffic, servers, queue, latency = state

    # Server values begin at 1, but array indices begin at 0
    server_number = servers - 1

    # Start with the traffic level
    index = traffic

    # Add the server component to the index
    index = index * max_servers + server_number

    # Add the queue-level component to the index
    index = index * NUM_QUEUE_LEVELS + queue

    # Add the latency-level component to the index
    index = index * NUM_LATENCY_LEVELS + latency

    # Return the unique index for this state
    return index