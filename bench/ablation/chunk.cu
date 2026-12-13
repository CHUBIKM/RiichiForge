// Only the stop ordinal changes across scheduling arms. Do not emit features.
extern "C" __global__ void replay_until(riichi::MahjaxLane *states, int n, const signed char *walls,
                                        int capacity, const int *actions, int width, int stop) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        riichi::replay_match(states[i], walls + i * 136 * capacity, capacity, actions + i * width, stop);
}
