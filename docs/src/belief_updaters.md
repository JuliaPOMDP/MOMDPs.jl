# Belief Updaters

The only updater currently implemented is the [`MOMDPs.MOMDPDiscreteUpdater`](@ref).

## `MOMDPDiscreteUpdater`

The [`MOMDPs.MOMDPDiscreteUpdater`](@ref) is a discrete belief updater for MOMDPs. The [`update`](@ref) function implements the discrete Bayesian filter for MOMDPs, which updates beliefs over hidden states given knowledge of visible state transitions. The `update` function requires the current belief `b`, the action taken `a`, the observation received `o`, the visible state from which the action was taken `x`, and the visible state that we transitioned to `xp`.

The observed visible transition can itself provide information about the hidden state, so the update includes the likelihood of the transition from `x` to `xp`. An error is thrown if the transition or the observation is impossible given the current belief and action.

Both the default policy updater and `MOMDPDiscreteUpdater` exclude terminal predecessor states when processing a transition. A transition can still end in a terminal state. If the observation leaves termination uncertain, the resulting belief retains that probability until another step is taken.

### Example Usage
```julia
momdp = YourMOMDPProblem()
updater = MOMDPDiscreteUpdater(momdp)

# Initialize belief over hidden states, given the initial visible state x
current_belief = initialize_belief(updater, initialstate_y(momdp, x))

# Update belief after taking action and receiving observation
new_belief = update(updater, current_belief, action_taken, observation_received, x, xp)
```

### Keeping the visible state with the belief
A [`MOMDPDiscreteBelief`](@ref) holds the visible state `x` together with the belief over the hidden states, so `x` does not have to be tracked separately:
```julia
belief = initialize_belief(updater, initialstate_y(momdp, x), x)
a = action(policy, belief)
belief = update(updater, belief, a, (xp, o))
```
The simulators use this type when they are given a `MOMDPDiscreteUpdater`, see [Simulation](@ref).
