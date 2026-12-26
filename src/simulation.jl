# In a MOMDP the agent sees x′ as well as o, but the POMDPTools simulators only pass the problem's
# observation to the updater. When the updater expects (x′, o), as `updater(::MOMDPAlphaVectorPolicy)`
# and `MOMDPDiscreteUpdater` do, simulate the equivalent POMDP instead. DisplaySimulator goes through
# StepSimulator.
const JointUpdater = DiscreteUpdater{<:POMDP_of_Discrete_MOMDP}

for Sim in (:RolloutSimulator, :HistoryRecorder, :StepSimulator)
    @eval function POMDPs.simulate(sim::$Sim, m::MOMDP, policy::Policy, up::JointUpdater, initial_belief, s)
        return simulate(sim, POMDP_of_Discrete_MOMDP(m), policy, up, given_visible_state(initial_belief, s[1]), s)
    end
    @eval function POMDPs.simulate(sim::$Sim, m::MOMDP, policy::Policy, up::MOMDPDiscreteUpdater, initial_belief, s)
        return simulate(sim, POMDP_of_Discrete_MOMDP(m), policy, up, belief_given_x(up.momdp, initial_belief, s[1]), s)
    end
end

# The initial visible state is observed too, so condition the initial belief on it
function given_visible_state(b, x)
    states = [s for s in support(b) if s[1] == x && pdf(b, s) > 0.0]
    isempty(states) && return b # inconsistent with x; leave it to the belief update to report
    probs = [pdf(b, s) for s in states]
    return SparseCat(states, probs ./ sum(probs))
end

# The same, as a `MOMDPDiscreteBelief`
function belief_given_x(m::MOMDP{X,Y}, b, x) where {X,Y}
    by = zeros(length(states_y(m)))
    for (s, prob) in joint_weights(b)
        s isa Tuple{X,Y} || throw(ArgumentError("the simulators need an initial belief over the joint state (x, y), such as `initialstate(m)`, but got one that contains $s."))
        s[1] == x && (by[stateindex_y(m, s)] += prob)
    end
    total = sum(by)
    total > 0.0 || throw(ArgumentError("the initial belief gives the initial visible state $x a probability of zero."))
    return MOMDPDiscreteBelief(x, DiscreteBelief(m, ordered_states_y(m), by ./ total))
end

function POMDPTools.BeliefUpdaters.update(up::JointUpdater, b::DiscreteBelief, a, o)
    o isa obstype(up.pomdp) || missing_visible_state_error(obstype(up.pomdp), o)
    # Taking another step rules out terminal predecessors. The upstream filter
    # normalizes the posterior, so we can zero their mass without rescaling.
    weights = b.b
    for (i, s) in enumerate(b.state_list)
        weights[i] > 0 && isterminal(up.pomdp, s) || continue
        weights === b.b && (weights = copy(b.b))
        weights[i] = 0.0
    end
    if weights !== b.b
        b = DiscreteBelief(b.pomdp, b.state_list, weights)
    end
    return invoke(update, Tuple{DiscreteUpdater,DiscreteBelief,Any,Any}, up, b, a, o)
end
