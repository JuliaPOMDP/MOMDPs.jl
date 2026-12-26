# In a MOMDP the agent sees x′ as well as o, but the POMDPTools simulators only pass the problem's
# observation to the updater. When the updater expects (x′, o), as `updater(::MOMDPAlphaVectorPolicy)`
# does, simulate the equivalent POMDP instead. DisplaySimulator goes through StepSimulator.
const JointUpdater = DiscreteUpdater{<:POMDP_of_Discrete_MOMDP}

for Sim in (:RolloutSimulator, :HistoryRecorder, :StepSimulator)
    @eval function POMDPs.simulate(sim::$Sim, m::MOMDP, policy::Policy, up::JointUpdater, initial_belief, s)
        return simulate(sim, POMDP_of_Discrete_MOMDP(m), policy, up, given_visible_state(initial_belief, s[1]), s)
    end
end

# The initial visible state is observed too, so condition the initial belief on it
function given_visible_state(b, x)
    states = [s for s in support(b) if s[1] == x && pdf(b, s) > 0.0]
    isempty(states) && return b # inconsistent with x; leave it to the belief update to report
    probs = [pdf(b, s) for s in states]
    return SparseCat(states, probs ./ sum(probs))
end

function POMDPTools.BeliefUpdaters.update(up::JointUpdater, b::DiscreteBelief, a, o)
    if !(o isa obstype(up.pomdp))
        throw(ArgumentError("""
            this updater needs the next visible state as well as the observation: call
            `update(up, b, a, (xp, o))`. Expected an observation of type $(obstype(up.pomdp)), got $(typeof(o)).
            """))
    end
    return invoke(update, Tuple{DiscreteUpdater,DiscreteBelief,Any,Any}, up, b, a, o)
end
