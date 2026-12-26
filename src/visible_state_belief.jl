"""
    MOMDPDiscreteBelief(x, b::DiscreteBelief)

A belief for a MOMDP: the known visible state `x` together with a belief `b` over the hidden states.

`MOMDPDiscreteUpdater` uses this type when the visible state has to be carried along with the belief,
as in the POMDPTools simulators. Create one with `initialize_belief(up, b_y, x)`, and update it with
`update(up, b, a, (xp, o))`.

It is a distribution over the joint state `(x, y)`, so it supports `pdf`, `support`, `rand`, and `mode`.

# Fields
- `x`: The known visible state
- `b::DiscreteBelief`: The belief over the hidden states `y`
"""
struct MOMDPDiscreteBelief{X,B<:DiscreteBelief}
    x::X
    b::B
end

POMDPs.pdf(b::MOMDPDiscreteBelief, s) = s[1] == b.x ? pdf(b.b, s[2]) : 0.0
POMDPs.support(b::MOMDPDiscreteBelief) = [(b.x, y) for y in b.b.state_list]
POMDPTools.weighted_iterator(b::MOMDPDiscreteBelief) = ((b.x, y) => p for (y, p) in zip(b.b.state_list, b.b.b))
POMDPs.mode(b::MOMDPDiscreteBelief) = (b.x, mode(b.b))
Base.rand(rng::AbstractRNG, b::MOMDPDiscreteBelief) = (b.x, rand(rng, b.b))

Base.:(==)(b1::MOMDPDiscreteBelief, b2::MOMDPDiscreteBelief) = b1.x == b2.x && b1.b == b2.b
Base.hash(b::MOMDPDiscreteBelief, h::UInt) = hash(b.b, hash(b.x, h))

"""
    initialize_belief(bu::MOMDPDiscreteUpdater, dist, x)

Return a [`MOMDPDiscreteBelief`](@ref) with the known visible state `x` and the distribution `dist`
over the hidden states, e.g. `initialize_belief(bu, initialstate_y(momdp, x), x)`.
"""
POMDPTools.BeliefUpdaters.initialize_belief(bu::MOMDPDiscreteUpdater, dist, x) = MOMDPDiscreteBelief(x, initialize_belief(bu, dist))
POMDPTools.BeliefUpdaters.initialize_belief(::MOMDPDiscreteUpdater, b::MOMDPDiscreteBelief) = b
POMDPTools.BeliefUpdaters.initialize_belief(::MOMDPDiscreteUpdater, ::MOMDPDiscreteBelief, x) =
    throw(ArgumentError("a MOMDPDiscreteBelief already includes the visible state x: call `initialize_belief(up, b)`."))

"""
    update(bu::MOMDPDiscreteUpdater, b::MOMDPDiscreteBelief, a, o)

Update a belief that includes the visible state. The observation `o` is the tuple `(xp, o)` of the
next visible state and the observation, as in [`POMDP_of_Discrete_MOMDP`](@ref).
"""
function POMDPTools.BeliefUpdaters.update(bu::MOMDPDiscreteUpdater{<:MOMDP{X,Y,A,O}}, b::MOMDPDiscreteBelief, a, o) where {X,Y,A,O}
    o isa Tuple{X,O} || missing_visible_state_error(Tuple{X,O}, o)
    xp, obs = o
    return MOMDPDiscreteBelief(xp, update(bu, b.b, a, obs, b.x, xp))
end

# `b` already holds the visible state, so passing `x` as well is a mistake
POMDPTools.BeliefUpdaters.update(::MOMDPDiscreteUpdater, ::MOMDPDiscreteBelief, a, o, x, xp) =
    throw(ArgumentError("a MOMDPDiscreteBelief already includes the visible state x: call `update(up, b, a, (xp, o))`."))

POMDPTools.Policies.value(p::MOMDPAlphaVectorPolicy, b::MOMDPDiscreteBelief) = value(p, b.b, b.x)
POMDPTools.Policies.action(p::MOMDPAlphaVectorPolicy, b::MOMDPDiscreteBelief) = action(p, b.b, b.x)
POMDPTools.Policies.actionvalues(p::MOMDPAlphaVectorPolicy, b::MOMDPDiscreteBelief) = actionvalues(p, b.b, b.x)

missing_visible_state_error(expected, o) = throw(ArgumentError("""
    this updater needs the next visible state as well as the observation: call
    `update(up, b, a, (xp, o))`. Expected an observation of type $expected, got $(typeof(o)).
    """))
