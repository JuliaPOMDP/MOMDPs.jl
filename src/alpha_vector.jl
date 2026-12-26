"""
    MOMDPAlphaVectorPolicy(momdp::MOMDP, alpha_vecs, action_map, vis_state_map)

Construct a policy from alpha vectors for a Mixed Observability Markov Decision Process (MOMDP).

# Arguments
- `momdp::MOMDP`: The MOMDP problem instance for which the policy is constructed.
- `alpha_vecs`: An abstract vector of alpha vectors, where each alpha vector is a vector of floats representing the value function for a particular belief state.
- `action_map`: A vector of actions corresponding to each alpha vector. Each action is associated with the alpha vector that prescribes it.
- `vis_state_map`: A vector mapping visible states to their corresponding alpha vectors, used to determine which alpha vector applies to a given state.

The `i`th alpha vector, action, and visible state belong together. An `ArgumentError` is thrown if their numbers differ,
if an alpha vector does not have one element per hidden state, or if `vis_state_map` contains something that is not a visible state.

# Fields
- `momdp::MOMDP`: The MOMDP problem instance, necessary for mapping states to locations in the alpha vectors.
- `n_states_x::Int`: The number of visible states in the MOMDP.
- `n_states_y::Int`: The number of hidden states in the MOMDP.
- `alphas::Vector{Vector{Vector{Float64}}}`: A vector (of size ``|\\mathcal{X}|``) of vectors (number of alpha vectors) of vectors (number of alpha vectors) of alpha vectors (of size ``|\\mathcal{Y}|``). This structure holds the alpha vectors for each visible state.
- `action_map::Vector{Vector{A}}`: A vector (of size |X|) of vectors of actions corresponding to the alpha vectors. Each action is associated with a specific alpha vector for a visible state.

This structure represents a policy that uses alpha vectors to determine the best action to take given a belief state in a MOMDP.
"""
struct MOMDPAlphaVectorPolicy{M<:MOMDP,A} <: Policy
    momdp::M 
    n_states_x::Int
    n_states_y::Int
    alphas::Vector{Vector{Vector{Float64}}}
    action_map::Vector{Vector{A}}
end

function MOMDPAlphaVectorPolicy(m::MOMDP{X,Y,A,O}, alpha_vecs::AbstractVector, a_map, x_map) where {X,Y,A,O}
    n_states_x = length(states_x(m))
    n_states_y = length(states_y(m))
    xs = ordered_states_x(m)
    check_policy_inputs(alpha_vecs, a_map, x_map, xs, n_states_y)

    alphas = Vector{Vector{Vector{Float64}}}(undef, n_states_x)
    action_map = Vector{Vector{A}}(undef, n_states_x)
    for (i, xi) in enumerate(xs)
        n_x_alphas = count(x -> x == xi, x_map)
        n_x_idxs = findall(x -> x == xi, x_map)
        
        alphas[i] = Vector{Vector{Float64}}(undef, n_x_alphas)
        action_map[i] = Vector{A}(undef, n_x_alphas)
        for j = 1:n_x_alphas
            alphas[i][j] = vec(alpha_vecs[n_x_idxs[j]])
            action_map[i][j] = convert(actiontype(m), a_map[n_x_idxs[j]])
        end
    end
    MOMDPAlphaVectorPolicy(m, n_states_x, n_states_y, alphas, action_map)
end

# Without these checks, alpha vectors could be dropped without notice
function check_policy_inputs(alpha_vecs, a_map, x_map, xs, n_states_y)
    if !(length(alpha_vecs) == length(a_map) == length(x_map))
        throw(ArgumentError("each alpha vector needs one action and one visible state, but got $(length(alpha_vecs)) alpha vectors, $(length(a_map)) actions, and $(length(x_map)) visible states."))
    end
    for (i, α) in enumerate(alpha_vecs)
        length(α) == n_states_y || throw(ArgumentError("alpha vector $i has length $(length(α)), but there are $n_states_y hidden states."))
    end
    for x in unique(x_map)
        any(==(x), xs) || throw(ArgumentError("$x is not a visible state of the problem, so its alpha vectors cannot be used."))
    end
end

# Assumes alpha vectors of size |Y| x (number of alpha vecs)
function MOMDPAlphaVectorPolicy(m::MOMDP, alpha_matrix::Matrix{Float64}, a_map, x_map)
    alpha_vecs = Vector{Vector{Float64}}(undef, size(alpha_matrix, 2))
    for i = 1:size(alpha_matrix, 2)
        alpha_vecs[i] = vec(alpha_matrix[:, i])
    end
    return MOMDPAlphaVectorPolicy(m, alpha_vecs, a_map, x_map)
end

"""
    updater(p::MOMDPAlphaVectorPolicy)

Return a `DiscreteUpdater` over the joint state `(x, y)` that observes `(x′, o)`, i.e. an updater
for `POMDP_of_Discrete_MOMDP(p.momdp)`. Call it as `update(up, b, a, (xp, o))`.

If `x` is tracked separately, `MOMDPDiscreteUpdater` is cheaper: it keeps a belief over `y` only.
"""
POMDPTools.Policies.updater(p::MOMDPAlphaVectorPolicy) = DiscreteUpdater(POMDP_of_Discrete_MOMDP(p.momdp))

"""
Return an iterator of alpha vector-action pairs in the policy, given a visible state.
"""
function alphapairs(p::MOMDPAlphaVectorPolicy, x)
    yt = first(states_y(p.momdp))
    x_idx = stateindex_x(p.momdp, (x, yt))
    return (p.alphas[x_idx][i] => p.action_map[x_idx][i] for i in 1:length(p.alphas[x_idx]))
end

"""
Return the alpha vectors, given a visible state.
"""
function alphavectors(p::MOMDPAlphaVectorPolicy, x)
    yt = first(states_y(p.momdp))
    x_idx = stateindex_x(p.momdp, (x, yt))
    return p.alphas[x_idx]
end

# Alpha vectors of the visible state with index `x_idx`, which must exist to evaluate the policy there
function nonempty_alphas(p::MOMDPAlphaVectorPolicy, x_idx)
    alphas = p.alphas[x_idx]
    if isempty(alphas)
        throw(ArgumentError("the policy has no alpha vectors for visible state $(ordered_states_x(p.momdp)[x_idx]), so it has no value or action there."))
    end
    return alphas
end

"""
    value(p::MOMDPAlphaVectorPolicy, b)

Calculate the value of belief state `b` for a MOMDP using alpha vectors.

This function computes the value by:
1. Marginalizing the belief over the partially observable state to get ``b(x)`` for each fully observable state ``x``
2. Computing the conditional belief ``b(y \\mid x) = b(x,y)/b(x)`` for each ``x``
3. Finding the maximum dot product between ``b(y \\mid x)`` and the alpha vectors for each ``x``
4. Summing ``b(x) \\cdot V(x, b(y \\mid x))`` over all ``x`` to get the total value

# Arguments
- `p::MOMDPAlphaVectorPolicy`: The alpha vector policy
- `b`: The belief state over the joint state space (x,y)

# Returns
- The value of the belief state

# Notes
This is not the most efficient way to get a value if we are operating in a true MOMDP framework. However, this keeps the structure of the code similar to the POMDPs.jl framework.
"""
function POMDPTools.Policies.value(p::MOMDPAlphaVectorPolicy, b)
    # V(x, b_{y|x}) = 1/b_{x}(x) * max α ⋅ b(x, ⋅), so b_{x}(x) cancels in ∑ b_{x}(x) V(x, b_{y|x})
    # and the unnormalized columns can be used directly.
    bxy = beliefmat(p, b)
    V = 0.0
    for (x_idx, col) in enumerate(eachcol(bxy))
        any(>(0.0), col) || continue
        V += maximum(dot(col, α) for α in nonempty_alphas(p, x_idx))
    end
    return V
end

# |Y| × |X| matrix of joint belief probabilities
function beliefmat(p::MOMDPAlphaVectorPolicy, b)
    bxy = zeros(p.n_states_y, p.n_states_x)
    for (s, prob) in joint_weights(b)
        prob > 0.0 || continue
        bxy[stateindex_y(p.momdp, s), stateindex_x(p.momdp, s)] += prob
    end
    return bxy
end
joint_weights(b) = weighted_iterator(b)
joint_weights(b::DiscreteBelief) = zip(b.state_list, b.b) # avoids a stateindex call per state

"""
    value(p::MOMDPAlphaVectorPolicy, b, x)

Calculate the value of the belief `b` over the hidden states, given the known visible state `x`.

# Arguments
- `p::MOMDPAlphaVectorPolicy`: The alpha vector policy
- `b`: The belief distribution over hidden states `y`
- `x`: The known visible state

# Returns
- The value ``\\max_{α ∈ Γ(x)} α ⋅ b``

Use `value(p, b)` for a belief over the joint state `(x, y)`.
"""
function POMDPTools.Policies.value(p::MOMDPAlphaVectorPolicy, b, x)
    by = beliefvec_y(p.momdp, p.n_states_y, b)
    return maximum(dot(by, α) for α in nonempty_alphas(p, stateindex_x(p.momdp, x)))
end

"""
    action(p::MOMDPAlphaVectorPolicy, b)

Return the action prescribed by the MOMDP alpha-vector policy `p` for the belief `b`
over the joint state space (x, y).

# Heuristic
1. Find the visible state `x` with the largest probability mass in `b`.
2. Form the conditional distribution over `y` given that `x`.
3. Among the alpha-vectors in `p.alphas[x]`, pick the one with the largest dot product 
   with that conditional distribution.
4. Return the action associated with that alpha-vector.

# Notes

- **When ``b`` is not a pure distribution over a single ``x``:** Typically in a MOMDP, 
  we assume ``x`` (the "visible" state) is **fully** observed at runtime, so the 
  belief over ``(x, y)`` will place essentially all its probability mass on a 
  single ``x``. In that case, the above steps are effectively picking the single 
  ``x`` that we actually observed.
  
  If you are operating in a true MOMDP framework, you can implement a custom action function
  that takes in the visible state ``x`` and the conditional distribution over ``y`` given ``x``.
  While this would result in the same action as the heuristic above, it will be more
  efficient.
  E.g.: 
  ```julia
  # If ``x`` is known exactly at runtime and we have a distribution only over ``y``:
  function action(p::MOMDPAlphaVectorPolicy, x, by)
      x_idx = stateindex_x(p.momdp, x)
      # pick the alpha-vector among p.alphas[x_idx] that maximizes dot(alpha, by)
      ...
  end
  ```

- **In case your solver or simulator still gives a multi-modal distribution 
  over different ``x``** (which can happen in generic POMDP frameworks), the code 
  here picks the ``x`` that has the largest total probability mass in the belief. 
  While this heuristic might be sufficient for some problems, we recommend implementing
  a custom action function that performs a one-step lookahead using the `value` function.
"""
function POMDPTools.Policies.action(p::MOMDPAlphaVectorPolicy, b)
    # 1) Identify which x has the maximum mass in b
    bxy = beliefmat(p, b)
    best_x_idx = argmax(vec(sum(bxy, dims=1)))

    # 2) Unnormalized conditional distribution over y for that x. Scaling does not change which
    # alpha vector is best.
    by_vec = view(bxy, :, best_x_idx)

    # 3) Among alpha-vectors for best_x_idx, pick the one with max dot product with by_vec
    best_dot = -Inf
    best_dot_idx = 1
    for (i, α) in enumerate(nonempty_alphas(p, best_x_idx))
        val = dot(α, by_vec)
        if val > best_dot
            best_dot = val
            best_dot_idx = i
        end
    end

    # 4) Return the action associated with that alpha vector
    return p.action_map[best_x_idx][best_dot_idx]
end

"""
    action(p::MOMDPAlphaVectorPolicy, b, x)

Return the action prescribed by the MOMDP alpha-vector policy `p` for the belief `b`
over the hidden states, given the known visible state `x`.

# Arguments
- `p::MOMDPAlphaVectorPolicy`: The alpha vector policy
- `b`: The belief distribution over hidden states `y`
- `x`: The known visible state

# Returns
- The action for the given visible state and belief over hidden states

# Description
This function assumes the visible state `x` is fully observed and known. It:
1. Converts the belief `b` to a vector representation over hidden states
2. Among all alpha vectors associated with visible state `x`, finds the one with 
   the maximum dot product with the belief vector
3. Returns the action associated with that optimal alpha vector

This is more efficient than the version without explicit `x` when the visible state
is known at runtime, as it avoids the need to infer `x` from the belief distribution.
"""
function POMDPTools.Policies.action(p::MOMDPAlphaVectorPolicy, b, x)
    x_idx = stateindex_x(p.momdp, x)
    by_vec = beliefvec_y(p.momdp, p.n_states_y, b)

    best_dot = -Inf
    best_dot_idx = 1
    for (i, α) in enumerate(nonempty_alphas(p, x_idx))
        val = dot(α, by_vec)
        if val > best_dot
            best_dot = val
            best_dot_idx = i
        end
    end
    return p.action_map[x_idx][best_dot_idx]
end

"""
    actionvalues(p::MOMDPAlphaVectorPolicy, b, x)

Compute the action values (Q-values) for all actions given a belief `b` over hidden 
states and a known visible state `x`.

# Arguments
- `p::MOMDPAlphaVectorPolicy`: The alpha vector policy
- `b`: The belief distribution over hidden states `y`  
- `x`: The known visible state

# Returns
- A vector of action values where the ith element is the Q-value for the action with
  `actionindex` `i`

# Description
This function performs a one-step lookahead. For each action `a`, it adds the expected
immediate reward to the discounted expected value of the updated belief, summed over the
possible next visible states `x′` and observations `o`:

``Q(x, b, a) = ∑_y b(y) R(x, y, a) + γ ∑_{x′, o} \\max_{α ∈ Γ(x′)} ∑_{y′} α(y′) p(x′, y′, o ∣ x, b, a)``

Terminal states have value 0: they contribute no reward, and the alpha vectors are not used for
them. If `reward(m, s, a)` is not defined, ``R`` is the expected value of `reward(m, s, a, sp, o)`.

Requires `obsindex` to be defined for the problem.
"""
function POMDPTools.Policies.actionvalues(p::MOMDPAlphaVectorPolicy, b, x)
    m = p.momdp
    γ = discount(m)
    acts = ordered_actions(m)
    no = length(observations(m))
    qa = zeros(length(acts))
    b_y = beliefvec_y(m, p.n_states_y, b)
    ys = ordered_states_y(m)
    for (ai, a) in enumerate(acts)
        # joint[x′][y′, o] = p(x′, y′, o | x, b, a). V is positively homogeneous, so the
        # unnormalized columns can be used directly: p(x′,o) V(x′, b′) = max_α α ⋅ joint[x′][:, o]
        joint = Dict{Int,Matrix{Float64}}()
        for (y, by) in zip(ys, b_y)
            by == 0.0 && continue
            s = (x, y)
            isterminal(m, s) && continue
            qa[ai] += by * expected_reward(m, s, a)
            for (xp, px) in weighted_iterator(transition_x(m, s, a))
                px == 0.0 && continue
                J = get!(() -> zeros(p.n_states_y, no), joint, stateindex_x(m, xp))
                for (yp, py) in weighted_iterator(transition_y(m, s, a, xp))
                    py == 0.0 && continue
                    sp = (xp, yp)
                    isterminal(m, sp) && continue
                    ypi = stateindex_y(m, sp)
                    for (o, po) in weighted_iterator(observation(m, s, a, sp))
                        po == 0.0 && continue
                        J[ypi, obsindex(m, o)] += by * px * py * po
                    end
                end
            end
        end
        for (xpi, J) in joint, col in eachcol(J)
            any(>(0.0), col) || continue
            qa[ai] += γ * maximum(dot(col, α) for α in nonempty_alphas(p, xpi))
        end
    end
    return qa
end

"""
    beliefvec_y(m::MOMDP, n_states::Int, b)

Convert a belief distribution `b` over hidden states to a vector representation suitable 
for dot product operations with alpha vectors in a MOMDP.

# Arguments
- `m::MOMDP`: The MOMDP problem instance
- `n_states_y::Int`: The number of hidden states in the MOMDP
- `b`: The belief distribution over hidden states (supports various belief types)

# Returns
- A vector of length `n_states_y` where element `i` represents the probability of hidden state `i`

# Supported Belief Types
- `AbstractVector`: Returns the vector directly (with length assertion)
- `DiscreteBelief`: Returns the underlying probability vector
- Any other distribution over hidden states that supports `support` and `pdf`, e.g. `SparseCat`,
  `Deterministic`, or `Uniform`

A belief over the joint state `(x, y)` is rejected with an `ArgumentError`.

This function is used internally by alpha vector policies to convert belief distributions
into the vector format required for computing dot products with alpha vectors.
"""
function beliefvec_y end

function beliefvec_y(m::MOMDP, n_states_y, b)
    b′ = zeros(n_states_y)
    for (y, prob) in weighted_iterator(b)
        is_joint_state(m, y) && joint_belief_error()
        b′[stateindex_y(m, y)] += prob
    end
    return b′
end
function beliefvec_y(m::MOMDP, n_states_y, b::AbstractVector)
    @assert length(b) == n_states_y
    return b
end
function beliefvec_y(m::MOMDP, n_states_y, b::DiscreteBelief)
    length(b) == n_states_y || joint_belief_error()
    return b.b
end

# Whether `s` is a joint state (x, y) rather than a hidden state y
is_joint_state(::MOMDP{X,Y}, s) where {X,Y} = s isa Tuple{X,Y} && !(s isa Y)

joint_belief_error() = throw(ArgumentError("expected a belief over the hidden states y, but got one over a different space, such as the joint state (x, y). To evaluate a policy at a joint belief, call the method without `x`, e.g. `value(p, b)`."))
