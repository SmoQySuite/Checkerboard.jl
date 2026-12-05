@doc raw"""
    CheckerboardMatrix{T<:Union{AbstractFloat, Complex{<:AbstractFloat}}}

A type to represent a checkerboard decomposition matrix.

# Fields

- `transposed::Bool`: If the checkerboard matrix is transposed.
- `inverted::Bool`: If the checkerboard matrix is inverted.
- `Nsites::Int`: Number of sites/orbitals in lattice.
- `Nneighbors::Int`: Number of neighbors.
- `Ncolors::Int`: Number of checkerboard colors/groups.
- `neighbor_table::Matrix{Int}`: Neighbor table represented by a `(2,Nneighbors)` dimension matrix, where each column contains a pair of neighboring sites.
- `coshΔτt::Vector{T}`: The ``\cosh(\Delta\tau t)`` values.
- `sinhΔτt::Vector{T}`: The ``\sinh(\Delta\tau t)`` values.
- `perm::Vector{Int}`: The checkerboard permutation order relative to the ordering of the original neighbor table.
- `inv_perm::Vector{Int}`: Inverse permutation of `perm`.
- `colors::Matrix{Int}`: The bounds of each checkerboard color/group in `neighbor_table`.
"""
struct CheckerboardMatrix{T<:AbstractField}
    
    "Is checkerboard matrix transposed."
    transposed::Bool

    "Is checkerboard matrix inverted."
    inverted::Bool

    "Number of sites in lattice/dimension of checkerboard matrix."
    Nsites::Int

    "Number of neighbors."
    Nneighbors::Int

    "Number of checkerboard colors/groups."
    Ncolors::Int

    "Neighbor table represented by a `(2,Nneighbors)` dimensional matrix, 
    where each column contains a pair of neighboring sites."
    neighbor_table::Matrix{Int}

    "The ``\\cosh(\\Delta\\tau t)`` values."
    coshΔτt::Vector{T}

    "The ``\\sinh(\\Delta\\tau t)`` values."
    sinhΔτt::Vector{T}

    "The checkerboard permutation order relative to the ordering of the original neighbor table."
    perm::Vector{Int}

    "Inverse permutation of `perm` field."
    inv_perm::Vector{Int}

    "The bounds of each checkerboard color/group in `neighbor_table`."
    colors::Matrix{Int}
end

@doc raw"""
    CheckerboardMatrix(
        # ARGUMENTS
        neighbor_table::Matrix{Int},
        t::AbstractVector{T},
        Δτ::E;
        # KEYWORD ARGUMENTS
        transposed::Bool=false,
        inverted::Bool=false,
        Nsites::Int=maximum(neighbor_table)
    ) where {T<:Number, E<:AbstractFloat}

Given a `neighbor_table` along with the corresponding hopping amplitudes `t` and discretization
in imaginary time `Δτ`, construct an instance of the type `CheckerboardMatrix`.

The matrix element type is `float(T)`, so integer hopping amplitudes give a `Float64` matrix
and `Complex{Int}` amplitudes give a `ComplexF64` matrix. To construct a complex checkerboard
matrix from real initial hopping amplitudes, for instance because later updates will be complex,
pass `complex(t)`.

The keyword argument `Nsites` sets the dimension of the checkerboard matrix. It defaults to the
largest site index appearing in `neighbor_table`, and needs to be specified explicitly if the
highest-numbered sites have no bonds. An `ArgumentError` is thrown if `Nsites` is smaller than
the largest site index in `neighbor_table`.
"""
function CheckerboardMatrix(
    # ARGUMENTS
    neighbor_table::Matrix{Int},
    t::AbstractVector{T},
    Δτ::E;
    # KEYWORD ARGUMENTS
    transposed::Bool=false,
    inverted::Bool=false,
    Nsites::Int=maximum(neighbor_table)
) where {T<:Number, E<:AbstractFloat}

    Nsites >= maximum(neighbor_table) || throw(ArgumentError(
        "Nsites = $Nsites is smaller than the largest site index $(maximum(neighbor_table)) in neighbor_table."
    ))

    nt           = deepcopy(neighbor_table)
    perm, colors = checkerboard_decomposition!(nt)
    inv_perm     = invperm(perm)
    Nneighbors   = size(nt,2)
    Ncolors      = size(colors,2)
    coshΔτt      = zeros(float(T),Nneighbors)
    sinhΔτt      = zeros(float(T),Nneighbors)
    update!(coshΔτt, sinhΔτt, t, perm, Δτ)

    return CheckerboardMatrix{float(T)}(transposed, inverted, Nsites, Nneighbors, Ncolors, nt, coshΔτt, sinhΔτt, perm, inv_perm, colors)
end

@doc raw"""
    CheckerboardMatrix(
        # ARGUMENTS
        Γ::CheckerboardMatrix{T};
        # KEYWORD ARGUMENTS
        transposed::Bool = Γ.transposed,
        inverted::Bool   = Γ.inverted,
        new_matrix::Bool = false
    ) where {T}

Construct a new instance of `CheckerboardMatrix` based on a current instance `Γ` of `CheckerboardMatrix`.
If `new_matrix=true` then allocate new `coshΔτt` and `sinhΔτt` arrays.
"""
function CheckerboardMatrix(
    # ARGUMENTS
    Γ::CheckerboardMatrix{T};
    # KEYWORD ARGUMENTS
    transposed::Bool = Γ.transposed,
    inverted::Bool   = Γ.inverted,
    new_matrix::Bool = false
) where {T}

    (; Nsites, Nneighbors, Ncolors, neighbor_table, perm, inv_perm, colors) = Γ

    if new_matrix
        coshΔτt = similar(Γ.coshΔτt)
        sinhΔτt = similar(Γ.sinhΔτt)
        copyto!(coshΔτt, Γ.coshΔτt)
        copyto!(sinhΔτt, Γ.sinhΔτt)
    else
        coshΔτt = Γ.coshΔτt
        sinhΔτt = Γ.sinhΔτt
    end

    return CheckerboardMatrix{T}(transposed, inverted, Nsites, Nneighbors, Ncolors, neighbor_table, coshΔτt, sinhΔτt, perm, inv_perm, colors)
end

@doc raw"""
    checkerboard_matrices(
        # ARGUMENTS
        neighbor_table::Matrix{Int},
        t::AbstractMatrix{T},
        Δτ::E;
        # KEYWORD ARGUMENTS
        transposed::Bool=false,
        inverted::Bool=false,
        Nsites::Int=maximum(neighbor_table)
    ) where {T<:Number, E<:AbstractFloat}

Return a vector of `CheckerboardMatrix`, one for each column of `t`, all sharing the same `neighbor_table`.
See [`CheckerboardMatrix`](@ref) for the matrix element type and the meaning of the `Nsites` keyword argument.
"""
function checkerboard_matrices(
    # ARGUMENTS
    neighbor_table::Matrix{Int},
    t::AbstractMatrix{T},
    Δτ::E;
    # KEYWORD ARGUMENTS
    transposed::Bool=false,
    inverted::Bool=false,
    Nsites::Int=maximum(neighbor_table)
) where {T<:Number, E<:AbstractFloat}

    @assert size(t,1) == size(neighbor_table,2)

    # number of checkerboard matrices to construct
    L = size(t,2)

    # declare empty vector of checkerboard matrices
    Γs = CheckerboardMatrix{float(T)}[]

    # declare initial checkerboard matrix
    t₁ = @view t[:,1]
    Γ₁ = CheckerboardMatrix(neighbor_table, t₁, Δτ, transposed=transposed, inverted=inverted, Nsites=Nsites)

    # add first checkerboard matrix to vector
    push!(Γs, Γ₁)

    # add the rest of the checkerboard matrices to vector
    for l in 2:L
        
        # construct next checkerboard matrix
        Γₗ = CheckerboardMatrix(Γ₁, new_matrix=true)
        tₗ = @view t[:,l]
        update!(Γₗ, tₗ, Δτ)

        # add new checkerboard matrix to vector
        push!(Γs, Γₗ)
    end

    return Γs
end

@doc raw"""
    update!(
        Γ::CheckerboardMatrix{T}, t::AbstractVector{<:Number}, Δτ::E
    ) where {T<:AbstractField, E<:AbstractFloat}

Update the `CheckerboardMatrix` based on new hopping parameters `t` and discretization in imaginary time `Δτ`.
The hopping parameters are converted to the element type `T` of `Γ`, so for instance real `t` may be used to
update a complex `Γ`. An `ArgumentError` is thrown if `Γ` is real and `t` is complex, and a `DimensionMismatch`
is thrown if the length of `t` does not equal the number of neighbors.
"""
function update!(
    Γ::CheckerboardMatrix{T}, t::AbstractVector{<:Number}, Δτ::E
) where {T<:AbstractField, E<:AbstractFloat}

    (; coshΔτt, sinhΔτt, perm) = Γ
    update!(coshΔτt, sinhΔτt, t, perm, Δτ)

    return nothing
end

@doc raw"""
    update!(
        Γs::AbstractVector{CheckerboardMatrix{T}}, t::AbstractMatrix{<:Number}, Δτ::E
    ) where {T<:AbstractField, E<:AbstractFloat}

Update a vector of `CheckerboardMatrix` based on new hopping parameters `t` and discretization in imaginary time `Δτ`,
where column `l` of `t` is used to update `Γs[l]`. The hopping parameters are converted in the same way as
for the single-matrix method `update!(Γ, t, Δτ)`.
"""
function update!(
    Γs::AbstractVector{CheckerboardMatrix{T}}, t::AbstractMatrix{<:Number}, Δτ::E
) where {T<:AbstractField, E<:AbstractFloat}

    @assert length(Γs) == size(t,2)
    @assert Γs[1].Nneighbors == size(t,1)

    for l in eachindex(Γs)
        Γₗ = Γs[l]
        tₗ = @view t[:,l]
        update!(Γₗ, tₗ, Δτ)
    end

    return nothing
end

update!(Γ; t, Δτ) = update!(Γ, t, Δτ)

@doc raw"""
    update!(
        coshΔτt::AbstractVector{T}, sinhΔτt::AbstractVector{T}, t::AbstractVector{<:Number},
        perm::AbstractVector{Int}, Δτ::E
    ) where {T<:AbstractField, E<:AbstractFloat}

Update the `coshΔτt` and `sinhΔτt` associated with a checkerboard decomposition based on new hopping parameters
`t` and discretization in imaginary time `Δτ`. The results are converted to the element type `T`.
An `ArgumentError` is thrown if `T` is real and `t` is complex, and a `DimensionMismatch` is thrown if the
length of `t` does not equal the length of `perm`.
"""
function update!(
    coshΔτt::AbstractVector{T}, sinhΔτt::AbstractVector{T}, t::AbstractVector{<:Number},
    perm::AbstractVector{Int}, Δτ::E
) where {T<:AbstractField, E<:AbstractFloat}

    length(t) == length(perm) || throw(DimensionMismatch(
        "length of t, $(length(t)), does not match the number of neighbors $(length(perm))."
    ))
    (T <: Real && eltype(t) <: Complex) && throw(ArgumentError(
        "cannot update a real checkerboard matrix with complex hopping amplitudes."
    ))

    @views @. coshΔτt = cosh(Δτ*abs(t[perm]))
    @views @. sinhΔτt = sign(conj(t[perm]))*sinh(Δτ*abs(t[perm]))

    return nothing
end

update!(; coshΔτt, sinhΔτt, t, perm, Δτ) = update!(coshΔτt, sinhΔτt, t, perm, Δτ)


# Check that `u` is large enough to be multiplied by `Γ` from the left (`Γ⋅u`) or right (`u⋅Γ`).
# The multiplication kernels use `@inbounds`, so this check protects against out-of-bounds memory access.
function _check_lmul_dims(Γ::CheckerboardMatrix, u::AbstractVecOrMat)
    size(u,1) >= Γ.Nsites || throw(DimensionMismatch(
        "first dimension of array, $(size(u,1)), is smaller than checkerboard matrix dimension $(Γ.Nsites)."
    ))
    return nothing
end

function _check_rmul_dims(Γ::CheckerboardMatrix, u::AbstractMatrix)
    size(u,2) >= Γ.Nsites || throw(DimensionMismatch(
        "second dimension of array, $(size(u,2)), is smaller than checkerboard matrix dimension $(Γ.Nsites)."
    ))
    return nothing
end

# Check that `dest` and `src` represent the same checkerboard decomposition with the same
# transposed/inverted flags, so that copying `coshΔτt` and `sinhΔτt` makes `dest` equal `src`.
function _check_same_structure(dest::CheckerboardMatrix, src::CheckerboardMatrix)
    (dest.transposed == src.transposed && dest.inverted == src.inverted) || throw(ArgumentError(
        "cannot copy a CheckerboardMatrix with (transposed, inverted) = ($(src.transposed), $(src.inverted)) " *
        "into one with ($(dest.transposed), $(dest.inverted))."
    ))
    dest.Nsites == src.Nsites || throw(DimensionMismatch(
        "Nsites of dest, $(dest.Nsites), does not match Nsites of src, $(src.Nsites)."
    ))
    dest.Nneighbors == src.Nneighbors || throw(DimensionMismatch(
        "Nneighbors of dest, $(dest.Nneighbors), does not match Nneighbors of src, $(src.Nneighbors)."
    ))
    # `===` fast path covers matrices sharing arrays, e.g. those from `checkerboard_matrices`
    same = (dest.neighbor_table === src.neighbor_table || dest.neighbor_table == src.neighbor_table) &&
           (dest.perm === src.perm || dest.perm == src.perm) &&
           (dest.colors === src.colors || dest.colors == src.colors)
    same || throw(ArgumentError("dest and src do not share the same checkerboard decomposition."))
    return nothing
end


#########################
## OVERLOADING METHODS ##
#########################

@doc raw"""
    eltype(Γ::CheckerboardMatrix{T}) where {T}

Return the matrix element type `T` of checkerboard decomposition `Γ`.
"""
eltype(Γ::CheckerboardMatrix{T}) where {T} = T

@doc raw"""
    size(Γ::CheckerboardMatrix)
    
    size(Γ::CheckerboardMatrix, dim::Int)

Return the dimensions of the checkerboard decomposition matrix `Γ`.
As with a standard `Matrix`, `size(Γ, dim)` returns `1` for `dim > 2`.
"""
size(Γ::CheckerboardMatrix) = (Γ.Nsites, Γ.Nsites)
function size(Γ::CheckerboardMatrix, dim::Int)
    dim >= 1 || throw(ArgumentError("dimension out of range"))
    return dim <= 2 ? Γ.Nsites : 1
end


@doc raw"""
    transpose(Γ::CheckerboardMatrix{<:Real})

Return the transpose of a real checkerboard matrix `Γ`, which is identical to its adjoint.

Throws an `ArgumentError` if `Γ` is complex, since only the adjoint is supported in that case;
use [`adjoint`](@ref) instead.
"""
transpose(Γ::CheckerboardMatrix{<:Real}) = adjoint(Γ)

transpose(::CheckerboardMatrix{<:Complex}) = throw(ArgumentError(
    "transpose is not supported for a complex CheckerboardMatrix; use adjoint instead."
))


@doc raw"""
    adjoint(Γ::CheckerboardMatrix)

Return the adjoint (conjugate transpose) of the checkerboard matrix `Γ`.
"""
adjoint(Γ::CheckerboardMatrix) = CheckerboardMatrix(Γ, transposed = !Γ.transposed, inverted = Γ.inverted)


@doc raw"""
    inv(Γ::CheckerboardMatrix)

Return the inverse of the checkerboard matrix `Γ`.
"""
inv(Γ::CheckerboardMatrix) = CheckerboardMatrix(Γ, transposed = Γ.transposed, inverted = !Γ.inverted)


@doc raw"""
    copyto!(dest::CheckerboardMatrix, src::CheckerboardMatrix)

Copy the ``\cosh(\Delta\tau t)`` and ``\sinh(\Delta\tau t)`` values of `src` into `dest`, so that `dest`
represents the same matrix as `src`. Returns `dest`.

Both matrices must share the same checkerboard decomposition and the same `transposed` and `inverted`
flags, otherwise an `ArgumentError` or `DimensionMismatch` is thrown. A real `src` may be copied into
a complex `dest`, but copying a complex `src` into a real `dest` throws an `ArgumentError`, even if
the values of `src` happen to be real.

Note that `dest` may share its arrays with other matrices, for example ones created by
[`adjoint`](@ref), [`inv`](@ref), or `CheckerboardMatrix(Γ; new_matrix=false)`. Those matrices are
updated too.
"""
function copyto!(dest::CheckerboardMatrix{T}, src::CheckerboardMatrix{S}) where {T<:AbstractField, S<:AbstractField}

    (T <: Real && S <: Complex) && throw(ArgumentError(
        "cannot copy a complex CheckerboardMatrix{$S} into a real CheckerboardMatrix{$T}."
    ))
    _check_same_structure(dest, src)
    copyto!(dest.coshΔτt, src.coshΔτt)
    copyto!(dest.sinhΔτt, src.sinhΔτt)

    return dest
end

@doc raw"""
    copyto!(A::AbstractMatrix, Γ::CheckerboardMatrix)

Write the dense matrix represented by the checkerboard matrix `Γ` into `A`. Returns `A`.
A real `Γ` may be written into a complex `A`, but writing a complex `Γ` into a real `A` throws an
`ArgumentError`. A `DimensionMismatch` is thrown if `size(A) != size(Γ)`.
"""
function copyto!(A::AbstractMatrix{S}, Γ::CheckerboardMatrix{T}) where {S<:Number, T<:AbstractField}

    (S <: Real && T <: Complex) && throw(ArgumentError(
        "cannot copy a complex CheckerboardMatrix{$T} into a real matrix with element type $S."
    ))
    size(A) == size(Γ) || throw(DimensionMismatch(
        "size of A, $(size(A)), does not match size of checkerboard matrix, $(size(Γ))."
    ))
    copyto!(A, I)
    lmul!(Γ, A)

    return A
end


@doc raw"""
    mul!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat)

Evaluate the matrix-vector or matrix-matrix product `u=Γ⋅v`.
Returns `u`.
"""
function mul!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat)

    copyto!(u, v)
    lmul!(Γ, u)

    return u
end

@doc raw"""
    mul!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat, color::Int)

Evaluate the matrix-vector or matrix-matrix product `u=Γ[c]⋅v` where `Γ[c]` is the matrix
associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function mul!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat, color::Int)

    copyto!(u, v)
    lmul!(Γ, u, color)

    return u
end

@doc raw"""
    mul!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix)

Evaluate the matrix-matrix product `u=v⋅Γ`.
Returns `u`.
"""
function mul!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix)

    copyto!(u, v)
    rmul!(u, Γ)

    return u
end

@doc raw"""
    mul!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

Evaluate the matrix-matrix product `u=v⋅Γ[c]` where `Γ[c]` is the matrix
associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function mul!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

    copyto!(u, v)
    rmul!(u, Γ, color)

    return u
end


@doc raw"""
    lmul!(Γ::CheckerboardMatrix, u::AbstractVecOrMat)

Evaluate in-place the matrix-vector or matrix-matrix product `u=Γ⋅u`, where `u` gets over-written.
Returns `u`.
"""
function lmul!(Γ::CheckerboardMatrix, u::AbstractVecOrMat)

    _check_lmul_dims(Γ, u)
    (; transposed, inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_lmul!(u, neighbor_table, coshΔτt, sinhΔτt, colors, transposed=transposed, inverted=inverted)

    return u
end

@doc raw"""
    lmul!(Γ::CheckerboardMatrix, u::AbstractVecOrMat, color::Int)

Evaluate in-place the matrix-vector or matrix-matrix product `u=Γ[c]⋅u`, where `Γ[c]` is the matrix
associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function lmul!(Γ::CheckerboardMatrix, u::AbstractVecOrMat, color::Int)

    _check_lmul_dims(Γ, u)
    (; inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_color_lmul!(u, color, neighbor_table, coshΔτt, sinhΔτt, colors, inverted=inverted)

    return u
end


@doc raw"""
    rmul!(u::AbstractMatrix, Γ::CheckerboardMatrix)

Evaluate in-place the matrix-matrix product `u=u⋅Γ`, where `u` gets over-written.
Returns `u`.
"""
function rmul!(u::AbstractMatrix, Γ::CheckerboardMatrix)

    _check_rmul_dims(Γ, u)
    (; transposed, inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_rmul!(u, neighbor_table, coshΔτt, sinhΔτt, colors, transposed=transposed, inverted=inverted)

    return u
end

@doc raw"""
    rmul!(u::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

Evaluate in-place the matrix-matrix product `u=u⋅Γ[c]`, where `Γ[c]` is the
matrix associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function rmul!(u::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

    _check_rmul_dims(Γ, u)
    (; inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_color_rmul!(u, color, neighbor_table, coshΔτt, sinhΔτt, colors, inverted=inverted)

    return u
end


@doc raw"""
    ldiv!(Γ::CheckerboardMatrix, v::AbstractVecOrMat)

Evaluate in-place the matrix-vector or matrix-matrix product `v=Γ⁻¹⋅v`.
Returns `v`.
"""
function ldiv!(Γ::CheckerboardMatrix, v::AbstractVecOrMat)

    _check_lmul_dims(Γ, v)
    (; transposed, inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_lmul!(v, neighbor_table, coshΔτt, sinhΔτt, colors, transposed=transposed, inverted=!inverted)

    return v
end

@doc raw"""
    ldiv!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat)

Evaluate the matrix-vector or matrix-matrix product `u=Γ⁻¹⋅v`.
Returns `u`.
"""
function ldiv!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat)

    copyto!(u,v)
    ldiv!(Γ, u)

    return u
end

@doc raw"""
    ldiv!(Γ::CheckerboardMatrix, v::AbstractVecOrMat, color::Int)

Evaluate in-place the matrix-vector or matrix-matrix product `v=Γ⁻¹[c]⋅v` where `Γ⁻¹[c]` is the inverse
of the matrix associated with the `color` checkerboard color matrix.
Returns `v`.
"""
function ldiv!(Γ::CheckerboardMatrix, v::AbstractVecOrMat, color::Int)

    _check_lmul_dims(Γ, v)
    (; inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_color_lmul!(v, color, neighbor_table, coshΔτt, sinhΔτt, colors, inverted=!inverted)

    return v
end

@doc raw"""
    ldiv!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat, color::Int)

Evaluate the matrix-vector or matrix-matrix product `u=Γ⁻¹[c]⋅v` where `Γ⁻¹[c]` is the inverse of the
matrix associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function ldiv!(u::AbstractVecOrMat, Γ::CheckerboardMatrix, v::AbstractVecOrMat, color::Int)

    copyto!(u,v)
    ldiv!(Γ, u, color)

    return u
end


@doc raw"""
    rdiv!(u::AbstractMatrix, Γ::CheckerboardMatrix)

Evaluate in-place the matrix-matrix product `u=u⋅Γ⁻¹`, where `u` gets over-written.
Returns `u`.
"""
function rdiv!(u::AbstractMatrix, Γ::CheckerboardMatrix)

    _check_rmul_dims(Γ, u)
    (; transposed, inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_rmul!(u, neighbor_table, coshΔτt, sinhΔτt, colors, transposed=transposed, inverted=!inverted)

    return u
end

@doc raw"""
    rdiv!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix)

Evaluate the matrix-matrix product `u=v⋅Γ⁻¹`, where `u` gets over-written.
Returns `u`.
"""
function rdiv!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix)

    copyto!(u, v)
    rdiv!(u, Γ)

    return u
end

@doc raw"""
    rdiv!(u::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

Evaluate in-place the matrix-matrix product `u=u⋅Γ⁻¹[c]`, where `Γ⁻¹[c]` is the inverse of the
matrix associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function rdiv!(u::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

    _check_rmul_dims(Γ, u)
    (; inverted, neighbor_table, coshΔτt, sinhΔτt, colors) = Γ
    checkerboard_color_rmul!(u, color, neighbor_table, coshΔτt, sinhΔτt, colors, inverted=!inverted)

    return u
end

@doc raw"""
    rdiv!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

Evaluate the matrix-matrix product `u=v⋅Γ⁻¹[c]`, where `Γ⁻¹[c]` is the inverse of the
matrix associated with the `color` checkerboard color matrix.
Returns `u`.
"""
function rdiv!(u::AbstractMatrix, v::AbstractMatrix, Γ::CheckerboardMatrix, color::Int)

    copyto!(u,v)
    rdiv!(u, Γ, color)

    return u
end