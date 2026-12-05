# API

## Checkerboard Matrix Type

- [`CheckerboardMatrix`](@ref)
- [`checkerboard_matrices`](@ref)
- [`update!`](@ref)

```@docs
CheckerboardMatrix
CheckerboardMatrix(::Matrix{Int}, ::AbstractVector{T}, ::E) where {T<:Number, E<:AbstractFloat}
CheckerboardMatrix(::CheckerboardMatrix{T}) where {T}
checkerboard_matrices
update!
```

## Overloaded Functions

- [`eltype`](@ref)
- [`size`](@ref)
- [`transpose`](@ref)
- [`adjoint`](@ref)
- [`inv`](@ref)
- [`copyto!`](@ref)
- [`mul!`](@ref)
- [`lmul!`](@ref)
- [`rmul!`](@ref)
- [`ldiv!`](@ref)
- [`rdiv!`](@ref)

```@docs
Base.eltype
Base.size
Base.transpose
Base.adjoint
Base.inv
Base.copyto!
LinearAlgebra.mul!
LinearAlgebra.lmul!
LinearAlgebra.rmul!
LinearAlgebra.ldiv!
LinearAlgebra.rdiv!
```

## Developer API

- [`Checkerboard.AbstractField`](@ref)
- [`checkerboard_decomposition!`](@ref)
- [`checkerboard_lmul!`](@ref)
- [`checkerboard_rmul!`](@ref)
- [`checkerboard_color_lmul!`](@ref)
- [`checkerboard_color_rmul!`](@ref)

```@docs
Checkerboard.AbstractField
checkerboard_decomposition!
checkerboard_lmul!
checkerboard_rmul!
checkerboard_color_lmul!
checkerboard_color_rmul!
```