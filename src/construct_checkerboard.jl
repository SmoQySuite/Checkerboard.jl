#########################################################
## METHODS FOR CONSTRUCTING CHECKERBOARD DECOMPOSITION ##
#########################################################

@doc raw"""
    checkerboard_decomposition!(neighbor_table::Matrix{Int})

Given a `neighbor_table`, construct the checkerboard decomposition, which results in the columns of `neighbor_table` being re-ordered in-place.
Two additional arrays are also returned:
- `perm::Vector{Int}`: The permutation used to re-order the columns of `neighbor_table` according to the checkerboard decomposition.
- `colors::Matrix{Int}`: Marks the column indice boundaries for each checkerboard color in `neighbor_table`.

An `ArgumentError` is thrown if `neighbor_table` contains a site index less than one, or a
self-bond, i.e. a column where both sites are the same.
"""
function checkerboard_decomposition!(neighbor_table::Matrix{Int})

    # check that the neighbor table is valid
    _check_neighbor_table(neighbor_table)

    # number of neighbor pairs
    N = size(neighbor_table,2)

    # get perm to sort neighbor_table
    sorted_perm, swapped = _sort_neighbor_table!(neighbor_table)

    # apply the new sorted_perm permutation to neighbor_table
    @views @. neighbor_table = neighbor_table[:,sorted_perm]

    # construct checkerboard colors
    color_assignments = _checkerboard_colors(neighbor_table)

    # get checkerboard perm by getting the permutation the sorts the color assignments
    checkerboard_perm = sortperm(color_assignments)

    # get final permutation for checkerboard decomposition
    perm = sorted_perm[checkerboard_perm]

    # re-order neighbor_table, colors and swapped according to the final perm
    @views @. neighbor_table    = neighbor_table[:,checkerboard_perm]
    @views @. color_assignments = color_assignments[checkerboard_perm]
    @views @. swapped           = swapped[perm]

    # undo the swaps that occurred in neighbor_table in the _sort_neighbor_table! method
    for n in 1:size(neighbor_table,2)
        if swapped[n]
            tmp                 = neighbor_table[1,n]
            neighbor_table[1,n] = neighbor_table[2,n]
            neighbor_table[2,n] = tmp
        end
    end

    # number of checkerboard colors
    Ncolors = maximum(color_assignments)

    # get the column index bounds that correspond to views of neighbor_table for each checkerboard color
    colors            = zeros(Int,2,Ncolors)
    colors[1,1]       = 1
    colors[2,Ncolors] = N
    color             = 1 # keeps track of current color
    for n in 1:N
        if color != color_assignments[n]
            colors[2,color]   = n-1
            colors[1,color+1] = n
            color += 1
        end
    end

    return perm, colors
end

#####################################
## PRIVATE FUNCTIONS, NOT EXPORTED ##
#####################################

# Throw an `ArgumentError` if `neighbor_table` contains a site index less than one, which would
# result in out-of-bounds memory access in the `@inbounds` multiplication kernels, or a self-bond,
# which the checkerboard decomposition cannot represent.
function _check_neighbor_table(neighbor_table::Matrix{Int})

    for n in axes(neighbor_table,2)
        i = neighbor_table[1,n]
        j = neighbor_table[2,n]
        (i >= 1 && j >= 1) || throw(ArgumentError(
            "neighbor_table column $n contains site index less than one: ($i, $j)."
        ))
        i != j || throw(ArgumentError(
            "neighbor_table column $n is a self-bond: ($i, $j)."
        ))
    end

    return nothing
end

# Returns the permutation `perm` that sorts `neighbor_table` such that the first row is in strictly ascending order,
# and for constant value in the first row the second row is also in ascending order.
# Also returns an array indicating which columns of `neighbor_table` had the values in the first and second rows swapped.
# Also modifies `neighbor_table` in place such that in each column the larger value is in the first row.
function _sort_neighbor_table!(neighbor_table::Matrix{Int})

    @assert size(neighbor_table,1) == 2

    # number of edges/bonds in lattice
    Nedges = size(neighbor_table,2)

    # number of sites in lattice
    Nsites = maximum(neighbor_table)

    # whether hopping amplitude associated with neighbor pair needs to be conjugated
    swapped = zeros(Bool,Nedges)

    # ensure that smaller index is in first row for each neighbor pair
    for n in 1:Nedges
        if neighbor_table[1,n] > neighbor_table[2,n]
            tmp                 = neighbor_table[1,n]
            neighbor_table[1,n] = neighbor_table[2,n]
            neighbor_table[2,n] = tmp
            swapped[n]          = true
        end
    end

    # assign a weight to each neighbor pair
    weights = Nsites * neighbor_table[1,:] + neighbor_table[2,:]

    # sort neighbor table according to weights
    perm = sortperm(weights)

    return perm, swapped
end


# Constructs the checkerboard decomposition for a given neighbor table using a greedy
# edge coloring algorithm. Edges are visited in order, and each color is filled by adding
# every uncolored edge that does not share a site with an edge already in that color.
function _checkerboard_colors(neighbor_table::Matrix{Int})

    @assert size(neighbor_table,1) == 2

    # number of edges/bonds in lattice
    Nneighbors = size(neighbor_table,2)
    # color assigned to each edge, 0 if unassigned
    colors = zeros(Int, Nneighbors)
    # site_color[i] is the most recent color that site i was assigned to
    site_color = zeros(Int, maximum(neighbor_table))
    # current color being constructed
    color = 0
    # number of edges assigned to a color
    nassigned = 0
    # while any edge is not assigned to a color
    while nassigned < Nneighbors
        color += 1
        for edge in 1:Nneighbors
            # skip edges that already have a color
            colors[edge] == 0 || continue
            i = neighbor_table[1,edge]
            j = neighbor_table[2,edge]
            # skip edge if either site is already used by the current color
            (site_color[i] == color || site_color[j] == color) && continue
            # assign edge to current color and mark its sites as used
            colors[edge]  = color
            site_color[i] = color
            site_color[j] = color
            nassigned    += 1
        end
    end

    return colors
end
