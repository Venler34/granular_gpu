#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/scan.h>
#include <thrust/execution_policy.h>
#include <thrust/gather.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform_reduce.h>

#include <cuda_runtime.h>

#include "DArray.hpp"
#include "Global.hpp" // CUDA_CALL, CHECK_KERNEL, block_size
#include "Octree.cuh"
#include "Nvtx.hpp"

// =========================================================================
// Phase 1: Hilbert keys, sort, reorder
// =========================================================================

namespace
{
struct BoundsAcc
{
    float3 lo;
    float3 hi;
};

struct PointToBounds
{
    __host__ __device__ BoundsAcc operator()(const float3 &p) const { return BoundsAcc{p, p}; }
};

struct MergeBounds
{
    __host__ __device__ BoundsAcc operator()(const BoundsAcc &a, const BoundsAcc &b) const
    {
        return BoundsAcc{make_float3(fminf(a.lo.x, b.lo.x), fminf(a.lo.y, b.lo.y), fminf(a.lo.z, b.lo.z)),
                         make_float3(fmaxf(a.hi.x, b.hi.x), fmaxf(a.hi.y, b.hi.y), fmaxf(a.hi.z, b.hi.z))};
    }
};

// Grid cell of a position inside the cube box. Positions on or outside the border are clamped into the grid.
__host__ __device__ inline uint32_t toCell(const float v, const float lo, const float inv_size)
{
    const float cells = static_cast<float>(1u << HILBERT_BITS);
    const float c = floorf((v - lo) * inv_size * cells);
    return static_cast<uint32_t>(fminf(fmaxf(c, 0.0f), cells - 1.0f));
}

__global__ void computeHilbertKeys(const float3 *__restrict__ pos, uint64_t *__restrict__ keys, const OctreeBox box,
                                   const unsigned int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
    {
        return;
    }
    const float3 p = pos[i];
    const float inv_size = 1.0f / box.size;
    keys[i] = hilbertEncode(toCell(p.x, box.min_corner.x, inv_size), toCell(p.y, box.min_corner.y, inv_size),
                            toCell(p.z, box.min_corner.z, inv_size));
}
} // namespace

void Octree::sortParticles(const float3 *d_pos, unsigned int count)
{
    _num_particles = count;
    if (count == 0)
    {
        return;
    }
    if (count > _keys.capacity())
    {
        _keys.resize(count);
        _sorted_ids.resize(count);
        _sorted_pos.resize(count);
    }

    // Bounding cube. The octree nodes are cubes, so the box takes the largest extent on every axis. It is padded by
    // a small fraction so the particles at the maximum do not sit exactly on the border of the last cell.
    {
        NVTX_RANGE("Octree bounds");
        thrust::device_ptr<const float3> pos_ptr(d_pos);
        const BoundsAcc init{make_float3(FLT_MAX, FLT_MAX, FLT_MAX), make_float3(-FLT_MAX, -FLT_MAX, -FLT_MAX)};
        const BoundsAcc b = thrust::transform_reduce(thrust::device, pos_ptr, pos_ptr + count, PointToBounds(), init,
                                                     MergeBounds());
        const float ex = std::max(b.hi.x - b.lo.x, std::max(b.hi.y - b.lo.y, b.hi.z - b.lo.z));
        const float size = ex > 0.0f ? ex * 1.001f : 1.0f;
        const float3 center = make_float3(0.5f * (b.lo.x + b.hi.x), 0.5f * (b.lo.y + b.hi.y), 0.5f * (b.lo.z + b.hi.z));
        _box.size = size;
        _box.min_corner = make_float3(center.x - 0.5f * size, center.y - 0.5f * size, center.z - 0.5f * size);
    }

    {
        NVTX_RANGE("Octree keys + sort");
        computeHilbertKeys<<<(count - 1) / block_size + 1, block_size>>>(d_pos, _keys.addr(), _box, count);
        CHECK_KERNEL();

        // Radix sort (thrust picks it for 64 bit integer keys), the ids carry the permutation along
        thrust::sequence(thrust::device, _sorted_ids.addr(), _sorted_ids.addr() + count);
        thrust::sort_by_key(thrust::device, _keys.addr(), _keys.addr() + count, _sorted_ids.addr());

        // Positions in key order, so the particles of one octree node are contiguous in memory
        thrust::gather(thrust::device, _sorted_ids.addr(), _sorted_ids.addr() + count, d_pos, _sorted_pos.addr());
    }
}

// =========================================================================
// Phase 2: leaves of the octree (cornerstone array)
// =========================================================================

namespace
{
// First position in the sorted keys that is not smaller than value
__device__ inline unsigned lowerBoundKey(const uint64_t *keys, const unsigned n, const uint64_t value)
{
    unsigned lo = 0;
    unsigned hi = n;
    while (lo < hi)
    {
        const unsigned mid = (lo + hi) >> 1;
        if (keys[mid] < value)
        {
            lo = mid + 1;
        }
        else
        {
            hi = mid;
        }
    }
    return lo;
}

// f: the particles of leaf i are the sorted keys in [leaves[i], leaves[i + 1]), found with two binary searches
__global__ void countLeafParticles(const uint64_t *__restrict__ leaves, const uint64_t *__restrict__ keys,
                                   unsigned int *__restrict__ counts, const unsigned int num_leaves,
                                   const unsigned int num_particles)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves)
    {
        return;
    }
    counts[i] = lowerBoundKey(keys, num_particles, leaves[i + 1]) - lowerBoundKey(keys, num_particles, leaves[i]);
}

// g1: 8 = split the leaf into its 8 children, 0 = drop the leaf because it is merged into its parent, 1 = keep.
// A group of 8 siblings (same parent, next to each other in the array) is merged by keeping the first one, whose key
// becomes the parent's key, and dropping the other 7.
__global__ void decideLeafOps(const uint64_t *__restrict__ leaves, const unsigned int *__restrict__ counts,
                              int *__restrict__ ops, const unsigned int num_leaves, const unsigned int bucket_size)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > num_leaves)
    {
        return;
    }
    if (i == num_leaves)
    {
        ops[i] = 0; // extra entry so the prefix sum ends with the total number of new leaves
        return;
    }

    const uint64_t start = leaves[i];
    const uint64_t range = leaves[i + 1] - start;

    // octant of this leaf inside its parent, only meaningful if the leaf is not the root
    if (range < OCTREE_ROOT_RANGE)
    {
        const unsigned int octant = static_cast<unsigned int>((start % (8 * range)) / range);
        if (octant > 0 && i >= octant)
        {
            const unsigned int first = i - octant;
            // all 8 siblings are leaves of this size exactly when their 8 ranges fill the parent's range
            if (first + 8 <= num_leaves && leaves[first] + 8 * range == leaves[first + 8])
            {
                unsigned long long total = 0;
                for (int s = 0; s < 8; ++s)
                {
                    total += counts[first + s];
                }
                if (total <= bucket_size)
                {
                    ops[i] = 0;
                    return;
                }
            }
        }
    }

    // a leaf with a range of 1 is a single cell of the finest grid and cannot be split
    ops[i] = (counts[i] > bucket_size && range > 1) ? 8 : 1;
}

// g3: ops now holds the exclusive prefix sum, so ops[i] is the new index of leaf i and ops[i + 1] - ops[i] its
// opcode. The thread after the last leaf copies the closing key.
__global__ void rebuildLeaves(const uint64_t *__restrict__ leaves, const int *__restrict__ scan,
                              uint64_t *__restrict__ new_leaves, const unsigned int num_leaves)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > num_leaves)
    {
        return;
    }
    const int new_index = scan[i];
    if (i == num_leaves)
    {
        new_leaves[new_index] = leaves[i];
        return;
    }

    const int op = scan[i + 1] - new_index;
    if (op == 1)
    {
        new_leaves[new_index] = leaves[i];
    }
    else if (op == 8)
    {
        const uint64_t child_range = (leaves[i + 1] - leaves[i]) / 8;
        for (int c = 0; c < 8; ++c)
        {
            new_leaves[new_index + c] = leaves[i] + c * child_range;
        }
    }
}

struct IsNotOne
{
    __host__ __device__ bool operator()(const int op) const { return op != 1; }
};
} // namespace

bool Octree::rebalanceLeaves()
{
    const unsigned int n = numLeaves();
    _counts.resize(n);
    _ops.resize(n + 1);

    const unsigned int grid = n / block_size + 1; // covers n + 1 threads

    countLeafParticles<<<(n - 1) / block_size + 1, block_size>>>(leaves(), _keys.addr(),
                                                                 thrust::raw_pointer_cast(_counts.data()), n,
                                                                 _num_particles);
    CHECK_KERNEL();
    decideLeafOps<<<grid, block_size>>>(leaves(), counts(), thrust::raw_pointer_cast(_ops.data()), n, _bucket_size);
    CHECK_KERNEL();

    if (thrust::count_if(thrust::device, _ops.begin(), _ops.begin() + n, IsNotOne()) == 0)
    {
        return true; // every leaf is kept, counts() belongs to leaves()
    }

    // g2: in place exclusive prefix sum, _ops[n] becomes the number of leaves of the new array
    thrust::exclusive_scan(thrust::device, _ops.begin(), _ops.end(), _ops.begin());
    const unsigned int new_n = _ops[n];

    _leaves_tmp.resize(new_n + 1);
    rebuildLeaves<<<grid, block_size>>>(leaves(), thrust::raw_pointer_cast(_ops.data()),
                                        thrust::raw_pointer_cast(_leaves_tmp.data()), n);
    CHECK_KERNEL();
    _leaves.swap(_leaves_tmp);
    return false;
}

int Octree::buildLeaves(const int max_rounds)
{
    NVTX_RANGE("Octree leaves");
    int rounds = 0;
    while (rounds < max_rounds)
    {
        ++rounds;
        if (rebalanceLeaves())
        {
            break;
        }
    }
    return rounds;
}

// =========================================================================
// Phase 3: internal nodes and links
// =========================================================================

namespace
{
// Node keys use the "placeholder bit" format of Warren and Salmon: a 1 bit followed by the first prefix_bits bits of
// the key, so the key prefix of a node and its level are in one number. Level = bits / 3.
__host__ __device__ inline uint64_t encodePlaceholder(const uint64_t key, const int prefix_bits)
{
    return (1ull << prefix_bits) | (key >> (3 * HILBERT_BITS - prefix_bits));
}

// The octal digit of a key at the given level (1 = first digit)
__host__ __device__ inline int octalDigit(const uint64_t key, const int level)
{
    return static_cast<int>((key >> (3 * (HILBERT_BITS - level))) & 7u);
}

// Offsets {0, -1, -2, -3, 3, 2, 1, 0} for the octal digits 0..7, Eq. 10 of the paper
__host__ __device__ inline int digitWeight(const int digit)
{
    return digit >= 4 ? 7 - digit : -digit;
}

__device__ inline int binaryKeyWeight(const uint64_t key, const int level)
{
    int weight = 0;
    for (int l = 1; l <= level + 1; ++l)
    {
        weight += digitWeight(octalDigit(key, l));
    }
    return weight;
}

// Steps 1 and 2 of the paper: every leaf writes its own node key at [num_internal, num_nodes), and a leaf that is
// the "left half" of an internal node writes that node's key to its slot in [0, num_internal). The slot comes from the
// analytic mapping of Eq. 10, every internal node is written by exactly one leaf. The order is not breadth first yet.
// node_order starts out as the identity so the sort that follows can tell where each node came from.
__global__ void createUnsortedLayout(const uint64_t *__restrict__ leaves, const int num_internal, const int num_leaves,
                                     uint64_t *__restrict__ node_keys, int *__restrict__ node_order)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_leaves)
    {
        return;
    }

    const uint64_t key = leaves[i];
    const uint64_t range = leaves[i + 1] - key;
    const int level = (__clzll(range - 1) - 1) / 3; // 21 - log8(range), the key has 63 bits so one leading zero
    node_keys[i + num_internal] = encodePlaceholder(key, 3 * level);
    node_order[i + num_internal] = i + num_internal;

    if (i < num_leaves - 1)
    {
        // the leading bits that leaf i and its right neighbour share are the key of an internal node, if the
        // number of them is a multiple of 3
        const int prefix_bits = __clzll(key ^ leaves[i + 1]) - 1;
        if (prefix_bits % 3 == 0)
        {
            const int slot = (i + binaryKeyWeight(key, prefix_bits / 3)) / 7;
            node_keys[slot] = encodePlaceholder(key, prefix_bits);
            node_order[slot] = slot;
        }
    }
}

// first node of every level, the entry after the last level is the number of nodes
__global__ void computeLevelRange(const uint64_t *__restrict__ node_keys, const int num_nodes,
                                  int *__restrict__ level_range)
{
    const int level = threadIdx.x;
    if (level > OCTREE_MAX_LEVEL + 1)
    {
        return;
    }
    level_range[level] = (level == OCTREE_MAX_LEVEL + 1)
                             ? num_nodes
                             : static_cast<int>(lowerBoundKey(node_keys, num_nodes, 1ull << (3 * level)));
}

// Step 5: node_keys is sorted, so the first child of an internal node (its key with one more octal digit, 0) is found
// by a binary search inside the next level. node_order is still the order from before the sort: a value below
// num_internal means the node is internal.
__global__ void linkNodes(const uint64_t *__restrict__ node_keys, const int *__restrict__ node_order,
                          const int num_internal, const int num_nodes, const int *__restrict__ level_range,
                          int *__restrict__ child_offsets, int *__restrict__ parents)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_nodes || node_order[i] >= num_internal)
    {
        return; // not a node, or a leaf
    }

    const uint64_t prefix = node_keys[i];
    const int level = (63 - __clzll(prefix)) / 3; // the position of the placeholder bit is the number of key bits
    const uint64_t child_prefix = prefix << 3;
    const int begin = level_range[level + 1];
    const int end = level_range[level + 2];
    const int child = begin + static_cast<int>(lowerBoundKey(node_keys + begin, end - begin, child_prefix));
    if (child < end && node_keys[child] == child_prefix)
    {
        child_offsets[i] = child;
        parents[(child - 1) / 8] = i;
    }
}

// The old position of a node tells whether it was an internal node (below num_internal) or which leaf it is
__global__ void finishNodeToLeaf(int *__restrict__ node_order, const int num_internal, const int num_nodes)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < num_nodes)
    {
        const int old = node_order[i];
        node_order[i] = old >= num_internal ? old - num_internal : -1;
    }
}
} // namespace

void Octree::buildInternalNodes()
{
    NVTX_RANGE("Octree internal nodes");
    const int num_leaves = static_cast<int>(numLeaves());
    const int num_internal = (num_leaves - 1) / 7; // every internal node has exactly 8 children
    const int num_nodes = num_leaves + num_internal;

    _node_keys.resize(num_nodes);
    _node_to_leaf.resize(num_nodes); // holds the node order until the end
    _child_offsets.assign(num_nodes, 0);
    _parents.assign(std::max(1, (num_nodes - 1) / 8), 0);
    _level_range.resize(OCTREE_MAX_LEVEL + 2);

    uint64_t *keys = thrust::raw_pointer_cast(_node_keys.data());
    int *order = thrust::raw_pointer_cast(_node_to_leaf.data());
    const int grid = (num_nodes - 1) / block_size + 1;

    // 1 + 2: node keys, internal ones in [0, num_internal) and leaves in [num_internal, num_nodes)
    createUnsortedLayout<<<(num_leaves - 1) / block_size + 1, block_size>>>(leaves(), num_internal, num_leaves, keys,
                                                                            order);
    CHECK_KERNEL();

    // 3: sorting the placeholder bit keys gives breadth first order, since a longer prefix is a larger number
    thrust::sort_by_key(thrust::device, _node_keys.begin(), _node_keys.end(), _node_to_leaf.begin());

    // 4: level offsets
    computeLevelRange<<<1, 32>>>(keys, num_nodes, thrust::raw_pointer_cast(_level_range.data()));
    CHECK_KERNEL();

    // 5: children and parents
    if (num_internal > 0)
    {
        linkNodes<<<grid, block_size>>>(keys, order, num_internal, num_nodes,
                                        thrust::raw_pointer_cast(_level_range.data()),
                                        thrust::raw_pointer_cast(_child_offsets.data()),
                                        thrust::raw_pointer_cast(_parents.data()));
        CHECK_KERNEL();
    }

    finishNodeToLeaf<<<grid, block_size>>>(order, num_internal, num_nodes);
    CHECK_KERNEL();
}

// =========================================================================
// Phase 4: node boxes and the particle range of every leaf
// =========================================================================

namespace
{
// The box of a node is the cube of grid cells whose keys start with the node's key prefix. Decoding the first key of
// the node gives one corner cell of that cube, and rounding its coordinates down to a multiple of the cube's edge
// (in cells, a power of 2) gives the origin, since the cubes of a hierarchical curve are aligned.
__global__ void computeNodeBoxes(const uint64_t *__restrict__ node_keys, const int num_nodes, const OctreeBox box,
                                 float3 *__restrict__ centers, float *__restrict__ half_sizes)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_nodes)
    {
        return;
    }

    const uint64_t prefix = node_keys[i];
    const int bits = 63 - __clzll(prefix);
    const int level = bits / 3;
    const uint64_t first_key = (prefix ^ (1ull << bits)) << (3 * HILBERT_BITS - bits);

    uint32_t cx, cy, cz;
    hilbertDecode(first_key, cx, cy, cz);
    const uint32_t span = 1u << (HILBERT_BITS - level); // edge of the node in cells
    const uint32_t mask = ~(span - 1);

    const float cell = box.size / static_cast<float>(1u << HILBERT_BITS);
    const float half = 0.5f * span * cell;
    centers[i] = make_float3(box.min_corner.x + (cx & mask) * cell + half, box.min_corner.y + (cy & mask) * cell + half,
                             box.min_corner.z + (cz & mask) * cell + half);
    half_sizes[i] = half + cell; // padding of one finest cell, see Octree::buildNodeGeometry
}
} // namespace

void Octree::buildNodeGeometry()
{
    NVTX_RANGE("Octree node geometry");
    const int num_nodes = static_cast<int>(numNodes());
    const unsigned int n = numLeaves();

    _node_center.resize(num_nodes);
    _node_half.resize(num_nodes);
    computeNodeBoxes<<<(num_nodes - 1) / block_size + 1, block_size>>>(
        nodeKeys(), num_nodes, _box, thrust::raw_pointer_cast(_node_center.data()),
        thrust::raw_pointer_cast(_node_half.data()));
    CHECK_KERNEL();

    // first particle of every leaf: exclusive prefix sum of the counts, with the total at the end
    _layout.resize(n + 1);
    thrust::copy(_counts.begin(), _counts.begin() + n, _layout.begin());
    _layout[n] = 0;
    thrust::exclusive_scan(thrust::device, _layout.begin(), _layout.end(), _layout.begin());
}

// =========================================================================
// TEMPORARY debug check of phase 4, remove once the whole octree is validated
// =========================================================================

bool Octree::validateNodeGeometry() const
{
    const unsigned int n_leaves = numLeaves();
    const unsigned int n_nodes = numNodes();
    const unsigned int n_particles = _num_particles;
    unsigned int errors = 0;

    std::vector<uint64_t> leaves_h(n_leaves + 1), node_keys(n_nodes), keys(n_particles);
    std::vector<unsigned int> counts_h(n_leaves), layout_h(n_leaves + 1);
    std::vector<int> child(n_nodes), to_leaf(n_nodes);
    std::vector<float3> centers(n_nodes), pos(n_particles);
    std::vector<float> half(n_nodes);
    thrust::copy(_leaves.begin(), _leaves.end(), leaves_h.begin());
    thrust::copy(_node_keys.begin(), _node_keys.end(), node_keys.begin());
    thrust::copy(_counts.begin(), _counts.begin() + n_leaves, counts_h.begin());
    thrust::copy(_layout.begin(), _layout.end(), layout_h.begin());
    thrust::copy(_child_offsets.begin(), _child_offsets.end(), child.begin());
    thrust::copy(_node_to_leaf.begin(), _node_to_leaf.end(), to_leaf.begin());
    thrust::copy(_node_center.begin(), _node_center.end(), centers.begin());
    thrust::copy(_node_half.begin(), _node_half.end(), half.begin());
    if (n_particles > 0)
    {
        CUDA_CALL(cudaMemcpy(keys.data(), _keys.addr(), n_particles * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CALL(cudaMemcpy(pos.data(), _sorted_pos.addr(), n_particles * sizeof(float3), cudaMemcpyDeviceToHost));
    }

    // layout
    if (layout_h[0] != 0 || layout_h[n_leaves] != n_particles)
    {
        ++errors;
    }
    for (unsigned int l = 0; l < n_leaves; ++l)
    {
        if (layout_h[l + 1] - layout_h[l] != counts_h[l])
        {
            ++errors;
        }
    }

    const float cell = _box.size / static_cast<float>(1u << HILBERT_BITS);
    for (unsigned int i = 0; i < n_nodes; ++i)
    {
        int bits = 0;
        while ((node_keys[i] >> (bits + 1)) != 0)
        {
            ++bits;
        }
        const int level = bits / 3;

        // size: a cube with the edge of its level, plus the padding
        const float expected_half = 0.5f * _box.size / static_cast<float>(1u << level) + cell;
        if (std::fabs(half[i] - expected_half) > 1e-4f * expected_half)
        {
            ++errors;
        }

        if (child[i] == 0)
        {
            // leaf: its particles are inside its box and inside its key range
            const int leaf = to_leaf[i];
            if (leaf < 0)
            {
                ++errors;
                continue;
            }
            for (unsigned int j = layout_h[leaf]; j < layout_h[leaf + 1]; ++j)
            {
                if (keys[j] < leaves_h[leaf] || keys[j] >= leaves_h[leaf + 1] ||
                    std::fabs(pos[j].x - centers[i].x) > half[i] || std::fabs(pos[j].y - centers[i].y) > half[i] ||
                    std::fabs(pos[j].z - centers[i].z) > half[i])
                {
                    ++errors;
                }
            }
        }
        else
        {
            // internal node: its 8 children have half its (unpadded) edge, and lie inside it
            for (int s = 0; s < 8; ++s)
            {
                const int c = child[i] + s;
                const float slack = 4.0f * cell + 1e-5f * half[i];
                if (std::fabs(centers[c].x - centers[i].x) > half[i] - half[c] + slack ||
                    std::fabs(centers[c].y - centers[i].y) > half[i] - half[c] + slack ||
                    std::fabs(centers[c].z - centers[i].z) > half[i] - half[c] + slack)
                {
                    ++errors;
                }
            }
        }
    }
    printf("Octree geometry check: %u nodes, %u particles, box edge %g, %u errors\n", n_nodes, n_particles, _box.size,
           errors);
    return errors == 0;
}

// =========================================================================
// TEMPORARY debug check of phase 3, remove once the whole octree is validated
// =========================================================================

bool Octree::validateInternalNodes() const
{
    const unsigned int n_leaves = numLeaves();
    const unsigned int n_nodes = numNodes();
    unsigned int errors = 0;
    if ((n_leaves - 1) % 7 != 0 || n_nodes != n_leaves + (n_leaves - 1) / 7)
    {
        printf("Octree node check: %u leaves cannot form a tree with 8 children per node\n", n_leaves);
        return false;
    }

    std::vector<uint64_t> leaves_h(n_leaves + 1), keys(n_nodes);
    std::vector<int> child(n_nodes), parent(_parents.size()), level_range(_level_range.size()), to_leaf(n_nodes);
    thrust::copy(_leaves.begin(), _leaves.end(), leaves_h.begin());
    thrust::copy(_node_keys.begin(), _node_keys.end(), keys.begin());
    thrust::copy(_child_offsets.begin(), _child_offsets.end(), child.begin());
    thrust::copy(_parents.begin(), _parents.end(), parent.begin());
    thrust::copy(_level_range.begin(), _level_range.end(), level_range.begin());
    thrust::copy(_node_to_leaf.begin(), _node_to_leaf.end(), to_leaf.begin());

    // the internal nodes have to be exactly the ancestors of the leaves, computed here the slow way
    std::set<uint64_t> ancestors;
    for (unsigned int i = 0; i < n_leaves; ++i)
    {
        uint64_t r = leaves_h[i + 1] - leaves_h[i];
        int level = OCTREE_MAX_LEVEL;
        while (r > 1)
        {
            r >>= 3;
            --level;
        }
        for (int l = 0; l < level; ++l)
        {
            ancestors.insert(encodePlaceholder(leaves_h[i], 3 * l));
        }
    }

    unsigned int internal_seen = 0;
    std::vector<char> leaf_seen(n_leaves, 0);
    for (unsigned int i = 0; i < n_nodes; ++i)
    {
        if (i > 0 && keys[i - 1] >= keys[i])
        {
            ++errors; // not strictly ascending, so not breadth first
        }
        if (keys[i] == 0)
        {
            ++errors;
            continue;
        }
        int bits = 0;
        while ((keys[i] >> (bits + 1)) != 0)
        {
            ++bits; // position of the placeholder bit
        }
        const int level = bits / 3;
        if (bits % 3 != 0 || level > OCTREE_MAX_LEVEL)
        {
            ++errors;
            continue;
        }
        if (static_cast<int>(i) < level_range[level] || static_cast<int>(i) >= level_range[level + 1])
        {
            ++errors; // outside the range of its level
        }

        if (child[i] == 0)
        {
            // leaf: its key has to be the key of exactly one leaf
            const int leaf = to_leaf[i];
            if (leaf < 0 || leaf >= static_cast<int>(n_leaves) || leaf_seen[leaf])
            {
                ++errors;
                continue;
            }
            leaf_seen[leaf] = 1;
            const uint64_t range = leaves_h[leaf + 1] - leaves_h[leaf];
            if (keys[i] != encodePlaceholder(leaves_h[leaf], 3 * level) || range != (1ull << (3 * (OCTREE_MAX_LEVEL - level))))
            {
                ++errors;
            }
        }
        else
        {
            ++internal_seen;
            const int c = child[i];
            if (to_leaf[i] != -1 || c < 1 || c + 8 > static_cast<int>(n_nodes) || ((c - 1) % 8) != 0)
            {
                ++errors;
                continue;
            }
            for (int s = 0; s < 8; ++s)
            {
                if (keys[c + s] != (keys[i] << 3) + s)
                {
                    ++errors; // not the 8 children of this node
                }
            }
            if (parent[(c - 1) / 8] != static_cast<int>(i))
            {
                ++errors;
            }
            if (ancestors.count(keys[i]) == 0)
            {
                ++errors; // an internal node that is no leaf's ancestor
            }
        }
    }
    if (internal_seen != n_nodes - n_leaves || internal_seen != ancestors.size())
    {
        ++errors;
    }
    if (n_nodes > 0 && keys[0] != 1)
    {
        ++errors; // node 0 is the root
    }
    printf("Octree node check: %u nodes (%u internal, %u leaves), %u levels, %u errors\n", n_nodes,
           n_nodes - n_leaves, n_leaves, [&] {
               unsigned int levels = 0;
               while (levels < level_range.size() - 1 && level_range[levels + 1] > level_range[levels])
               {
                   ++levels;
               }
               return levels;
           }(),
           errors);
    return errors == 0;
}

// =========================================================================
// TEMPORARY debug check of phase 2, remove once the whole octree is validated
// =========================================================================

bool Octree::validateLeaves() const
{
    const unsigned int n = numLeaves();
    const unsigned int num_particles = _num_particles;
    std::vector<uint64_t> leaves_h(n + 1), keys(num_particles);
    std::vector<unsigned int> counts_h(n);
    thrust::copy(_leaves.begin(), _leaves.end(), leaves_h.begin());
    thrust::copy(_counts.begin(), _counts.begin() + n, counts_h.begin());
    if (num_particles > 0)
    {
        CUDA_CALL(cudaMemcpy(keys.data(), _keys.addr(), num_particles * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    }

    unsigned int errors = 0;
    if (leaves_h[0] != 0 || leaves_h[n] != OCTREE_ROOT_RANGE)
    {
        ++errors; // does not cover the whole key space
    }

    unsigned long long total = 0;
    unsigned int max_count = 0;
    for (unsigned int i = 0; i < n; ++i)
    {
        const uint64_t start = leaves_h[i];
        const uint64_t range = leaves_h[i + 1] - start;

        if (leaves_h[i + 1] <= start)
        {
            ++errors; // not ascending
            continue;
        }
        uint64_t r = range;
        while ((r & 7) == 0)
        {
            r >>= 3;
        }
        if (r != 1 || start % range != 0)
        {
            ++errors; // not an aligned power of 8 range
        }

        // the count must match the keys
        const unsigned int expected = static_cast<unsigned int>(
            std::lower_bound(keys.begin(), keys.begin() + num_particles, leaves_h[i + 1]) -
            std::lower_bound(keys.begin(), keys.begin() + num_particles, start));
        if (counts_h[i] != expected)
        {
            ++errors;
        }
        total += counts_h[i];
        max_count = std::max(max_count, counts_h[i]);

        if (counts_h[i] > _bucket_size && range > 1)
        {
            ++errors; // too full, should have been split
        }

        // 8 siblings next to each other that fit in a single leaf should have been merged
        if (range < OCTREE_ROOT_RANGE)
        {
            const unsigned int octant = static_cast<unsigned int>((start % (8 * range)) / range);
            if (octant == 0 && i + 8 <= n && leaves_h[i] + 8 * range == leaves_h[i + 8])
            {
                unsigned long long group = 0;
                for (int s = 0; s < 8; ++s)
                {
                    group += counts_h[i + s];
                }
                if (group <= _bucket_size)
                {
                    ++errors;
                }
            }
        }
    }
    if (total != num_particles)
    {
        ++errors; // particles lost or counted twice
    }
    printf("Octree leaf check: %u leaves, %u particles, largest leaf %u (N_crit %u), %u errors\n", n, num_particles,
           max_count, _bucket_size, errors);
    return errors == 0;
}

// =========================================================================
// TEMPORARY debug check of phase 1, remove once the whole octree is validated
// =========================================================================

bool Octree::validateSort(const float3 *d_pos) const
{
    const unsigned int n = _num_particles;
    std::vector<uint64_t> keys(n);
    std::vector<int> ids(n);
    std::vector<float3> sorted_pos(n), pos(n);
    CUDA_CALL(cudaMemcpy(keys.data(), _keys.addr(), n * sizeof(uint64_t), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(ids.data(), _sorted_ids.addr(), n * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(sorted_pos.data(), _sorted_pos.addr(), n * sizeof(float3), cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaMemcpy(pos.data(), d_pos, n * sizeof(float3), cudaMemcpyDeviceToHost));

    unsigned int errors = 0;
    std::vector<char> seen(n, 0);
    const float inv_size = 1.0f / _box.size;
    for (unsigned int i = 0; i < n; ++i)
    {
        if (i > 0 && keys[i - 1] > keys[i])
        {
            ++errors; // not ascending
        }
        const int id = ids[i];
        if (id < 0 || static_cast<unsigned int>(id) >= n || seen[id])
        {
            ++errors; // not a permutation
            continue;
        }
        seen[id] = 1;

        const float3 p = pos[id];
        if (sorted_pos[i].x != p.x || sorted_pos[i].y != p.y || sorted_pos[i].z != p.z)
        {
            ++errors; // reordered position does not belong to the id
        }

        uint32_t cx, cy, cz;
        hilbertDecode(keys[i], cx, cy, cz);
        if (cx != toCell(p.x, _box.min_corner.x, inv_size) || cy != toCell(p.y, _box.min_corner.y, inv_size) ||
            cz != toCell(p.z, _box.min_corner.z, inv_size))
        {
            ++errors; // key does not decode back to the particle's cell
        }
    }
    printf("Octree sort check: %u particles, %u errors\n", n, errors);
    return errors == 0;
}
