#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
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
