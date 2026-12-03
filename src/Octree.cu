#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <vector>

#include <thrust/device_ptr.h>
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
