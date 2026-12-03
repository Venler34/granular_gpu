#ifndef OCTREE_CUH
#define OCTREE_CUH

#include <cstdint>
#include <cuda_runtime.h>
#include <vector>
#include <vector_types.h>

#include "DArray.hpp"
#include "HilbertKey.hpp"

// Octree for particle neighbor search, after "Cornerstone: Octree Construction Algorithms for Scalable Particle
// Simulations" (Keller et al., PASC '23) and github.com/sekelle/octree-miniapp.
//
// Construction (one phase per step, only phase 1 is implemented so far):
//   1. Hilbert keys of the particles, sorted, positions reordered into key order        <- sortParticles()
//   2. Leaf array ("cornerstone array"): histogram of the keys, split/merge by N_crit, repeat until converged
//   3. Internal nodes: node keys, level offsets, child offsets, parents
//   4. Node centers / sizes and the first particle of every leaf
// Queries then descend from the root, skipping every node whose box is farther than the search radius.

// Cubic box the keys are computed in. The octree nodes are cubes of this box, so it has to be a cube.
struct OctreeBox
{
    float3 min_corner;
    float size; // edge length
};

class Octree
{
public:
    explicit Octree(unsigned int size) : _num_particles(size), _keys(size), _sorted_ids(size), _sorted_pos(size) {}

    // Phase 1. From any device array of positions: bounding cube, Hilbert keys, sort by key, reorder the positions.
    // Afterwards sortedKeys()[i] is the key of the i-th particle in key order, sortedIds()[i] its index in d_pos and
    // sortedPos()[i] its position.
    void sortParticles(const float3 *d_pos, unsigned int count);

    const OctreeBox &box() const { return _box; }
    unsigned int numParticles() const { return _num_particles; }
    const uint64_t *sortedKeys() const { return _keys.addr(); }
    const int *sortedIds() const { return _sorted_ids.addr(); }
    const float3 *sortedPos() const { return _sorted_pos.addr(); }

    // TEMPORARY debug check of phase 1 (slow, copies to the host): keys ascend, sortedIds is a permutation, the stored
    // positions and keys match d_pos, and every key decodes to the cell that holds its particle.
    bool validateSort(const float3 *d_pos) const;

private:
    unsigned int _num_particles;
    OctreeBox _box{{0.f, 0.f, 0.f}, 1.f};

    DArray<uint64_t> _keys;     // Hilbert keys, ascending
    DArray<int> _sorted_ids;    // particle index in the input array, in key order
    DArray<float3> _sorted_pos; // positions in key order
};

#endif // OCTREE_CUH
