#ifndef OCTREE_CUH
#define OCTREE_CUH

#include <cstdint>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <vector>
#include <vector_types.h>

#include "DArray.hpp"
#include "HilbertKey.hpp"

// Octree for particle neighbor search, after "Cornerstone: Octree Construction Algorithms for Scalable Particle
// Simulations" (Keller et al., PASC '23) and github.com/sekelle/octree-miniapp.
//
// Construction (one phase per step, phases 1 and 2 are implemented so far):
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

// Size of the whole key space, 8^21 = 2^63. The root node covers the key range [0, OCTREE_ROOT_RANGE).
constexpr uint64_t OCTREE_ROOT_RANGE = 1ull << (3 * HILBERT_BITS);

class Octree
{
public:
    // bucket_size is N_crit: a leaf holds at most that many particles, an internal node more than that.
    // The paper suggests 16 to 64.
    explicit Octree(unsigned int size, unsigned int bucket_size = 32)
        : _num_particles(size), _bucket_size(bucket_size), _keys(size), _sorted_ids(size), _sorted_pos(size),
          _leaves(std::vector<uint64_t>{0, OCTREE_ROOT_RANGE})
    {
    }

    // Phase 1. From any device array of positions: bounding cube, Hilbert keys, sort by key, reorder the positions.
    // Afterwards sortedKeys()[i] is the key of the i-th particle in key order, sortedIds()[i] its index in d_pos and
    // sortedPos()[i] its position.
    void sortParticles(const float3 *d_pos, unsigned int count);

    // Phase 2. Builds the leaves of the octree as the "cornerstone array" (sec. 4 of the paper): a sorted array of
    // numLeaves() + 1 keys, leaf i covers the key range [leaves()[i], leaves()[i + 1]). Every range has a length of
    // 8^k and starts at a multiple of it, so each leaf is one octree cell. Call after sortParticles().
    //
    // The array from the previous call is the starting point (the root at the very first call), so when the particles
    // moved only a little the loop converges after one or two rounds instead of up to 21.
    // Returns the number of rounds, at most max_rounds. A round that changes nothing counts as one.
    int buildLeaves(int max_rounds = 32);

    // One round: count the particles per leaf, decide split / keep / merge for every leaf, rebuild the array.
    // Returns true if nothing had to change, in which case the leaves and counts() match each other.
    bool rebalanceLeaves();

    unsigned int numLeaves() const { return static_cast<unsigned int>(_leaves.size()) - 1; }
    const uint64_t *leaves() const { return thrust::raw_pointer_cast(_leaves.data()); }
    // particle count of every leaf, valid for the leaves() of the last converged round
    const unsigned int *counts() const { return thrust::raw_pointer_cast(_counts.data()); }
    unsigned int bucketSize() const { return _bucket_size; }

    // TEMPORARY debug check of phase 2 (slow, copies to the host): the leaves tile the key space with aligned
    // power of 8 ranges, the counts are right, no leaf is too full and no 8 siblings could be merged.
    bool validateLeaves() const;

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
    unsigned int _bucket_size;
    OctreeBox _box{{0.f, 0.f, 0.f}, 1.f};

    DArray<uint64_t> _keys;     // Hilbert keys, ascending
    DArray<int> _sorted_ids;    // particle index in the input array, in key order
    DArray<float3> _sorted_pos; // positions in key order

    // Phase 2. The number of leaves changes every round, so these are thrust vectors that resize freely.
    thrust::device_vector<uint64_t> _leaves;     // cornerstone array, numLeaves() + 1 keys
    thrust::device_vector<uint64_t> _leaves_tmp; // the rebuilt array, swapped with _leaves after every round
    thrust::device_vector<unsigned int> _counts; // particles per leaf
    thrust::device_vector<int> _ops;             // 0 merge, 1 keep, 8 split, then its exclusive prefix sum
};

#endif // OCTREE_CUH
