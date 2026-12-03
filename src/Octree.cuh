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
// Construction (one phase per step, all phases are implemented):
//   1. Hilbert keys of the particles, sorted, positions reordered into key order        <- sortParticles()
//   2. Leaf array ("cornerstone array"): histogram of the keys, split/merge by N_crit, repeat until converged
//   3. Internal nodes: node keys, level offsets, child offsets, parents
//   4. Node centers / sizes and the first particle of every leaf
//   5. Queries descend from the root, skipping every node whose box is farther than the search radius <- octreeRadiusQuery()

// Cubic box the keys are computed in. The octree nodes are cubes of this box, so it has to be a cube.
struct OctreeBox
{
    float3 min_corner;
    float size; // edge length
};

// Size of the whole key space, 8^21 = 2^63. The root node covers the key range [0, OCTREE_ROOT_RANGE).
constexpr uint64_t OCTREE_ROOT_RANGE = 1ull << (3 * HILBERT_BITS);
// Level of the finest cells, the root is level 0
constexpr int OCTREE_MAX_LEVEL = HILBERT_BITS;

// =========================================================================
// Phase 5: device side radius query
// =========================================================================

// Size of the traversal stack. The query pushes at most the 7 siblings it did not descend into at every level, and
// there are OCTREE_MAX_LEVEL levels below the root, so this is more than enough.
constexpr int OCTREE_QUERY_STACK_SIZE = 8 * OCTREE_MAX_LEVEL;

// Squared distance from a point to a cube given by its center and half edge, 0 if the point is inside
__host__ __device__ inline float octreeDistSqToBox(const float3 &p, const float3 &center, const float half)
{
    const float dx = fmaxf(fabsf(p.x - center.x) - half, 0.0f);
    const float dy = fmaxf(fabsf(p.y - center.y) - half, 0.0f);
    const float dz = fmaxf(fabsf(p.z - center.z) - half, 0.0f);
    return dx * dx + dy * dy + dz * dz;
}

// What a kernel needs to query the finished octree, a plain struct so it can be passed to kernels by value.
//   centers, half_sizes  box of every node
//   child_offsets        index of the first child of a node, 0 for a leaf
//   node_to_leaf         leaf index of a leaf node
//   layout               first sorted particle of every leaf (leaf + 1 is the end)
//   sorted_ids           original particle index of every sorted particle
struct OctreeView
{
    const float3 *centers;
    const float *half_sizes;
    const int *child_offsets;
    const int *node_to_leaf;
    const unsigned int *layout;
    const int *sorted_ids;
    int num_nodes;
};

// Calls visit(particle_id) for every particle stored in a leaf whose box is within radius of center. The ids are the
// indices in the array the tree was built from. This is a superset of the particles within the radius: the particles
// themselves are not tested, the caller does that with the positions it wants (they may have moved since the tree was
// built, so search with a margin). Every particle that was built into the tree at a position within radius of center
// is guaranteed to be visited, the node boxes are padded for the rounding of the keys.
// One thread runs one query, depth first with an explicit stack, like the neighbor search of octree-miniapp.
template <typename Visitor>
__device__ inline void octreeRadiusQuery(const OctreeView &tree, const float3 center, const float radius,
                                         Visitor &&visit)
{
    if (tree.num_nodes == 0)
    {
        return;
    }

    const float radius_sq = radius * radius;
    if (octreeDistSqToBox(center, tree.centers[0], tree.half_sizes[0]) > radius_sq)
    {
        return;
    }

    int stack[OCTREE_QUERY_STACK_SIZE];
    int top = 0;
    stack[top++] = 0; // root

    while (top > 0)
    {
        const int node = stack[--top];
        const int first_child = tree.child_offsets[node];

        if (first_child == 0)
        {
            // leaf: all its particles are neighbor candidates
            const int leaf = tree.node_to_leaf[node];
            const unsigned int end = tree.layout[leaf + 1];
            for (unsigned int k = tree.layout[leaf]; k < end; ++k)
            {
                visit(tree.sorted_ids[k]);
            }
        }
        else
        {
            // only the children that can contain a neighbor are visited
            for (int c = 0; c < 8; ++c)
            {
                const int child = first_child + c;
                if (octreeDistSqToBox(center, tree.centers[child], tree.half_sizes[child]) <= radius_sq)
                {
                    stack[top++] = child;
                }
            }
        }
    }
}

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

    // Phase 3. Builds the internal nodes on top of the leaves and links parents with children (sec. 5 of the paper).
    // Call after buildLeaves() whenever the leaves changed. Every internal node has exactly 8 children, so there are
    // numLeaves() + (numLeaves() - 1) / 7 nodes in total. They are numbered level by level (breadth first), inside a
    // level in key order, so the 8 children of a node are next to each other and the root is node 0.
    //   nodeKeys()[i]      key of node i in "placeholder bit" format: a 1 bit followed by the octal digits of the
    //                      node's key prefix, so 1 is the root, 10 .. 17 (octal) are its children, and so on
    //   childOffsets()[i]  index of the first child of node i, its children are childOffsets()[i] + 0 .. 7.
    //                      0 marks a leaf (the root is never a child, so 0 is free to mean "none")
    //   parents()[(i-1)/8] parent of node i, stored once per group of 8 siblings (i >= 1)
    //   levelRange()[l]    index of the first node of level l, levelRange()[l+1] is the end of level l. Has
    //                      OCTREE_MAX_LEVEL + 2 entries, levels past the deepest one are empty.
    //   nodeToLeaf()[i]    for a leaf node the index of the leaf in leaves() / counts(), -1 for internal nodes
    void buildInternalNodes();

    unsigned int numNodes() const { return static_cast<unsigned int>(_node_keys.size()); }
    unsigned int numInternalNodes() const { return numNodes() - numLeaves(); }
    const uint64_t *nodeKeys() const { return thrust::raw_pointer_cast(_node_keys.data()); }
    const int *childOffsets() const { return thrust::raw_pointer_cast(_child_offsets.data()); }
    const int *parents() const { return thrust::raw_pointer_cast(_parents.data()); }
    const int *levelRange() const { return thrust::raw_pointer_cast(_level_range.data()); }
    const int *nodeToLeaf() const { return thrust::raw_pointer_cast(_node_to_leaf.data()); }

    // TEMPORARY debug check of phase 3 (slow, copies to the host): the internal nodes are exactly the ancestors of
    // the leaves, the nodes are in breadth first order, and every link between parents and children is consistent.
    bool validateInternalNodes() const;

    // Phase 4. The geometry a query needs. Call after buildInternalNodes() (which needs the converged leaves, so also
    // after the last buildLeaves()).
    //   nodeCenters()[i]    center of the box of node i, in the coordinates of the particles
    //   nodeHalfSizes()[i]  half the edge length of that cube
    //   layout()[l]         index in sortedPos() of the first particle of leaf l (not node: use nodeToLeaf()), the
    //                       particles of leaf l are layout()[l] .. layout()[l + 1] - 1. numLeaves() + 1 entries.
    // The boxes are padded by one cell of the finest grid on every side, so a particle whose key was rounded into the
    // neighboring cell by the float arithmetic of sortParticles() is still inside the box of its leaf.
    void buildNodeGeometry();

    const float3 *nodeCenters() const { return thrust::raw_pointer_cast(_node_center.data()); }
    const float *nodeHalfSizes() const { return thrust::raw_pointer_cast(_node_half.data()); }
    const unsigned int *layout() const { return thrust::raw_pointer_cast(_layout.data()); }

    // Phase 5. Handle for querying the finished octree on the device with octreeRadiusQuery. Needs all four build
    // phases of the current step, and is valid until the next time one of them runs.
    OctreeView view() const
    {
        return OctreeView{nodeCenters(), nodeHalfSizes(), childOffsets(), nodeToLeaf(),
                          layout(),      _sorted_ids.addr(), static_cast<int>(numNodes())};
    }

    // TEMPORARY debug check of phase 4 (slow, copies to the host): the layout matches the counts, the particles of
    // every leaf are inside its box and inside its key range, and the boxes of children are inside their parent's.
    bool validateNodeGeometry() const;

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

    // Phase 3, one entry per node unless noted
    thrust::device_vector<uint64_t> _node_keys;
    thrust::device_vector<int> _child_offsets;
    thrust::device_vector<int> _parents;     // (numNodes - 1) / 8 entries, at least 1
    thrust::device_vector<int> _level_range; // OCTREE_MAX_LEVEL + 2 entries
    thrust::device_vector<int> _node_to_leaf;

    // Phase 4
    thrust::device_vector<float3> _node_center;
    thrust::device_vector<float> _node_half;
    thrust::device_vector<unsigned int> _layout; // numLeaves() + 1 entries
};

#endif // OCTREE_CUH
