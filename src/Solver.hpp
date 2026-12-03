#pragma once
#include "GranularParticles.hpp"
#include "KD_Tree.cuh"
#include "Octree.cuh"
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

class Solver {
public:
  Solver(const std::shared_ptr<GranularParticles> &particles)
      : _max_iter(5), _blend_factor(40), _buffer_int(particles->size()),
        _buffer_float(particles->size()), _buffer_float3(particles->size()),
        _pos_t(particles->size()), _num_constraints(particles->size()),
        _buffer_remove(particles->size()), _buffer_split(particles->size()),
        _buffer_merge(particles->size()),
        _buffer_merge_velocity(particles->size()),
        _buffer_merge_count(particles->size()),
        _buffer_merge_lock(particles->size()), _kd_tree(particles->size()),
        _octree(particles->size()) {

    thrust::device_ptr<int> thrust_remove =
        thrust::device_pointer_cast(_buffer_remove.addr());
    thrust::fill(thrust::device, thrust_remove,
                 thrust_remove + particles->size(), 0);

    thrust::device_ptr<float> thrust_merge =
        thrust::device_pointer_cast(_buffer_merge.addr());
    thrust::fill(thrust::device, thrust_merge, thrust_merge + particles->size(),
                 0);

    thrust::device_ptr<int> thrust_merge_count =
        thrust::device_pointer_cast(_buffer_merge_count.addr());
    thrust::fill(thrust::device, thrust_merge_count,
                 thrust_merge_count + particles->size(), 0);

    const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
    thrust::device_ptr<float3> thrust_merge_velocity =
        thrust::device_pointer_cast(_buffer_merge_velocity.addr());
    thrust::fill(thrust::device, thrust_merge_velocity,
                 thrust_merge_velocity + particles->size(), zero);
  }

  void step(std::shared_ptr<GranularParticles> &paticles,
            const std::shared_ptr<GranularParticles> &boundary,
            const DArray<int> &cell_start_particle,
            const DArray<int> &cell_start_boundary, float3 space_size,
            int3 cell_size, float cell_length, float dt, float3 G,
            const float density);
  ~Solver(){};
  void project(std::shared_ptr<GranularParticles> &particles,
               const std::shared_ptr<GranularParticles> &boundaries,
               const DArray<int> &cell_start_granular,
               const DArray<int> &cell_start_boundary, int3 cell_size,
               float3 space_size, float cell_length, int max_iter,
               const float density);
  void update_neighborhood(const std::shared_ptr<GranularParticles> &particles);
  void add_external_force(std::shared_ptr<GranularParticles> &particles,
                          float dt, float3 G);

  void update_particle_positions(std::shared_ptr<GranularParticles> &particles,
                                 float dt);

  void apply_mass_scaling(std::shared_ptr<GranularParticles> &particles);

  void final_update(std::shared_ptr<GranularParticles> &particles, float dt);

  void adaptive_sampling(std::shared_ptr<GranularParticles> &particles,
                         const std::shared_ptr<GranularParticles> &boundaries,
                         const DArray<int> &cell_start_granular,
                         const DArray<int> &cell_start_boundary,
                         const float max_mass, int3 cell_size,
                         float3 space_size, float cell_length,
                         const float density);
  void split(std::shared_ptr<GranularParticles> &particles);
  void distribute_mass(std::shared_ptr<GranularParticles> &particles);

  void upsampled_update(std::shared_ptr<GranularParticles> &particles,
                        const std::shared_ptr<GranularParticles> &boundaries,
                        std::shared_ptr<GranularParticles> &upsampled,
                        const DArray<int> &cell_start_upsampled,
                        const DArray<int> &cell_start_granular,
                        const DArray<int> &cell_start_boundary, int3 cell_size,
                        float3 space_size, float cell_length,
                        const float density);

  int *get_buffer_merge_count_ptr() const { return _buffer_merge_count.addr(); }
  float *get_buffer_merge_ptr() const { return _buffer_merge.addr(); }
  int *get_buffer_remove_ptr() const { return _buffer_remove.addr(); }

  // Use a KD-tree instead of the uniform grid to find the granular neighbors in project(). The boundary
  // particles still use the grid. The tree is built over the predicted positions at the start of every project().
  void set_use_kd_tree(bool use) {
    _use_kd_tree = use;
    if (use)
      _use_octree = false; // only one search structure at a time
  }
  bool get_use_kd_tree() const { return _use_kd_tree; }
  // Same with the octree (Hilbert curve, see Octree.cuh) instead of the KD-tree. The octree is rebuilt at the start
  // of every project() and shares the skin factor and the debug check with the KD-tree.
  void set_use_octree(bool use) {
    _use_octree = use;
    if (use)
      _use_kd_tree = false;
  }
  bool get_use_octree() const { return _use_octree; }
  // Extra search radius for the tree query as a fraction of the largest particle radius. The tree is built once and
  // the particles keep moving during the projection iterations, the margin covers that movement.
  void set_kd_skin_factor(float factor) { _kd_skin_factor = factor; }
  // Debug: after building the tree and again after the projection iterations, compare the contacts found through
  // the tree with brute force for a sample of the particles and print the result. Slow, so it only runs every
  // KD_VERIFY_INTERVAL-th step on a limited sample, leave it off normally.
  void set_kd_verify(bool verify) { _kd_verify = verify; }
  // Same check for the octree
  void set_octree_verify(bool verify) { _octree_verify = verify; }

  void resize(const int size) {
    _buffer_merge_count.resize(size);
    _buffer_merge.resize(size);
    _buffer_remove.resize(size);
  }

  void trigger_explosion(std::shared_ptr<GranularParticles> &particles,
                         float explosion_force);

  void save_particle_stats(const std::string &filename);

  // One entry per adaptive step: (merged, split, particles before the step).
  const std::vector<std::tuple<int, int, int>> &get_particle_stats() const {
    return _particle_stats;
  }

private:
  // Debug check behind set_kd_verify, see there. pos and mass are the arrays the contacts are computed from.
  void check_kd_neighbors(const KDTreeView &tree, const float3 *pos,
                          const float *mass, int num, int density,
                          float r_max, float skin, const char *when);
  // Same as check_kd_neighbors, for the octree
  void check_octree_neighbors(const OctreeView &tree, const float3 *pos,
                              const float *mass, int num, int density,
                              float r_max, float skin, const char *when);

  const int _max_iter;
  const int _blend_factor;
  DArray<int> _buffer_int;
  DArray<float> _buffer_float;
  DArray<float3> _buffer_float3;
  DArray<float3> _pos_t;
  DArray<int> _num_constraints;
  DArray<int> _buffer_remove;
  DArray<int> _buffer_split;
  DArray<float> _buffer_merge;
  DArray<float3> _buffer_merge_velocity;
  DArray<int> _buffer_merge_count;
  DArray<int> _buffer_merge_lock;
  KDTree _kd_tree;
  Octree _octree;
  // TEMPORARY: runs the octree construction and its debug checks every project() call. Set OCTREE_DEBUG=1 in the
  // environment to enable, off by default.
  bool _octree_debug = std::getenv("OCTREE_DEBUG") != nullptr;
  bool _use_kd_tree = false;
  bool _use_octree = false;
  bool _kd_verify = false;
  bool _octree_verify = false;
  int _kd_verify_step = 0; // counts project() calls, the check only runs on some of them
  float _kd_skin_factor = 1.0f;
  int _particles_merging;
  int _particles_splitting;
  std::vector<std::tuple<int, int, int>> _particle_stats;
};
