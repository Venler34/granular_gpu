#include "CUDAFunctions.cuh"
#include "Global.hpp"
#include "GranularParticles.hpp"
#include "Solver.hpp"
#include "Nvtx.hpp"
#include "helper_math.h"
#include <algorithm>
#include <cstdio>
#include <cuda_runtime_api.h>
#include <curand_kernel.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thrust/count.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/host_vector.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/inner_product.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>
#include <thrust/tuple.h>
#include <tuple>
#include <vector>
#include <vector_types.h>

__device__ __constant__ double pi = 3.14159265358979323846;
__device__ __constant__ float r_9 = 493.8271605;
__device__ __constant__ float r_9_b = 1111.1111111;
__device__ __constant__ float target_density = 100.0f; // For water-like density
// __device__ __constant__ float r_9 = 277.7777778;

#define EPSILON_m 1e-4f // Small threshold for comparison

int t_merge_iter = 0;
int t_iter_iter = 0;

void Solver::step(std::shared_ptr<GranularParticles> &particles,
                  const std::shared_ptr<GranularParticles> &boundary,
                  const DArray<int> &cell_start_granular,
                  const DArray<int> &cell_start_boundary, float3 space_size,
                  int3 cell_size, float cell_length, float dt, float3 G,
                  const float density) {
  NVTX_RANGE("Solver::step");

  _buffer_int.resize(particles->size());
  // apply forces
  // update velocity
  add_external_force(particles, dt, G);
  update_particle_positions(particles, dt);
  apply_mass_scaling(particles);

  // update_neighborhood(particles);
  // project constraints
  project(particles, boundary, cell_start_granular, cell_start_boundary,
          cell_size, space_size, cell_length, 5, density);

  final_update(particles, dt);

  thrust::fill(
      thrust::device,
      thrust::device_pointer_cast(particles->get_adaptive_last_step_ptr()),
      thrust::device_pointer_cast(particles->get_adaptive_last_step_ptr() +
                                  particles->size()),
      0);
}

// WARNING: Seems to cause issues with incorrect neighbors
void Solver::update_neighborhood(
    const std::shared_ptr<GranularParticles> &particles) {

  const int num = particles->size();
  CUDA_CALL(cudaMemcpy(_buffer_int.addr(), particles->get_particle_2_cell(),
                       sizeof(int) * num, cudaMemcpyDeviceToDevice));
  // NOTE: might need to fix the value
  thrust::sort_by_key(thrust::device, _buffer_int.addr(),
                      _buffer_int.addr() + num, particles->get_pos().addr());

  return;
}

void Solver::add_external_force(std::shared_ptr<GranularParticles> &particles,
                                float dt, float3 G) {
  NVTX_RANGE("add_external_force");
  const auto dv = dt * G;
  thrust::transform(thrust::device, particles->get_vel_ptr(),
                    particles->get_vel_ptr() + particles->size(),
                    particles->get_vel_ptr(), ThrustHelper::plus<float3>(dv));
}

struct predict_position_functor {
  float dt;

  predict_position_functor(float _dt) : dt(_dt) {}

  __host__ __device__ float3
  operator()(const thrust::tuple<float3, float3> &t) const {
    const float3 &pos = thrust::get<0>(t);
    const float3 &vel = thrust::get<1>(t);
    return make_float3(pos.x + dt * vel.x, pos.y + dt * vel.y,
                       pos.z + dt * vel.z);
  }
};

void Solver::update_particle_positions(
    std::shared_ptr<GranularParticles> &particles, float dt) {
  NVTX_RANGE("update_particle_positions");
  auto begin = thrust::make_zip_iterator(
      thrust::make_tuple(particles->get_pos_ptr(), particles->get_vel_ptr()));
  auto end = thrust::make_zip_iterator(
      thrust::make_tuple(particles->get_pos_ptr() + particles->size(),
                         particles->get_vel_ptr() + particles->size()));

  // Update positions by applying the 'update_position_functor' across the range
  thrust::transform(
      thrust::device, begin, end, _pos_t.addr(),
      // particles->get_pos_ptr(), // Output to the positions buffer
      predict_position_functor(dt));
}

struct mass_scaling_functor {
  // float _min_mass;
  // float _max_mass;
  // float _max_height;
  // float _min_height;

  // mass_scaling_functor(float min_mass, float max_mass, float max_height,
  //                      float min_height)
  //     : _min_mass(min_mass), _max_mass(max_mass), _min_height(min_height),
  //       _max_height(max_height) {}
  mass_scaling_functor() {}
  __host__ __device__ float
  operator()(const thrust::tuple<float, float3> &t) const {
    const float &mass = thrust::get<0>(t);
    const float3 &pos = thrust::get<1>(t);

    return mass * exp(-pos.y);
  }
};

void Solver::apply_mass_scaling(std::shared_ptr<GranularParticles> &particles) {
  NVTX_RANGE("apply_mass_scaling");
  auto begin = thrust::make_zip_iterator(
      thrust::make_tuple(particles->get_mass_ptr(), particles->get_pos_ptr()));
  auto end = thrust::make_zip_iterator(
      thrust::make_tuple(particles->get_mass_ptr() + particles->size(),
                         particles->get_pos_ptr() + particles->size()));

  thrust::transform(thrust::device, begin, end,
                    particles->get_scaled_mass_ptr(), mass_scaling_functor());
}

struct final_velocity_functor {
  float dt;
  float min_speed;   // Speed threshold below which damping is minimal
  float max_speed;   // Speed threshold for maximum damping
  float min_damping; // Minimum damping factor (for low velocities)
  float max_damping; // Maximum damping factor (for high velocities)

  final_velocity_functor(float _dt)
      : dt(_dt),
        min_speed(1.0f),    // Adjust these thresholds based on your simulation
        max_speed(10.0f),   // Adjust these thresholds based on your simulation
        min_damping(0.99f), // Almost no damping for slow particles
        max_damping(0.99f)  // Stronger damping for fast particles
  {}

  __host__ __device__ float3
  operator()(const thrust::tuple<float3, float3, int> &t) const {
    const float dt_inv = 1.0f / dt;
    const float3 &pos = thrust::get<0>(t);
    const float3 &pos_t = thrust::get<1>(t);
    const int &adaptive_last = thrust::get<2>(t);

    // Calculate raw velocity
    float3 vel =
        make_float3(dt_inv * (pos_t.x - pos.x), dt_inv * (pos_t.y - pos.y),
                    dt_inv * (pos_t.z - pos.z));

    // Calculate speed
    float speed = length(vel);

    if (speed < 0.01f) {
      return make_float3(0, 0, 0);
    }

    if (speed > min_speed) {
      // Calculate damping factor based on speed
      float t =
          clamp((speed - min_speed) / (max_speed - min_speed), 0.0f, 1.0f);

      // Smooth interpolation between min and max damping
      float damping = min_damping + (max_damping - min_damping) * t;

      // Apply non-linear damping
      float damping_factor = damping + (1.0f - damping) * expf(-speed * 0.1f);

      // Apply damping
      vel *= damping_factor;

      if (adaptive_last == 1) {
        vel *= 0.98f;
      }
    }

    return vel;
  }
};
void Solver::final_update(std::shared_ptr<GranularParticles> &particles,
                          float dt) {

  // update velocity
  auto begin = thrust::make_zip_iterator(
      thrust::make_tuple(particles->get_pos_ptr(), _pos_t.addr(),
                         particles->get_adaptive_last_step_ptr()));
  auto end = thrust::make_zip_iterator(thrust::make_tuple(
      particles->get_pos_ptr() + particles->size(),
      _pos_t.addr() + particles->size(),
      particles->get_adaptive_last_step_ptr() + particles->size()));

  thrust::transform(
      thrust::device, begin, end, particles->get_vel_ptr(),
      // particles->get_pos_ptr(), // Output to the positions buffer
      final_velocity_functor(dt));

  // update position
  CUDA_CALL(cudaMemcpy(particles->get_pos_ptr(), _pos_t.addr(),
                       sizeof(float3) * particles->size(),
                       cudaMemcpyDeviceToDevice));
}

__device__ void boundary_constraint(float3 &del_p, int &n, const int i,
                                    const float3 pos_p, const float3 *pos_b,
                                    const float *m, int j, const int cell_end,
                                    const int density,
                                    const float *scaled_mass) {
  while (j < cell_end) {
    const float dis = norm3df(pos_p.x - pos_b[j].x, pos_p.y - pos_b[j].y,
                              pos_p.z - pos_b[j].z);

    const float r_i = max(cbrtf((3 * m[i]) / (4 * pi * density)), 0.01f);
    // const float r_i = max(cbrtf((3 * m[i]) / (4 * pi * density)), 0.01f);
    const float mag = dis - (0.01 + r_i);
    const float3 p_12 = pos_p - pos_b[j];

    if (mag < 0.0) {
      const float3 del_p_i = (mag / dis) * p_12;
      const float3 del_p_i_perp =
          del_p_i - dot(del_p_i, p_12) * p_12 / (dis * dis);
      const float del_p_i_norm = norm3df(del_p_i.x, del_p_i.y, del_p_i.z);

      const float del_p_i_perp_norm =
          norm3df(del_p_i_perp.x, del_p_i_perp.y, del_p_i_perp.z);

      float min_fric = min((0.01 + r_i) * 0.8 / del_p_i_perp_norm, 1.0f);

      if (del_p_i_perp_norm < (r_i + 0.01) * 0.8) {
        del_p -= del_p_i;
      } else {
        del_p -= del_p_i * min_fric;
      }
      n++;
    }
    ++j;
  }
  return;
}

__device__ void particles_constraint(float3 &del_p, int &n, int i,
                                     float3 *pos_p, float *m, int j,
                                     const int cell_end, const int density,
                                     int *n_constraints, float3 *delta_pos,
                                     const float *scaled_mass) {
  while (j < cell_end) {
    if (i != j) {
      const float3 p_12 = pos_p[i] - pos_p[j];
      const float inv_m_i = 1 / scaled_mass[i];
      const float inv_m_j = 1 / scaled_mass[j];
      const float inv_m_sum = 1.0 / (inv_m_i + inv_m_j);
      const float r_i = cbrtf((3 * m[i]) / (4 * pi * density));
      const float r_j = cbrtf((3 * m[j]) / (4 * pi * density));
      const float dis =
          norm3df(pos_p[i].x - pos_p[j].x, pos_p[i].y - pos_p[j].y,
                  pos_p[i].z - pos_p[j].z);
      const float mag = (r_i + r_j) - dis;

      if (mag >= 0.0) {
        // del_p -= inv_m_sum * inv_m_i * (mag / dis) * p_12;
        // delta_pos[j] += inv_m_sum * inv_m_j * (mag / dis) * p_12;

        const float3 del_p_i = -inv_m_sum * inv_m_i * (mag / dis) * p_12;
        const float3 del_p_j = inv_m_sum * inv_m_j * (mag / dis) * p_12;

        const float3 del_p_ij = del_p_i - del_p_j;
        const float3 del_p_ij_perp =
            del_p_ij - dot(del_p_ij, p_12) * p_12 / (dis * dis);

        const float del_p_ij_perp_norm =
            norm3df(del_p_ij_perp.x, del_p_ij_perp.y, del_p_ij_perp.z);

        const float min_fric =
            min((r_i + r_j) * 0.8 / del_p_ij_perp_norm, 1.0f);

        if (del_p_ij_perp_norm < (r_i + r_j) * 0.8) {
          del_p -= inv_m_sum * inv_m_i * del_p_ij;
          delta_pos[j] += inv_m_sum * inv_m_i * del_p_ij;
        } else {
          del_p -= inv_m_sum * inv_m_i * del_p_ij * min_fric;
          delta_pos[j] += inv_m_sum * inv_m_i * del_p_ij * min_fric;
        }

        n++;
        n_constraints[j]++;
      }
    }
    ++j;
  }
  return;
}

__global__ void compute_delta_pos(float3 *delta_pos, int *n,
                                  float3 *pos_granular, float3 *pos_boundary,
                                  float *mass_granular, const int num,
                                  int *cell_start_granular,
                                  int *cell_start_boundary,
                                  const int3 cell_size, const float cell_length,
                                  const int density, float *scaled_mass) {

  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

  // out of bounds
  if (i >= num)
    return;
  float3 dp = make_float3(0.0f);

  __syncthreads();

#pragma unroll
  // Loop through the 27 neighboring cells
  for (auto m = 0; m < 27; __syncthreads(), ++m) {
    const auto cellID = particlePos2cellIdx(
        make_int3(pos_granular[i] / cell_length) +
            make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1),
        cell_size);
    if (cellID == (cell_size.x * cell_size.y * cell_size.z))
      continue;
    // contributeDeltaPos_fluid(dp, i, pos_fluid, lambda, massFluid,
    //                          cellStartFluid[cellID], cellStartFluid[cellID +
    //                          1], radius);
    boundary_constraint(dp, n[i], i, pos_granular[i], pos_boundary,
                        mass_granular, cell_start_boundary[cellID],
                        cell_start_boundary[cellID + 1], density, scaled_mass);

    particles_constraint(
        dp, n[i], i, pos_granular, mass_granular, cell_start_granular[cellID],
        cell_start_granular[cellID + 1], density, n, delta_pos, scaled_mass);
  }

  delta_pos[i] = dp;
  return;
}

// Particles further apart than (r_i + r_max) times this factor can't touch. The small slack keeps particles that touch
// exactly at the limit from being dropped by rounding in the squared distance test.
#define KD_CONTACT_SLACK 1.0001f

// The debug check only runs every this many steps, and tests few enough particles that the brute force part (sampled
// particles times all particles) stays around KD_VERIFY_MAX_WORK distance tests, so the kernel can't run long enough
// to trip the GPU watchdog.
#define KD_VERIFY_INTERVAL 30
#define KD_VERIFY_MAX_WORK 200000000LL

// Same as compute_delta_pos, but the granular neighbors come from the KD-tree instead of the grid. The boundary
// particles still use the grid. The tree was built over the predicted positions at the start of project(), while
// pos_granular holds the current ones, so the tree is searched with the margin kd_skin to cover the movement since then:
//   a particle j touches i when |cur_i - cur_j| <= r_i + r_j <= r_i + r_max, and |cur_j - built_j| <= kd_skin,
//   so the leaf holding j is within r_i + r_max + kd_skin of cur_i and is not skipped by the query.
__global__ void compute_delta_pos_kd(
    float3 *delta_pos, int *n, float3 *pos_granular, float3 *pos_boundary,
    float *mass_granular, const int num, int *cell_start_boundary,
    const int3 cell_size, const float cell_length, const int density,
    float *scaled_mass, const KDTreeView tree, const float r_max,
    const float kd_skin) {

  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

  // out of bounds
  if (i >= num)
    return;
  float3 dp = make_float3(0.0f);

  // Boundary particles: 27 neighboring cells of the grid, as in compute_delta_pos
  for (auto m = 0; m < 27; ++m) {
    const auto cellID = particlePos2cellIdx(
        make_int3(pos_granular[i] / cell_length) +
            make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1),
        cell_size);
    if (cellID == (cell_size.x * cell_size.y * cell_size.z))
      continue;

    boundary_constraint(dp, n[i], i, pos_granular[i], pos_boundary,
                        mass_granular, cell_start_boundary[cellID],
                        cell_start_boundary[cellID + 1], density, scaled_mass);
  }

  // Granular particles: every particle in a leaf that the tree query reaches. The exact contact test is in
  // particles_constraint, called with the one element range [j, j + 1)
  const float3 pos_i = pos_granular[i];
  const float r_i = cbrtf((3 * mass_granular[i]) / (4 * pi * density));
  const float reach = (r_i + r_max) * KD_CONTACT_SLACK;
  kdRadiusQuery(tree, pos_i, reach + kd_skin, [&](const int j) {
    const float3 d = pos_i - pos_granular[j];
    if (dot(d, d) > reach * reach)
      return;
    particles_constraint(dp, n[i], i, pos_granular, mass_granular, j, j + 1,
                         density, n, delta_pos, scaled_mass);
  });

  delta_pos[i] = dp;
  return;
}

// Debug check for the KD-tree neighbors. Every sampled particle i (every stride-th one) counts the particles that touch
// it twice: by looping over all particles, and through the tree exactly like compute_delta_pos_kd does. The contact
// test is the one of particles_constraint. counters = {particles where the counts differ, brute force total, tree total}
__global__ void kd_verify_contacts(const float3 *pos, const float *mass,
                                   const int num, const int stride,
                                   const int density, const KDTreeView tree,
                                   const float r_max, const float kd_skin,
                                   int *counters) {
  const int i = (__mul24(blockIdx.x, blockDim.x) + threadIdx.x) * stride;
  if (i >= num)
    return;

  const float3 pos_i = pos[i];
  const float r_i = cbrtf((3 * mass[i]) / (4 * pi * density));

  int brute_force = 0;
  for (int j = 0; j < num; j++) {
    if (j == i)
      continue;
    const float r_j = cbrtf((3 * mass[j]) / (4 * pi * density));
    const float dis = norm3df(pos_i.x - pos[j].x, pos_i.y - pos[j].y,
                              pos_i.z - pos[j].z);
    if ((r_i + r_j) - dis >= 0.0f)
      brute_force++;
  }

  int through_tree = 0;
  const float reach = (r_i + r_max) * KD_CONTACT_SLACK;
  kdRadiusQuery(tree, pos_i, reach + kd_skin, [&](const int j) {
    if (j == i)
      return;
    const float3 d = pos_i - pos[j];
    if (dot(d, d) > reach * reach)
      return;
    const float r_j = cbrtf((3 * mass[j]) / (4 * pi * density));
    const float dis = norm3df(pos_i.x - pos[j].x, pos_i.y - pos[j].y,
                              pos_i.z - pos[j].z);
    if ((r_i + r_j) - dis >= 0.0f)
      through_tree++;
  });

  atomicAdd(&counters[1], brute_force);
  atomicAdd(&counters[2], through_tree);
  if (brute_force != through_tree)
    atomicAdd(&counters[0], 1);
}

void Solver::check_kd_neighbors(const KDTreeView &tree, const float3 *pos,
                                const float *mass, int num, int density,
                                float r_max, float skin, const char *when) {
  if (num <= 0)
    return;

  const int max_samples =
      static_cast<int>(std::max(1LL, std::min(1024LL, KD_VERIFY_MAX_WORK / num)));
  const int stride = std::max(1, num / max_samples);
  const int sampled = (num - 1) / stride + 1;

  DArray<int> counters(3); // zero initialized
  kd_verify_contacts<<<(sampled - 1) / block_size + 1, block_size>>>(
      pos, mass, num, stride, density, tree, r_max, skin, counters.addr());
  CHECK_KERNEL();
  CUDA_CALL(cudaDeviceSynchronize());

  int host[3];
  CUDA_CALL(cudaMemcpy(host, counters.addr(), sizeof(host),
                       cudaMemcpyDeviceToHost));
  printf("KD-tree check (%s): %d of %d sampled particles differ, %d contacts "
         "by brute force, %d through the tree\n",
         when, host[0], sampled, host[1], host[2]);
}

// Same as compute_delta_pos_kd, but the granular neighbors come from the octree. The margin octree_skin works as the
// margin kd_skin of the KD-tree: the octree was built over the positions at the start of project().
__global__ void compute_delta_pos_octree(
    float3 *delta_pos, int *n, float3 *pos_granular, float3 *pos_boundary,
    float *mass_granular, const int num, int *cell_start_boundary,
    const int3 cell_size, const float cell_length, const int density,
    float *scaled_mass, const OctreeView tree, const float r_max,
    const float octree_skin) {

  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;

  // out of bounds
  if (i >= num)
    return;
  float3 dp = make_float3(0.0f);

  // Boundary particles: 27 neighboring cells of the grid, as in compute_delta_pos
  for (auto m = 0; m < 27; ++m) {
    const auto cellID = particlePos2cellIdx(
        make_int3(pos_granular[i] / cell_length) +
            make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1),
        cell_size);
    if (cellID == (cell_size.x * cell_size.y * cell_size.z))
      continue;

    boundary_constraint(dp, n[i], i, pos_granular[i], pos_boundary,
                        mass_granular, cell_start_boundary[cellID],
                        cell_start_boundary[cellID + 1], density, scaled_mass);
  }

  // Granular particles: every particle in a leaf that the octree query reaches
  const float3 pos_i = pos_granular[i];
  const float r_i = cbrtf((3 * mass_granular[i]) / (4 * pi * density));
  const float reach = (r_i + r_max) * KD_CONTACT_SLACK;
  octreeRadiusQuery(tree, pos_i, reach + octree_skin, [&](const int j) {
    const float3 d = pos_i - pos_granular[j];
    if (dot(d, d) > reach * reach)
      return;
    particles_constraint(dp, n[i], i, pos_granular, mass_granular, j, j + 1,
                         density, n, delta_pos, scaled_mass);
  });

  delta_pos[i] = dp;
  return;
}

// Debug check for the octree neighbors, same as kd_verify_contacts.
// counters = {particles where the counts differ, brute force total, octree total}
__global__ void octree_verify_contacts(const float3 *pos, const float *mass,
                                       const int num, const int stride,
                                       const int density,
                                       const OctreeView tree,
                                       const float r_max,
                                       const float octree_skin,
                                       int *counters) {
  const int i = (__mul24(blockIdx.x, blockDim.x) + threadIdx.x) * stride;
  if (i >= num)
    return;

  const float3 pos_i = pos[i];
  const float r_i = cbrtf((3 * mass[i]) / (4 * pi * density));

  int brute_force = 0;
  for (int j = 0; j < num; j++) {
    if (j == i)
      continue;
    const float r_j = cbrtf((3 * mass[j]) / (4 * pi * density));
    const float dis = norm3df(pos_i.x - pos[j].x, pos_i.y - pos[j].y,
                              pos_i.z - pos[j].z);
    if ((r_i + r_j) - dis >= 0.0f)
      brute_force++;
  }

  int through_tree = 0;
  const float reach = (r_i + r_max) * KD_CONTACT_SLACK;
  octreeRadiusQuery(tree, pos_i, reach + octree_skin, [&](const int j) {
    if (j == i)
      return;
    const float3 d = pos_i - pos[j];
    if (dot(d, d) > reach * reach)
      return;
    const float r_j = cbrtf((3 * mass[j]) / (4 * pi * density));
    const float dis = norm3df(pos_i.x - pos[j].x, pos_i.y - pos[j].y,
                              pos_i.z - pos[j].z);
    if ((r_i + r_j) - dis >= 0.0f)
      through_tree++;
  });

  atomicAdd(&counters[1], brute_force);
  atomicAdd(&counters[2], through_tree);
  if (brute_force != through_tree)
    atomicAdd(&counters[0], 1);
}

void Solver::check_octree_neighbors(const OctreeView &tree, const float3 *pos,
                                    const float *mass, int num, int density,
                                    float r_max, float skin,
                                    const char *when) {
  if (num <= 0)
    return;

  const int max_samples =
      static_cast<int>(std::max(1LL, std::min(1024LL, KD_VERIFY_MAX_WORK / num)));
  const int stride = std::max(1, num / max_samples);
  const int sampled = (num - 1) / stride + 1;

  DArray<int> counters(3); // zero initialized
  octree_verify_contacts<<<(sampled - 1) / block_size + 1, block_size>>>(
      pos, mass, num, stride, density, tree, r_max, skin, counters.addr());
  CHECK_KERNEL();
  CUDA_CALL(cudaDeviceSynchronize());

  int host[3];
  CUDA_CALL(cudaMemcpy(host, counters.addr(), sizeof(host),
                       cudaMemcpyDeviceToHost));
  printf("Octree check (%s): %d of %d sampled particles differ, %d contacts "
         "by brute force, %d through the octree\n",
         when, host[0], sampled, host[1], host[2]);
}

struct change_position_functor {

  change_position_functor() {}

  __host__ __device__ float3
  operator()(const thrust::tuple<float3, int, float3> &t) const {
    const float3 &del_pos = thrust::get<0>(t);
    const int &n = max(1, thrust::get<1>(t));
    const float3 &pos_t = thrust::get<2>(t);
    return pos_t + del_pos / n;
  }
};

void Solver::project(std::shared_ptr<GranularParticles> &particles,
                     const std::shared_ptr<GranularParticles> &boundaries,
                     const DArray<int> &cell_start_granular,
                     const DArray<int> &cell_start_boundary, int3 cell_size,
                     float3 space_size, float cell_length, int max_iter,
                     const float density) {
  NVTX_RANGE("Solver::project");

  int iter = 0;
  int stab_iter = 0;
  const float3 zero = make_float3(0.0f, 0.0f, 0.0f);
  const int num = particles->size();

  // KD-tree over the predicted positions, built once and used by every iteration below
  const bool kd_check =
      _use_kd_tree && _kd_verify && (_kd_verify_step++ % KD_VERIFY_INTERVAL == 0);
  KDTreeView kd_view{nullptr, nullptr, 0};
  float kd_r_max = 0.0f;
  float kd_skin = 0.0f;
  if (_use_kd_tree) {
    NVTX_RANGE("KD tree build + view");
    _kd_tree.constructKDTree(_pos_t.addr(), num);
    kd_view = _kd_tree.view();

    // Largest particle radius, the radius comes from the mass as in particles_constraint. The kernels take the
    // density as an int, so use the same value here.
    const float max_mass =
        thrust::reduce(thrust::device, particles->get_mass_ptr(),
                       particles->get_mass_ptr() + num, 0.0f,
                       thrust::maximum<float>());
    kd_r_max = cbrtf((3.0f * max_mass) /
                     (4.0f * 3.14159265358979f * static_cast<int>(density)));
    kd_skin = _kd_skin_factor * kd_r_max;

    if (kd_check) {
      check_kd_neighbors(kd_view, _pos_t.addr(), particles->get_mass_ptr(), num,
                         density, kd_r_max, kd_skin, "after build");
    }
  }

  // Octree over the predicted positions, built once and used by every iteration below. Also built (and checked
  // phase by phase) when OCTREE_DEBUG is set, see _octree_debug.
  const bool octree_check =
      _use_octree && _octree_verify && (_kd_verify_step++ % KD_VERIFY_INTERVAL == 0);
  OctreeView octree_view{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0};
  float octree_r_max = 0.0f;
  float octree_skin = 0.0f;
  if (_use_octree || _octree_debug) {
    NVTX_RANGE("Octree build + view");
    _octree.sortParticles(_pos_t.addr(), num);
    const int octree_rounds = _octree.buildLeaves();
    _octree.buildInternalNodes();
    _octree.buildNodeGeometry();
    octree_view = _octree.view();

    if (_octree_debug) {
      _octree.validateSort(_pos_t.addr());
      printf("Octree: %d rounds, %u leaves\n", octree_rounds,
             _octree.numLeaves());
      _octree.validateLeaves();
      _octree.validateInternalNodes();
      _octree.validateNodeGeometry();
    }

    // Largest particle radius, as for the KD-tree
    const float max_mass =
        thrust::reduce(thrust::device, particles->get_mass_ptr(),
                       particles->get_mass_ptr() + num, 0.0f,
                       thrust::maximum<float>());
    octree_r_max = cbrtf((3.0f * max_mass) /
                         (4.0f * 3.14159265358979f * static_cast<int>(density)));
    octree_skin = _kd_skin_factor * octree_r_max;

    if (octree_check) {
      check_octree_neighbors(octree_view, _pos_t.addr(),
                             particles->get_mass_ptr(), num, density,
                             octree_r_max, octree_skin, "after build");
    }
  }

  // One evaluation of the position corrections, with the grid or with the tree
  auto compute_corrections = [&]() {
    if (_use_octree) {
      compute_delta_pos_octree<<<(num - 1) / block_size + 1, block_size>>>(
          _buffer_float3.addr(), _num_constraints.addr(), _pos_t.addr(),
          boundaries->get_pos_ptr(), particles->get_mass_ptr(), num,
          cell_start_boundary.addr(), cell_size, cell_length, density,
          particles->get_scaled_mass_ptr(), octree_view, octree_r_max,
          octree_skin);
    } else if (_use_kd_tree) {
      compute_delta_pos_kd<<<(num - 1) / block_size + 1, block_size>>>(
          _buffer_float3.addr(), _num_constraints.addr(), _pos_t.addr(),
          boundaries->get_pos_ptr(), particles->get_mass_ptr(), num,
          cell_start_boundary.addr(), cell_size, cell_length, density,
          particles->get_scaled_mass_ptr(), kd_view, kd_r_max, kd_skin);
    } else {
      compute_delta_pos<<<(num - 1) / block_size + 1, block_size>>>(
          _buffer_float3.addr(), _num_constraints.addr(), _pos_t.addr(),
          boundaries->get_pos_ptr(), particles->get_mass_ptr(), num,
          cell_start_granular.addr(), cell_start_boundary.addr(), cell_size,
          cell_length, density, particles->get_scaled_mass_ptr());
    }
  };

  while (stab_iter < 3) {
    NVTX_RANGE("stabilization iteration");

    // reset change in position and number of elements
    thrust::device_ptr<float3> thrust_buffer_float_3 =
        thrust::device_pointer_cast(_buffer_float3.addr());
    thrust::fill(thrust_buffer_float_3, thrust_buffer_float_3 + num, zero);

    thrust::device_ptr<int> thrust_num_constraints =
        thrust::device_pointer_cast(_num_constraints.addr());

    thrust::fill(thrust_num_constraints, thrust_num_constraints + num, 0);

    // calculate change in positon
    compute_corrections();

    // update the position
    auto begin_p = thrust::make_zip_iterator(
        thrust::make_tuple(_buffer_float3.addr(), _num_constraints.addr(),
                           particles->get_pos_ptr()));

    auto end_p = thrust::make_zip_iterator(thrust::make_tuple(
        _buffer_float3.addr() + num, _num_constraints.addr() + num,
        particles->get_pos_ptr() + num));

    thrust::transform(
        thrust::device, begin_p, end_p, particles->get_pos_ptr(),
        // particles->get_pos_ptr(), // Output to the positions buffer
        change_position_functor());

    // update chage in position
    auto begin_del_p = thrust::make_zip_iterator(thrust::make_tuple(
        _buffer_float3.addr(), _num_constraints.addr(), _pos_t.addr()));

    auto end_del_p = thrust::make_zip_iterator(
        thrust::make_tuple(_buffer_float3.addr() + num,
                           _num_constraints.addr() + num, _pos_t.addr() + num));

    thrust::transform(
        thrust::device, begin_del_p, end_del_p, _pos_t.addr(),
        // particles->get_pos_ptr(), // Output to the positions buffer
        change_position_functor());

    stab_iter++;
  }

  while (iter < max_iter) {
    NVTX_RANGE("projection iteration");

    // reset delta p and num constraints
    thrust::device_ptr<float3> thrust_buffer_float_3 =
        thrust::device_pointer_cast(_buffer_float3.addr());
    thrust::fill(thrust_buffer_float_3, thrust_buffer_float_3 + num, zero);

    thrust::device_ptr<int> thrust_num_constraints =
        thrust::device_pointer_cast(_num_constraints.addr());

    thrust::fill(thrust_num_constraints, thrust_num_constraints + num, 0);


    compute_corrections();
    //
    auto begin = thrust::make_zip_iterator(thrust::make_tuple(
        _buffer_float3.addr(), _num_constraints.addr(), _pos_t.addr()));

    auto end = thrust::make_zip_iterator(
        thrust::make_tuple(_buffer_float3.addr() + num,
                           _num_constraints.addr() + num, _pos_t.addr() + num));

    thrust::transform(
        thrust::device, begin, end, _pos_t.addr(),
        // particles->get_pos_ptr(), // Output to the positions buffer
        change_position_functor());

    iter++;
  }

  if (octree_check) {
    check_octree_neighbors(octree_view, _pos_t.addr(), particles->get_mass_ptr(),
                           num, density, octree_r_max, octree_skin,
                           "after projection");
  }

  // The positions have moved since the tree was built, check that the margin was enough
  if (kd_check) {
    check_kd_neighbors(kd_view, _pos_t.addr(), particles->get_mass_ptr(), num,
                       density, kd_r_max, kd_skin, "after projection");
  }
}

__device__ bool should_merge(int i, int j, float3 pos_i, float3 pos_j) {
  // Use particle positions to create a consistent merge order
  if (pos_i.x != pos_j.x)
    return pos_i.x < pos_j.x;
  if (pos_i.y != pos_j.y)
    return pos_i.y < pos_j.y;
  if (pos_i.z != pos_j.z)
    return pos_i.z < pos_j.z;
  return i < j; // fallback to index comparison only if positions are identical
}

__global__ void
merge_mark_gpu(const int num, float3 *pos_granular, float *mass_granular,
               float3 *vel_granular, int *surface, float *surface_distance,
               int *num_surface_neighbors, int *remove, float *merge,
               float3 *merge_velocity, int *cell_start_granular, float max_mass,
               const int3 cell_size, const float cell_length, int *merge_lock) {
  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;
  if (i >= num)
    return;

  // Only non-surface particles that aren't already marked
  // if (surface[i] != 0 || atomicOr(&remove[i], 0) != 0 ||
  //     num_surface_neighbors[i] > 3)
  //   return;

  float mass_i = mass_granular[i];
  if (surface[i] != 0 || atomicOr(&remove[i], 0) != 0 || mass_i < 1.0f ||
      mass_i >= max_mass || surface_distance[i] < 100.0f) {
    return;
  }

  float3 pos_i = pos_granular[i];
  float3 vel_i = vel_granular[i];
  float closest_dis = 1000.0f;
  int closest_index = -1;

  float local_density = 0.0f;
  int local_count = 0;

#pragma unroll
  for (auto m = 0; m < 27; __syncthreads(), ++m) {
    const auto cellID = particlePos2cellIdx(
        make_int3(pos_i / cell_length) +
            make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1),
        cell_size);

    if (cellID == (cell_size.x * cell_size.y * cell_size.z))
      continue;

    int j = cell_start_granular[cellID];
    while (j < cell_start_granular[cellID + 1] && j < num) {
      // if (j <= i || atomicOr(&remove[j], 0) != 0 || surface[j] != 0 ||
      //     num_surface_neighbors[j] > 3) {
      //

      float dis = length(pos_i - pos_granular[j]);
      if (dis < 0.035) {
        local_density += mass_granular[j];
        local_count++;
      }

      if (j <= i || atomicOr(&remove[j], 0) != 0 || surface[j] != 0 ||
          surface_distance[i] < 100.0f) {
        j++;
        continue;
      }

      // Only merge if combined mass is valid
      float combined_mass = mass_i + mass_granular[j];
      if (combined_mass > max_mass) {
        j++;
        continue;
      }

      float3 p_j = pos_granular[j];
      // float dis = length(pos_i - p_j);
      // float dis = norm3df(pos_i.x - p_j.x, pos_i.y - p_j.y, pos_i.z - p_j.z);

      if (dis < 0.035) {
        if (dis < closest_dis) {
          closest_dis = dis;
          closest_index = j;
        }
      }
      j++;
    }
  }

  // Only proceed if we found a merge candidate
  if (local_count > 0) {
    local_density /= local_count;

    if (closest_index != -1) {
      if (atomicCAS(&remove[i], 0, -1) == 0 && surface[i] == 0 &&
          surface_distance[i] > 100.0f) {
        if (atomicCAS(&remove[closest_index], 0, -1) == 0 &&
            surface[closest_index] == 0 &&
            surface_distance[closest_index] > 100.0f) {
          atomicExch(&merge[closest_index], mass_i);
          atomicExch(&merge[i], -mass_i);

          const float m_t = 1 / (mass_i + mass_granular[closest_index]);
          float3 vel_t =
              m_t * (mass_i * vel_i + mass_granular[closest_index] *
                                          vel_granular[closest_index]);

          atomicExch(&merge_velocity[closest_index].x, vel_t.x);
          atomicExch(&merge_velocity[closest_index].y, vel_t.y);
          atomicExch(&merge_velocity[closest_index].z, vel_t.z);

          atomicExch(&merge_velocity[i].x, -vel_t.x);
          atomicExch(&merge_velocity[i].y, -vel_t.y);
          atomicExch(&merge_velocity[i].z, -vel_t.z);

          float3 merge_vel = vel_t; // Your existing merged velocity calculation

          // Apply density-dependent velocity correction
          float density_factor = min(1.0f, local_density / target_density);
          merge_vel *=
              (1.0f + (1.0f - density_factor) *
                          0.1f); // Boost velocity in less dense regions

          // Update merged velocity
          atomicExch(&merge_velocity[closest_index].x, merge_vel.x);
          atomicExch(&merge_velocity[closest_index].y, merge_vel.y);
          atomicExch(&merge_velocity[closest_index].z, merge_vel.z);

          // printf("Merge set up: particle %d (mass %.3f) -> particle %d (mass
          // "
          //        "%.3f)\n",
          //        i, mass_i, closest_index, mass_granular[closest_index]);
        } else {
          atomicExch(&remove[i], 0);
        }
      }
    }
  }
}
__device__ bool isAlmostZero(float x) {
  return fabsf(x) < EPSILON_m; // fabsf for single precision
}

__global__ void merge_count_gpu(const int num, float *mass_del,
                                float *mass_granular, float3 *vel_granular,
                                int *merge_count, int *remove, float3 *vel_del,
                                const int blend_factor,
                                int *adaptive_last_step) {
  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;
  if (i >= num)
    return;

  if (remove[i] == -1) {
    int old_count = atomicAdd(&merge_count[i], 1);
    const float delta = mass_del[i] / blend_factor;
    const float3 delta_vel = vel_del[i] / blend_factor;
    mass_granular[i] += delta;
    adaptive_last_step[i] = 1;
    vel_granular[i] += delta_vel;

    // Debug
    // printf("Particle %d: step %d/%d, mass %.3f, delta %.3f\n", i, old_count +
    // 1,
    //        blend_factor, mass_granular[i], delta);

    if (old_count + 1 == blend_factor) {
      if (mass_del[i] < 0.000f) {
        // Only mark for removal if this particle is giving mass
        atomicExch(&remove[i], 1);
        adaptive_last_step[i] = 0;
        // printf("Particle %d marked for removal (final mass %.3f)\n", i,
        //        mass_granular[i]);
      } else {
        atomicExch(&remove[i], 0);
        // printf("Particle %d merge complete (final mass %.3f)\n", i,
        // mass_granular[i]);
      }
      atomicExch(&merge_count[i], 0);
      atomicExch(&mass_del[i], 0.0f);
      // vel_granular[i].x = 0;
      // vel_granular[i].y = 0;
      // vel_granular[i].z = 0;
    }
  }
}

struct SplitParticle {
  float3 pos;
  float3 vel;
  float mass;
  bool valid;
};

__device__ bool
check_neighborhood(float3 pos, float3 *pos_granular, float3 *pos_boundary,
                   int *cell_start_granular, int *cell_start_boundary,
                   const int3 cell_size, const float cell_length,
                   const float r_i, float3 &empty_cell_center,
                   int &neighbor_count) {
  neighbor_count = 0;
  bool found_empty = false;
  const float max_dist = 2.0f * r_i;

  // Loop through the 27 neighboring cells
  for (int m = 0; m < 27; m++) {
    const auto cellID = particlePos2cellIdx(
        make_int3(pos / cell_length) +
            make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1),
        cell_size);

    if (cellID == (cell_size.x * cell_size.y * cell_size.z))
      continue;

    int j = cell_start_granular[cellID];

    // Check if cell is empty (but not the center cell)
    if (!found_empty && m != 13) { // m == 13 is the center cell
      if (cell_start_granular[cellID] == cell_start_granular[cellID + 1] &&
          cell_start_boundary[cellID] == cell_start_boundary[cellID + 1]) {
        // Calculate cell center position
        int3 cell_pos = make_int3(pos / cell_length) +
                        make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1);
        empty_cell_center = make_float3((cell_pos.x + 0.5f) * (cell_length),
                                        (cell_pos.y + 0.5f) * (cell_length),
                                        (cell_pos.z + 0.5f) * (cell_length));

        // const float dis = length(pos - empty_cell_center);

        found_empty = true;
      }
    }

    // Count granular neighbors in this cell
    // int j = cell_start_granular[cellID];
    // while (j < cell_start_granular[cellID + 1]) {
    //   const float3 pos_j = pos_granular[j];
    //   const float dis = length(pos - pos_j);
    //   if (dis > 0.0f && dis < max_dist) { // Exclude self
    //     neighbor_count++;
    //     if (neighbor_count >= 5) {
    //       return false; // Too many neighbors
    //     }
    //   }
    //   j++;
    // }

    // Count boundary neighbors in this cell
    j = cell_start_boundary[cellID];
    while (j < cell_start_boundary[cellID + 1]) {
      const float3 pos_j = pos_boundary[j];
      const float dis = length(pos - pos_j);
      if (dis < max_dist) {
        neighbor_count++;
        if (neighbor_count >= 1) {
          return false;
        }
      }
      j++;
    }
  }

  return found_empty; // Must have found an empty cell and have fewer than 5
                      // neighbors
}

__global__ void split_gpu(const int num, float3 *pos_granular,
                          float *mass_granular, float3 *vel_granular,
                          float3 *pos_boundary, int *surface, int *remove,
                          float *merge, int *cell_start_granular,
                          int *cell_start_boundary, const float max_mass,
                          const int3 cell_size, SplitParticle *split_particles,
                          int *split_count, const float density,
                          const float cell_length, int *adaptive_last_step) {

  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;
  if (i >= num)
    return;

  // Check if particle is marked for removal or is a surface particle
  if (atomicOr(&remove[i], 0) != 0 || surface[i] != 1 ||
      mass_granular[i] <= 2.0f) {
    return;
  }

  const float r_i = cbrtf((3 * mass_granular[i]) / (4 * PI * density));

  // Check neighborhood in a single pass
  float3 empty_cell_center;
  int neighbor_count;
  if (!check_neighborhood(pos_granular[i], pos_granular, pos_boundary,
                          cell_start_granular, cell_start_boundary, cell_size,
                          cell_length, r_i, empty_cell_center,
                          neighbor_count)) {
    return; // Either too many neighbors or no empty cells
  }

  // Atomic operation to reserve space for new particle
  int new_idx = atomicAdd(split_count, 1);

  // Create new particle
  SplitParticle new_particle;
  new_particle.mass = mass_granular[i] / 2.0f;
  new_particle.vel = vel_granular[i];
  new_particle.pos = empty_cell_center;
  new_particle.valid = true;

  // Update original particle
  mass_granular[i] = new_particle.mass;

  // Store new particle data
  split_particles[new_idx] = new_particle;
  adaptive_last_step[i] = 1;
}
// Define the extraction kernel properly
__global__ void extract_split_particles_kernel(SplitParticle *splits,
                                               float *masses, float3 *positions,
                                               float3 *velocities,
                                               int split_count) {

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= split_count)
    return;

  if (splits[idx].valid) {
    masses[idx] = splits[idx].mass;
    positions[idx] = splits[idx].pos;
    velocities[idx] = splits[idx].vel;
  }
}

struct merge_functor {

  merge_functor() {}

  __host__ __device__ float3
  operator()(const thrust::tuple<float, float> &t) const {
    const float &mass = thrust::get<0>(t);
  }
};

// Host function
void Solver::adaptive_sampling(
    std::shared_ptr<GranularParticles> &particles,
    const std::shared_ptr<GranularParticles> &boundaries,
    const DArray<int> &cell_start_granular,
    const DArray<int> &cell_start_boundary, const float max_mass,
    int3 cell_size, float3 space_size, float cell_length, const float density) {
  NVTX_RANGE("adaptive_sampling");
  const int num = particles->size();
  if (num == 0) {
    return;
  }

  // stuff to save number of particles merging and splitting
  int initial_particle_count = num;
  int particles_splitting = 0;

  // std::vector<float> initial_masses(num);
  // std::vector<float3> initial_positions(num);
  // std::vector<float3> initial_velocities(num);
  // std::vector<int> remove_flags(num);
  // std::vector<float> merge_values(num);

  // // Copy initial data to host
  // CUDA_CALL(cudaMemcpy(initial_masses.data(), particles->get_mass_ptr(),
  //                      sizeof(float) * num, cudaMemcpyDeviceToHost));
  // CUDA_CALL(cudaMemcpy(initial_positions.data(), particles->get_pos_ptr(),
  //                      sizeof(float3) * num, cudaMemcpyDeviceToHost));
  // CUDA_CALL(cudaMemcpy(initial_velocities.data(), particles->get_vel_ptr(),
  //                      sizeof(float3) * num, cudaMemcpyDeviceToHost));
  // CUDA_CALL(cudaMemcpy(remove_flags.data(), _buffer_remove.addr(),
  //                      sizeof(int) * num, cudaMemcpyDeviceToHost));
  // CUDA_CALL(cudaMemcpy(merge_values.data(), _buffer_merge.addr(),
  //                      sizeof(float) * num, cudaMemcpyDeviceToHost));

  // cudaDeviceSynchronize();

  try {
    // old mass

    // auto m_t = thrust::device_pointer_cast(particles->get_mass_ptr());

    // DArray<float> old_masses(particles->size());
    // CUDA_CALL(cudaMemcpy(old_masses.addr(), particles->get_mass_ptr(),
    //                      sizeof(float) * particles->size(),
    //                      cudaMemcpyDeviceToDevice));

    // const float old_mass =
    //     thrust::reduce(m_t, m_t + num, 0, thrust::plus<float>());
    // //
    // thrust::fill(
    //     thrust::device,
    //     thrust::device_pointer_cast(_buffer_merge_lock.addr()),
    //     thrust::device_pointer_cast(_buffer_merge_lock.addr() + num), 0);

    // Run merge kernel
    if (t_merge_iter == 1) {
      merge_mark_gpu<<<(num + block_size - 1) / block_size, block_size>>>(
          num, particles->get_pos_ptr(), particles->get_mass_ptr(),
          particles->get_vel_ptr(), particles->get_surface_ptr(),
          particles->get_surface_distance_ptr(),
          particles->get_num_surface_ptr(), _buffer_remove.addr(),
          _buffer_merge.addr(), _buffer_merge_velocity.addr(),
          cell_start_granular.addr(), max_mass, cell_size, cell_length,
          _buffer_merge_lock.addr());

      t_merge_iter = 0;
    }
    t_merge_iter++;

    // Print info about particles being removed
    // std::vector<int> host_remove(num);
    // std::vector<float> host_mass(num);
    // CUDA_CALL(cudaMemcpy(host_remove.data(), _buffer_remove.addr(),
    //                      sizeof(int) * num, cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(host_mass.data(), particles->get_mass_ptr(),
    //                      sizeof(float) * num, cudaMemcpyDeviceToHost));

    // int removal_count = 0;
    // std::cout << "Particles marked for removal (mass):\n";
    // for (int i = 0; i < num; i++) {
    //   if (host_remove[i] == 1) {
    //     removal_count++;
    //     std::cout << "Particle " << i << ": mass = " << host_mass[i]
    //               << ", remove flag = " << host_remove[i]
    //               << ", merge mass delta = ";

    //     // Get merge mass delta for this particle
    //     float merge_delta;
    //     CUDA_CALL(cudaMemcpy(&merge_delta, &_buffer_merge.addr()[i],
    //                          sizeof(float), cudaMemcpyDeviceToHost));
    //     std::cout << merge_delta << "\n";
    //   }
    // }
    // std::cout << "Total particles marked for removal: " << removal_count
    //           << "\n";

    // Run split kernel

    // thrust::transform(thrust::device, particles->get_mass_ptr(),
    //                   particles->get_mass_ptr() + num,
    //                   _buffer_merge.addr(), particles->get_mass_ptr(),
    //                   thrust::plus<float>());
    //

    CUDA_CALL(cudaDeviceSynchronize());

    merge_count_gpu<<<(num + block_size - 1) / block_size, block_size>>>(
        num, _buffer_merge.addr(), particles->get_mass_ptr(),
        particles->get_vel_ptr(), _buffer_merge_count.addr(),
        _buffer_remove.addr(), _buffer_merge_velocity.addr(), _blend_factor,
        particles->get_adaptive_last_step_ptr());

    CUDA_CALL(cudaDeviceSynchronize());

    // Create and initialize split counter on device
    // Allocate space for split particles
    DArray<SplitParticle> split_particles(num); // Maximum possible splits
    int host_split_count = 0;

    int *d_split_count;
    CUDA_CALL(cudaMalloc(&d_split_count, sizeof(int)));
    CUDA_CALL(cudaMemcpy(d_split_count, &host_split_count, sizeof(int),
                         cudaMemcpyHostToDevice));
    // Run split kernel
    split_gpu<<<(num + block_size - 1) / block_size, block_size>>>(
        num, particles->get_pos_ptr(), particles->get_mass_ptr(),
        particles->get_vel_ptr(), boundaries->get_pos_ptr(),
        particles->get_surface_ptr(), _buffer_remove.addr(),
        _buffer_merge.addr(), cell_start_granular.addr(),
        cell_start_boundary.addr(), max_mass, cell_size, split_particles.addr(),
        d_split_count, density, cell_length,
        particles->get_adaptive_last_step_ptr());

    // // Print final state before removal
    // std::cout << "\nFinal state before removal:\n";
    // CUDA_CALL(cudaMemcpy(host_mass.data(), particles->get_mass_ptr(),
    //                      sizeof(float) * num, cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(host_remove.data(), _buffer_remove.addr(),
    //                      sizeof(int) * num, cudaMemcpyDeviceToHost));
    //
    // for (int i = 0; i < num; i++) {
    //   if (host_remove[i] == 1) {
    //     std::cout << "Particle " << i << ": final mass = " << host_mass[i]
    //               << "\n";
    //   }
    // }
    //
    // remove elements
    // Copy arrays from device to host for checking mass changes
    // std::vector<int> host_remove(particles->size());
    // std::vector<float> host_old_masses(particles->size());
    // std::vector<int> host_merge(particles->size());
    // std::vector<float> host_current_masses(particles->size());

    // CUDA_CALL(cudaMemcpy(host_remove.data(), _buffer_remove.addr(),
    //                      sizeof(int) * particles->size(),
    //                      cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(host_old_masses.data(), old_masses.addr(),
    //                      sizeof(float) * particles->size(),
    //                      cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(host_merge.data(), _buffer_merge.addr(),
    //                      sizeof(float) * particles->size(),
    //                      cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(host_current_masses.data(),
    // particles->get_mass_ptr(),
    //                      sizeof(float) * particles->size(),
    //                      cudaMemcpyDeviceToHost));

    // for (int i = 0; i < particles->size(); i++) {
    //   if (host_remove[i] == 0) {
    //     // Print masses that changed when they shouldn't have
    //     if (host_old_masses[i] != host_current_masses[i]) {
    //       std::cout << "Particle " << i << " mass changed unexpectedly from "
    //                 << host_old_masses[i] << " to " << host_current_masses[i]
    //                 << std::endl;
    //     }
    //   }
    // }

    CUDA_CALL(cudaDeviceSynchronize());

    // Count particles marked for removal before compacting
    int particles_to_remove = 0;
    thrust::device_ptr<int> d_remove_ptr =
        thrust::device_pointer_cast(_buffer_remove.addr());
    particles_to_remove =
        thrust::count_if(d_remove_ptr, d_remove_ptr + num,
                         [] __device__(int x) { return x == 1; });

    try {
      particles->remove_elements(_buffer_remove);
    } catch (const std::exception &e) {
      std::cerr << "Error compacting particles: " << e.what() << std::endl;
      throw;
    }

    try {
      _buffer_merge_count.compact(_buffer_remove);
    } catch (const std::exception &e) {
      std::cerr << "Error compacting merge count: " << e.what() << std::endl;
      throw;
    }

    try {
      _buffer_merge.compact(_buffer_remove);
    } catch (const std::exception &e) {
      std::cerr << "Error compacting merge buffer: " << e.what() << std::endl;
      throw;
    }

    try {
      _buffer_remove.compact(_buffer_remove);
    } catch (const std::exception &e) {
      std::cerr << "Error compacting remove buffer: " << e.what() << std::endl;
      throw;
    }

    CUDA_CALL(cudaDeviceSynchronize());
    // Get new size after compacting
    // const int new_num = particles->size();

    // // Get final state
    // std::vector<float> final_masses(new_num);
    // std::vector<float3> final_positions(new_num);
    // std::vector<float3> final_velocities(new_num);

    // CUDA_CALL(cudaMemcpy(final_masses.data(), particles->get_mass_ptr(),
    //                      sizeof(float) * new_num, cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(final_positions.data(), particles->get_pos_ptr(),
    //                      sizeof(float3) * new_num, cudaMemcpyDeviceToHost));
    // CUDA_CALL(cudaMemcpy(final_velocities.data(), particles->get_vel_ptr(),
    //                      sizeof(float3) * new_num, cudaMemcpyDeviceToHost));

    // // First, create a mapping of original to new indices
    // std::vector<int> index_mapping(num, -1); // Initialize all to -1
    // int new_idx = 0;
    // for (int i = 0; i < num; i++) {
    //   if (remove_flags[i] != 1) { // If particle survives
    //     index_mapping[i] = new_idx++;
    //   }
    // }

    // // Now verify ordering is maintained
    // bool ordering_maintained = true;
    // for (int old_idx = 0; old_idx < num; old_idx++) {
    //   if (remove_flags[old_idx] != 1) { // If this particle survived
    //     int new_idx = index_mapping[old_idx];

    //     // Check mass, accounting for merge values
    //     if (std::abs(final_masses[new_idx] - initial_masses[old_idx]) > 1e-6
    //     &&
    //         std::abs(final_masses[new_idx] - (initial_masses[old_idx] +
    //                                           merge_values[old_idx])) > 1e-6)
    //                                           {
    //       std::cout << "Mass mismatch for particle that moved from " <<
    //       old_idx
    //                 << " to " << new_idx << std::endl;
    //       std::cout << "Original mass: " << initial_masses[old_idx]
    //                 << std::endl;
    //       std::cout << "Merge value: " << merge_values[old_idx] << std::endl;
    //       std::cout << "Final mass: " << final_masses[new_idx] << std::endl;
    //       // ordering_maintained = false;
    //     }

    //     // Check position
    //     if (length(final_positions[new_idx] - initial_positions[old_idx]) >
    //         1e-6) {
    //       std::cout << "Position mismatch for particle that moved from "
    //                 << old_idx << " to " << new_idx << std::endl;
    //       std::cout << "Original position: (" << initial_positions[old_idx].x
    //                 << ", " << initial_positions[old_idx].y << ", "
    //                 << initial_positions[old_idx].z << ")" << std::endl;
    //       std::cout << "Final position: (" << final_positions[new_idx].x <<
    //       ", "
    //                 << final_positions[new_idx].y << ", "
    //                 << final_positions[new_idx].z << ")" << std::endl;
    //       ordering_maintained = false;
    //     }

    //     // Check velocity
    //     if (length(final_velocities[new_idx] - initial_velocities[old_idx]) >
    //         1e-6) {
    //       std::cout << "Velocity mismatch for particle that moved from "
    //                 << old_idx << " to " << new_idx << std::endl;
    //       std::cout << "Original velocity: (" <<
    //       initial_velocities[old_idx].x
    //                 << ", " << initial_velocities[old_idx].y << ", "
    //                 << initial_velocities[old_idx].z << ")" << std::endl;
    //       std::cout << "Final velocity: (" << final_velocities[new_idx].x
    //                 << ", " << final_velocities[new_idx].y << ", "
    //                 << final_velocities[new_idx].z << ")" << std::endl;
    //       ordering_maintained = false;
    //     }
    //   }
    // }

    // if (!ordering_maintained) {
    //   std::cout << "WARNING: Particle property consistency not maintained "
    //                "after compacting!"
    //             << std::endl;
    // } else {
    //   std::cout << "Particle property consistency maintained successfully."
    //             << std::endl;
    // }
    // add elements

    // Get number of splits
    CUDA_CALL(cudaMemcpy(&host_split_count, d_split_count, sizeof(int),
                         cudaMemcpyDeviceToHost));
    CUDA_CALL(cudaFree(d_split_count));

    particles_splitting = host_split_count;

    if (host_split_count > 0) {
      // Prepare arrays for new particles
      DArray<float> new_masses(host_split_count);
      DArray<float3> new_positions(host_split_count);
      DArray<float3> new_velocities(host_split_count);

      // Create zero-filled arrays for buffers
      DArray<int> new_remove(host_split_count);
      DArray<int> new_merge_count(host_split_count);
      DArray<float> new_merge(host_split_count);

      // Fill new arrays with zeros
      thrust::fill(
          thrust::device, thrust::device_pointer_cast(new_remove.addr()),
          thrust::device_pointer_cast(new_remove.addr() + host_split_count), 0);
      thrust::fill(thrust::device,
                   thrust::device_pointer_cast(new_merge_count.addr()),
                   thrust::device_pointer_cast(new_merge_count.addr() +
                                               host_split_count),
                   0);
      thrust::fill(
          thrust::device, thrust::device_pointer_cast(new_merge.addr()),
          thrust::device_pointer_cast(new_merge.addr() + host_split_count),
          0.0f);

      // Extract split particles

      dim3 block(256);
      dim3 grid((host_split_count + block.x - 1) / block.x);

      extract_split_particles_kernel<<<grid, block>>>(
          split_particles.addr(), new_masses.addr(), new_positions.addr(),
          new_velocities.addr(), host_split_count);

      CUDA_CALL(cudaDeviceSynchronize());
      CHECK_KERNEL();

      // Add new particles
      particles->add_elements(new_masses, new_positions, new_velocities,
                              host_split_count);

      // Append zeros to buffers
      _buffer_remove.append(new_remove);
      _buffer_merge_count.append(new_merge_count);
      _buffer_merge.append(new_merge);

      // Verify sizes match
      // if (_buffer_remove.length() != particles->size() ||
      //     _buffer_merge_count.length() != particles->size() ||
      //     _buffer_merge.length() != particles->size()) {
      //   throw std::runtime_error(
      //       "Buffer sizes don't match particle count after split");
      // }
    }
    // change in mass

    // Print total mass after
    // auto m_t_n = thrust::device_pointer_cast(particles->get_mass_ptr());
    // const float new_mass = thrust::reduce(m_t_n, m_t_n + particles->size(),
    // 0,
    //                                       thrust::plus<float>());
    // std::cout << "Total mass after: " << new_mass << "\n";
    // if ((new_mass - old_mass) != 0) {
    //   std::cout << "Change in mass " << new_mass - old_mass << "\n";
    // }

    int particles_after = particles->size();
    _particle_stats.push_back(std::make_tuple(
        particles_to_remove, particles_splitting, initial_particle_count));

  } catch (const std::exception &e) {
    std::cerr << "Error in adaptive_sampling: " << e.what() << std::endl;
    return;
  }
}

__global__ void update_upsampled_cuda(
    float3 *pos_upsampled, float3 *pos_granular, float3 *pos_boundary,
    float3 *vel_granular, float3 *vel_upsampled, const int n,
    int *cell_start_upsampled, int *cell_start_granular,
    int *cell_start_boundary, const int3 cell_size, const float cell_length) {

  const unsigned int i = __mul24(blockIdx.x, blockDim.x) + threadIdx.x;
  if (i >= n)
    return;

  const float3 pos_i = pos_upsampled[i];
  float3 weighted_vel = make_float3(0.0f, 0.0f, 0.0f);
  float granular_weight = 0.0f;
  float boundary_weight = 0.0f;
  float max_w_ij = 0.0f;
  const float3 g_t = make_float3(0.0f, -9.8f, 0.0f);
  const float d_t = 0.002f;

  // Boundary parameters
  const float boundary_radius = 0.015f;
  const float repulsion_strength = 3.0f;
  float3 boundary_repulsion = make_float3(0.0f, 0.0f, 0.0f);
  bool near_boundary = false;

#pragma unroll
  for (auto m = 0; m < 27; ++m) {
    const auto cellID = particlePos2cellIdx(
        make_int3(floorf(pos_i / cell_length)) +
            make_int3(m / 9 - 1, (m % 9) / 3 - 1, m % 3 - 1),
        cell_size);

    if (cellID == (cell_size.x * cell_size.y * cell_size.z))
      continue;

    // Handle granular particles
    int j = cell_start_granular[cellID];
    while (j < cell_start_granular[cellID + 1]) {
      const float dis = length(pos_i - pos_granular[j]);
      const float t_1 = 1 - (dis * dis * r_9);
      const float w_ij = max(0.0f, t_1 * t_1 * t_1);
      granular_weight += w_ij;
      weighted_vel += w_ij * vel_granular[j];
      max_w_ij = max(max_w_ij, w_ij);
      j++;
    }

    // Handle boundary particles
    int k = cell_start_boundary[cellID];
    while (k < cell_start_boundary[cellID + 1]) {
      const float3 to_boundary = pos_i - pos_boundary[k];
      const float dis = length(to_boundary);

      if (dis < boundary_radius) {
        near_boundary = true;
        float3 normal = to_boundary / (dis + 1e-6f);
        float force =
            repulsion_strength * (boundary_radius - dis) / boundary_radius;
        boundary_repulsion += normal * force;
      }

      const float t_1 = 1 - (dis * dis * r_9);
      const float w_ij = max(0.0f, t_1 * t_1 * t_1);
      boundary_weight += w_ij;
      k++;
    }
  }

  // Update velocity
  float3 new_vel;
  if (granular_weight > 1e-6f) {
    // If there are nearby granular particles
    weighted_vel /= granular_weight;
    float alpha = max(0.0f, 1.0f - max_w_ij);
    new_vel =
        alpha * (vel_upsampled[i] + g_t * d_t) + (1.0f - alpha) * weighted_vel;
  } else {
    // If only boundary particles are nearby
    new_vel = vel_upsampled[i] + g_t * d_t;

    // Apply strong damping when near boundary
    if (near_boundary) {
      const float damping = 0.8f; // Increased damping factor
      new_vel *= damping;

      // Additional vertical damping when near boundary
      if (pos_i.y < 0.1f) {
        new_vel.y *= 0.5f; // Extra damping for vertical motion near ground
      }
    }
  }

  // Add boundary repulsion
  new_vel += boundary_repulsion;

  // Velocity clamping
  const float max_velocity = 7.0f;
  new_vel.x = clamp(new_vel.x, -max_velocity, max_velocity);
  new_vel.y = clamp(new_vel.y, -max_velocity, max_velocity);
  new_vel.z = clamp(new_vel.z, -max_velocity, max_velocity);

  // Handle NaN values
  if (isnan(new_vel.x) || isnan(new_vel.y) || isnan(new_vel.z)) {
    new_vel = make_float3(0.0f, 0.0f, 0.0f);
  }

  // Update velocity and position
  vel_upsampled[i] = new_vel;
  pos_upsampled[i] += new_vel * d_t;

  // Boundary constraints with damping
  if (pos_upsampled[i].y < 0.04f) {
    pos_upsampled[i].y = 0.04f;
    vel_upsampled[i].y = 0.0f; // Stop vertical motion at boundary
    vel_upsampled[i].x *= 0.95f;
    vel_upsampled[i].z *= 0.95f;
  }
  if (pos_upsampled[i].x < 0.0f) {
    pos_upsampled[i].x = 0.0f;
    vel_upsampled[i].x = 0.0f; // Stop horizontal motion at boundary
  }

  if (pos_upsampled[i].z < 0.0f) {
    pos_upsampled[i].z = 0.0f;
    vel_upsampled[i].z = 0.0f; // Stop horizontal motion at boundary
  }
}

void Solver::upsampled_update(
    std::shared_ptr<GranularParticles> &particles,
    const std::shared_ptr<GranularParticles> &boundaries,
    std::shared_ptr<GranularParticles> &upsampled,
    const DArray<int> &cell_start_upsampled,
    const DArray<int> &cell_start_granular,
    const DArray<int> &cell_start_boundary, int3 cell_size, float3 space_size,
    float cell_length, const float density) {
  const int num = upsampled->size();

  update_upsampled_cuda<<<(num + block_size - 1) / block_size, block_size>>>(
      upsampled->get_pos_ptr(), particles->get_pos_ptr(),
      boundaries->get_pos_ptr(), particles->get_vel_ptr(),
      upsampled->get_vel_ptr(), num, cell_start_upsampled.addr(),
      cell_start_granular.addr(), cell_start_boundary.addr(), cell_size,
      cell_length);
}

__global__ void apply_explosion_force(float3 *pos, float3 *vel, float *mass,
                                      float3 center_of_mass,
                                      float explosion_force,
                                      int num_particles) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_particles)
    return;

  float3 direction = pos[idx] - center_of_mass;
  float distance = length(direction);

  if (distance < EPSILON_m)
    return;

  direction = direction / distance;

  float force_magnitude = explosion_force / (1.0f + distance * distance);

  float3 velocity_change = direction * force_magnitude / mass[idx];
  vel[idx] += velocity_change;
}

// Named functors rather than lambdas: CUDA 13's reduce needs to deduce the
// result type on the host, which it cannot do for __device__ lambdas.
struct AddFloat3 {
  __host__ __device__ float3 operator()(const float3 &a,
                                        const float3 &b) const {
    return a + b;
  }
};

struct MassWeightedPosition {
  __host__ __device__ float3 operator()(const float3 &p, float m) const {
    return p * m;
  }
};

void Solver::trigger_explosion(std::shared_ptr<GranularParticles> &particles,
                               float explosion_force) {
  int num = particles->size();
  if (num == 0)
    return;

  // center of mass
  thrust::device_ptr<float3> pos_ptr(particles->get_pos_ptr());
  thrust::device_ptr<float> mass_ptr(particles->get_mass_ptr());
  const float total_mass =
      thrust::reduce(thrust::device, mass_ptr, mass_ptr + num, 0.0f);
  float3 center_of_mass = thrust::inner_product(
      thrust::device, pos_ptr, pos_ptr + num, mass_ptr,
      make_float3(0.0f, 0.0f, 0.0f), AddFloat3(), MassWeightedPosition());

  if (total_mass > 0) {
    center_of_mass = center_of_mass / total_mass;
  }

  // Apply explosion force
  apply_explosion_force<<<(num + block_size - 1) / block_size, block_size>>>(
      particles->get_pos_ptr(), particles->get_vel_ptr(),
      particles->get_mass_ptr(), center_of_mass, explosion_force, num);

  cudaDeviceSynchronize();
}

void Solver::save_particle_stats(const std::string &filename) {
  std::ofstream outfile(filename);
  if (!outfile.is_open()) {
    std::cerr << "Failed to open file for particle statistics: " << filename
              << std::endl;
    return;
  }

  outfile << "Frame,MergedParticles,SplitParticles,TotalParticles" << std::endl;

  for (size_t i = 0; i < _particle_stats.size(); i++) {
    const auto &stats = _particle_stats[i];
    outfile << i << "," << std::get<0>(stats) << "," << std::get<1>(stats)
            << "," << std::get<2>(stats) << std::endl;
  }

  outfile.close();
  std::cout << "Particle statistics saved to " << filename << std::endl;
}
