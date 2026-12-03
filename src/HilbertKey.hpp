#pragma once
#include <cstdint>

// 3D Hilbert space filling curve keys (Skilling, "Programming the Hilbert curve", AIP Conf. Proc. 707, 2004).
//
// A key has 3 * bits bits, the grid is 2^bits cells per axis. The key is hierarchical like a Morton key: reading it as
// octal digits k1 k2 ... kL, the first i digits identify the octree node at level i that contains the cell. So the
// leaves / nodes of the octree (Cornerstone paper, Sec. 3) are exactly key ranges [k, k + 8^(L - i)) with k mod 8^(L-i) = 0.
// Unlike Morton, consecutive keys always map to face adjacent cells.
//
// This is plain integer math, usable on the host and the device (and testable without a GPU).

#ifdef __CUDACC__
#define HILBERT_HD __host__ __device__
#else
#define HILBERT_HD
#endif

constexpr int HILBERT_BITS = 21; // 63 bit keys in a uint64_t, 2^21 cells per axis

// grid cell (x, y, z), each in [0, 2^bits), to Hilbert key
HILBERT_HD inline uint64_t hilbertEncode(uint32_t x, uint32_t y, uint32_t z, int bits = HILBERT_BITS)
{
    uint32_t X[3] = {x, y, z};

    // inverse undo of the excess work (Skilling's AxesToTranspose)
    const uint32_t M = 1u << (bits - 1);
    for (uint32_t Q = M; Q > 1; Q >>= 1)
    {
        const uint32_t P = Q - 1;
        for (int i = 0; i < 3; ++i)
        {
            if (X[i] & Q)
            {
                X[0] ^= P; // invert
            }
            else
            {
                const uint32_t t = (X[0] ^ X[i]) & P; // exchange
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }

    // Gray encode
    for (int i = 1; i < 3; ++i)
    {
        X[i] ^= X[i - 1];
    }
    uint32_t t = 0;
    for (uint32_t Q = M; Q > 1; Q >>= 1)
    {
        if (X[2] & Q)
        {
            t ^= Q - 1;
        }
    }
    for (int i = 0; i < 3; ++i)
    {
        X[i] ^= t;
    }

    // interleave the "transposed" form into one key, most significant bit first: x2 y2 z2 x1 y1 z1 ...
    uint64_t key = 0;
    for (int b = bits - 1; b >= 0; --b)
    {
        for (int i = 0; i < 3; ++i)
        {
            key = (key << 1) | ((X[i] >> b) & 1u);
        }
    }
    return key;
}

// Hilbert key to grid cell, the inverse of hilbertEncode
HILBERT_HD inline void hilbertDecode(uint64_t key, uint32_t &x, uint32_t &y, uint32_t &z, int bits = HILBERT_BITS)
{
    uint32_t X[3] = {0, 0, 0};
    for (int b = 0; b < bits; ++b)
    {
        for (int i = 2; i >= 0; --i)
        {
            X[i] |= static_cast<uint32_t>(key & 1u) << b;
            key >>= 1;
        }
    }

    // Gray decode by H ^ (H / 2)
    const uint32_t N = 2u << (bits - 1);
    uint32_t t = X[2] >> 1;
    for (int i = 2; i > 0; --i)
    {
        X[i] ^= X[i - 1];
    }
    X[0] ^= t;

    // undo excess work (Skilling's TransposeToAxes)
    for (uint32_t Q = 2; Q != N; Q <<= 1)
    {
        const uint32_t P = Q - 1;
        for (int i = 2; i >= 0; --i)
        {
            if (X[i] & Q)
            {
                X[0] ^= P;
            }
            else
            {
                t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
            }
        }
    }
    x = X[0];
    y = X[1];
    z = X[2];
}
