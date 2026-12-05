#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

#if USE_SUBGROUP_ADD || USE_SUBGROUP_ADD_NO_SHMEM
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#endif

#ifdef MUL_MAT_ID
#define EXPERT_COUNT 8
#endif

#include "mul_mat_vec_iface.glsl"

layout (push_constant) uniform parameter
{
    uint ncols;
    uint stride_a;
    uint stride_b;
    uint stride_d;

    uint batch_stride_a;
    uint batch_stride_b;
    uint batch_stride_d;

    uint fusion_flags;

#ifdef MUL_MAT_ID
    uint nei0;
    uint ne11;
    uint expert_i1;
    uint nbi1;
#else
    uint base_work_group_y;
    uint ne02;
    uint ne12;
    uint broadcast2;
    uint broadcast3;
    float scale_out;
#endif
} p;

layout (constant_id = 0) const uint BLOCK_SIZE = 32;
layout (constant_id = 1) const uint NUM_ROWS = 1;
layout (constant_id = 2) const uint NUM_COLS = 1;

#ifdef MUL_MAT_ID
uint expert_id;
bool expert_skip; // an id of -1 skips the slot, the result row is zeroed

// NUM_COLS > 1: one dispatch for a batch of NUM_COLS tokens, column j is token j. A workgroup reads its
// expert once for all tokens that route to it.
uint col_b[NUM_COLS];  // offset of the column in B
uint col_d[NUM_COLS];  // offset of the column in D
uint col_i[NUM_COLS];  // slot + token * nei0, index of the fused scales
bool col_on[NUM_COLS]; // the token routes to the expert, else the column is not stored

shared uint mmid_slot[NUM_COLS]; // first slot of each token that routes to the expert, or NO_SLOT
#define NO_SLOT 0xFFFFFFFFu

// Set the expert and the columns of the workgroup. Return false if another workgroup computes them.
bool mmid_init() {
    const uint i0 = gl_WorkGroupID.y;
    const uint t0 = NUM_COLS > 1 ? i0 / p.nei0 : p.expert_i1;
    const uint s0 = NUM_COLS > 1 ? i0 % p.nei0 : i0;

    const int expert = data_ids[s0 + t0 * p.nbi1];
    expert_skip = expert == -1;
    expert_id   = expert_skip ? 0 : uint(expert); // clamp, so that the offsets below stay in range

    if (NUM_COLS > 1) {
        const uint tid = gl_LocalInvocationID.x;
        if (tid < NUM_COLS) {
            mmid_slot[tid] = NO_SLOT;
        }
        barrier();
        for (uint k = tid; k < NUM_COLS * p.nei0; k += BLOCK_SIZE) {
            const uint t = k / p.nei0;
            const uint s = k % p.nei0;
            if (data_ids[s + t * p.nbi1] == expert) {
                atomicMin(mmid_slot[t], s);
            }
        }
        barrier();

        // the first token that routes to the expert computes it for the later tokens
        if (mmid_slot[t0] == s0) {
            for (uint t = 0; t < t0; ++t) {
                if (mmid_slot[t] != NO_SLOT) {
                    return false;
                }
            }
        }
    }

    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        const uint s = (NUM_COLS == 1 || j == t0) ? s0 : (j > t0 ? mmid_slot[j] : NO_SLOT);
        // a column that is not stored repeats column t0
        const uint slot = s != NO_SLOT ? s : s0;
        const uint t = (NUM_COLS == 1 || s == NO_SLOT) ? t0 : j;
        col_on[j] = s != NO_SLOT;
        col_b[j] = (slot % p.ne11) * p.stride_b + t * p.batch_stride_b;
        col_d[j] = slot * p.stride_d + t * p.batch_stride_d;
        col_i[j] = slot + t * p.nei0;
    }
    return true;
}

#define B_COL(j) col_b[j]
#define COL_LIVE(j) (NUM_COLS == 1 || col_on[j])
#else
#define B_COL(j) ((j)*p.batch_stride_b)
#define COL_LIVE(j) true
#endif

void get_offsets(out uint a_offset, out uint b_offset, out uint d_offset) {
#ifdef MUL_MAT_ID
    // mmid_init sets the expert and the column offsets
    a_offset = expert_id * (p.batch_stride_a / QUANT_K);
    b_offset = 0;
    d_offset = 0;
#else
    const uint batch_idx = gl_WorkGroupID.y + p.base_work_group_y;

    uint batch_idx_a = 0;
    if (batch_idx != 0) {
        const uint i13 = batch_idx / p.ne12;
        const uint i12 = batch_idx % p.ne12;

        const uint i03 = i13 / p.broadcast3;
        const uint i02 = i12 / p.broadcast2;

        batch_idx_a = i03 * p.ne02 + i02;
    }

    a_offset = batch_idx_a * (p.batch_stride_a / QUANT_K);
    b_offset = batch_idx * p.batch_stride_b;
    d_offset = batch_idx * p.batch_stride_d;
#endif
}

#ifdef MUL_MAT_ID
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_2D) != 0) ? (expert_id * p.stride_d + (row)) : (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? expert_id : 0u))
#else
#define WEIGHT_SCALE_INDEX(row) (((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE_VEC) != 0) ? (row) : 0u)
#endif
#define APPLY_WEIGHT_SCALE(acc, row) \
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_WEIGHT_SCALE) != 0) { \
        (acc) *= FLOAT_TYPE(data_fuse0[WEIGHT_SCALE_INDEX(row)]); \
    }

// apply the fused ops and store one result
void store_result(FLOAT_TYPE v, const uint j, const uint d_offset, const uint row) {
    APPLY_WEIGHT_SCALE(v, row);
#ifdef MUL_MAT_ID
    if (!col_on[j]) {
        return;
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
        v += FLOAT_TYPE(data_fuse0[expert_id*p.stride_d + row]);
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE0) != 0) {
        v *= FLOAT_TYPE(data_fuse0[col_i[j]]);
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE1) != 0) {
        v *= FLOAT_TYPE(data_fuse1[col_i[j]]);
    }
    if (expert_skip) {
        v = FLOAT_TYPE(0);
    }
    data_d[col_d[j] + d_offset + row] = D_TYPE(v);
#else
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS0) != 0) {
        v += FLOAT_TYPE(data_fuse0[j*p.batch_stride_d + d_offset + row]);
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_BIAS1) != 0) {
        v += FLOAT_TYPE(data_fuse1[j*p.batch_stride_d + d_offset + row]);
    }
    if ((p.fusion_flags & MAT_VEC_FUSION_FLAGS_SCALE_OUT) != 0) {
        // in F32, as the SCALE op computes it
        data_d[j*p.batch_stride_d + d_offset + row] = D_TYPE(float(v) * p.scale_out);
        return;
    }
    data_d[j*p.batch_stride_d + d_offset + row] = D_TYPE(v);
#endif
}

#ifdef USE_SUBGROUP_ADD_NO_SHMEM
void reduce_result(inout FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                store_result(temp[j][n], j, d_offset, first_row + n);
            }
        }
    }
}
#else
shared FLOAT_TYPE tmpsh[NUM_COLS][NUM_ROWS][BLOCK_SIZE];

void reduce_result(FLOAT_TYPE temp[NUM_COLS][NUM_ROWS], const in uint32_t d_offset, const in uint32_t first_row, const in uint32_t num_rows, const in uint32_t tid) {
    // subgroupAdd is probably faster on devices that support it,
    // particularly when the workgroup has more than one subgroup
#if USE_SUBGROUP_ADD
    // sum up partial sums within a subgroup
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            temp[j][n] = subgroupAdd(temp[j][n]);
        }
    }

    // Go through shared memory to sum partials across subgroups
    if (gl_SubgroupInvocationID == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                tmpsh[j][n][gl_SubgroupID] = temp[j][n];
            }
        }
    }
    barrier();
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                temp[j][n] = FLOAT_TYPE(0);
                [[unroll]] for (uint s = 0; s < gl_NumSubgroups; ++s) {
                    temp[j][n] += tmpsh[j][n][s];
                }
                store_result(temp[j][n], j, d_offset, first_row + n);
            }
        }
    }
#else
    // sum up partial sums and write back result
    [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
        [[unroll]] for (uint n = 0; n < num_rows; ++n) {
            tmpsh[j][n][tid] = temp[j][n];
        }
    }
    barrier();
    [[unroll]] for (uint s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (tid < s) {
            [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
                [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                    tmpsh[j][n][tid] += tmpsh[j][n][tid + s];
                }
            }
        }
        barrier();
    }
    if (tid == 0) {
        [[unroll]] for (uint j = 0; j < NUM_COLS; ++j) {
            [[unroll]] for (uint n = 0; n < num_rows; ++n) {
                store_result(tmpsh[j][n][0], j, d_offset, first_row + n);
            }
        }
    }
#endif
}
#endif
