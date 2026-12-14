// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/multigrid/pgm_kernels.hpp"

#include <limits>
#include <type_traits>

#include <ginkgo/core/base/math.hpp>

#include "common/unified/base/kernel_launch.hpp"
#include "common/unified/base/kernel_launch_reduction.hpp"
#include "core/base/array_access.hpp"
#include "core/components/prefix_sum_kernels.hpp"


namespace gko {
namespace kernels {
namespace GKO_DEVICE_NAMESPACE {
/**
 * @brief The Pgm namespace.
 *
 */
namespace pgm {


template <typename IndexType>
void count_unagg(std::shared_ptr<const DefaultExecutor> exec,
                 const array<IndexType>& agg, IndexType* num_unagg)
{
    array<IndexType> d_result(exec, 1);
    run_kernel_reduction(
        exec, [] GKO_KERNEL(auto i, auto array) { return array[i] == -1; },
        GKO_KERNEL_REDUCE_SUM(IndexType), d_result.get_data(), agg.get_size(),
        agg);

    *num_unagg = get_element(d_result, 0);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_COUNT_UNAGG_KERNEL);


template <typename IndexType>
void renumber(std::shared_ptr<const DefaultExecutor> exec,
              array<IndexType>& agg, IndexType* num_agg)
{
    const auto num = agg.get_size();

    // Without this check, a deadlock appeared when using MPICH 4.2.3.
    // A process that had an empty agg stopped somewhere in this function,
    // without throwing an exception or anything similar.
    // (To be specific, it was shown as a zombie process using ps.)
    if (num == 0) {
        *num_agg = 0;
        return;
    }

    array<IndexType> agg_map(exec, num + 1);
    run_kernel(
        exec,
        [] GKO_KERNEL(auto tidx, auto agg, auto agg_map) {
            // agg_vals[i] == i always holds in the aggregated group whose
            // identifier is
            // i because we use the index of element as the aggregated group
            // identifier.
            agg_map[tidx] = (agg[tidx] == tidx);
        },
        num, agg.get_const_data(), agg_map.get_data());

    components::prefix_sum_nonnegative(exec, agg_map.get_data(),
                                       agg_map.get_size());

    run_kernel(
        exec,
        [] GKO_KERNEL(auto tidx, auto map, auto agg) {
            agg[tidx] = map[agg[tidx]];
        },
        num, agg_map.get_const_data(), agg.get_data());
    *num_agg = get_element(agg_map, num);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_RENUMBER_KERNEL);


template <typename IndexType>
void map_row(std::shared_ptr<const DefaultExecutor> exec,
             size_type num_fine_row, const IndexType* fine_row_ptrs,
             const IndexType* agg, IndexType* row_idxs)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto tidx, auto fine_row_ptrs, auto agg, auto row_idxs) {
            const auto coarse_row = agg[tidx];
            // TODO: when it is necessary, it can use warp per row to improve.
            for (auto i = fine_row_ptrs[tidx]; i < fine_row_ptrs[tidx + 1];
                 i++) {
                row_idxs[i] = coarse_row;
            }
        },
        num_fine_row, fine_row_ptrs, agg, row_idxs);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_MAP_ROW_KERNEL);


template <typename IndexType>
void map_col(std::shared_ptr<const DefaultExecutor> exec, size_type nnz,
             const IndexType* fine_col_idxs, const IndexType* agg,
             IndexType* col_idxs)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto tidx, auto fine_col_idxs, auto agg, auto col_idxs) {
            col_idxs[tidx] = agg[fine_col_idxs[tidx]];
        },
        nnz, fine_col_idxs, agg, col_idxs);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_MAP_COL_KERNEL);


template <typename IndexType>
void count_unrepeated_nnz(std::shared_ptr<const DefaultExecutor> exec,
                          size_type nnz, const IndexType* row_idxs,
                          const IndexType* col_idxs, size_type* coarse_nnz)
{
    if (nnz > 1) {
        array<IndexType> d_result(exec, 1);
        run_kernel_reduction(
            exec,
            [] GKO_KERNEL(auto i, auto row_idxs, auto col_idxs) {
                return row_idxs[i] != row_idxs[i + 1] ||
                       col_idxs[i] != col_idxs[i + 1];
            },
            GKO_KERNEL_REDUCE_SUM(IndexType), d_result.get_data(), nnz - 1,
            row_idxs, col_idxs);
        *coarse_nnz = static_cast<size_type>(get_element(d_result, 0) + 1);
    } else {
        *coarse_nnz = nnz;
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(
    GKO_DECLARE_PGM_COUNT_UNREPEATED_NNZ_KERNEL);


template <typename ValueType, typename IndexType>
void find_strongest_neighbor(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> weight_mtx,
    const matrix::Diagonal<ValueType>* diag, array<IndexType>& agg,
    array<IndexType>& strongest_neighbor)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto row_ptrs, auto col_idxs, auto weight_vals,
                      auto diag, auto agg, auto strongest_neighbor) {
            using value_type = device_type<ValueType>;
            auto max_weight_unagg = zero<value_type>();
            auto max_weight_agg = zero<value_type>();
            IndexType strongest_unagg = -1;
            IndexType strongest_agg = -1;
            if (agg[row] != -1) {
                return;
            }
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                auto col = col_idxs[idx];
                if (col == row) {
                    continue;
                }
                auto weight =
                    weight_vals[idx] / gko::max(abs(diag[row]), abs(diag[col]));
                if (agg[col] == -1 &&
                    device_std::tie(weight, col) >
                        device_std::tie(max_weight_unagg, strongest_unagg)) {
                    max_weight_unagg = weight;
                    strongest_unagg = col;
                } else if (agg[col] != -1 &&
                           device_std::tie(weight, col) >
                               device_std::tie(max_weight_agg, strongest_agg)) {
                    max_weight_agg = weight;
                    strongest_agg = col;
                }
            }

            if (strongest_unagg == -1 && strongest_agg != -1) {
                // all neighbor is agg, connect to the strongest agg
                // Also, no others will use this item as their
                // strongest_neighbor because they are already aggregated. Thus,
                // it is deterministic behavior
                agg[row] = agg[strongest_agg];
            } else if (strongest_unagg != -1) {
                // set the strongest neighbor in the unagg group
                strongest_neighbor[row] = strongest_unagg;
            } else {
                // no neighbor
                strongest_neighbor[row] = row;
            }
        },
        agg.get_size(), weight_mtx.row_ptrs, weight_mtx.col_idxs,
        weight_mtx.values, diag->get_const_values(), agg.get_data(),
        strongest_neighbor.get_data());
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_FIND_STRONGEST_NEIGHBOR);

template <typename ValueType, typename IndexType>
void assign_to_exist_agg(
    std::shared_ptr<const DefaultExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> weight_mtx,
    const matrix::Diagonal<ValueType>* diag, array<IndexType>& agg,
    array<IndexType>& intermediate_agg)
{
    const auto num = agg.get_size();
    if (intermediate_agg.get_size() > 0) {
        // deterministic kernel
        run_kernel(
            exec,
            [] GKO_KERNEL(auto row, auto row_ptrs, auto col_idxs,
                          auto weight_vals, auto diag, auto agg_const_val,
                          auto agg_val) {
                if (agg_val[row] != -1) {
                    return;
                }
                using value_type = device_type<ValueType>;
                auto max_weight_agg = zero<value_type>();
                IndexType strongest_agg = -1;
                for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                    auto col = col_idxs[idx];
                    if (col == row) {
                        continue;
                    }
                    auto weight = weight_vals[idx] /
                                  gko::max(abs(diag[row]), abs(diag[col]));
                    if (agg_const_val[col] != -1 &&
                        device_std::tie(weight, col) >
                            device_std::tie(max_weight_agg, strongest_agg)) {
                        max_weight_agg = weight;
                        strongest_agg = col;
                    }
                }
                if (strongest_agg != -1) {
                    agg_val[row] = agg_const_val[strongest_agg];
                } else {
                    agg_val[row] = row;
                }
            },
            num, weight_mtx.row_ptrs, weight_mtx.col_idxs, weight_mtx.values,
            diag->get_const_values(), agg.get_const_data(),
            intermediate_agg.get_data());
        // Copy the intermediate_agg to agg
        agg = intermediate_agg;
    } else {
        // nondeterministic kernel
        run_kernel(
            exec,
            [] GKO_KERNEL(auto row, auto row_ptrs, auto col_idxs,
                          auto weight_vals, auto diag, auto agg_val) {
                if (agg_val[row] != -1) {
                    return;
                }
                using value_type = device_type<ValueType>;
                auto max_weight_agg = zero<value_type>();
                IndexType strongest_agg = -1;
                for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                    auto col = col_idxs[idx];
                    if (col == row) {
                        continue;
                    }
                    auto weight = weight_vals[idx] /
                                  gko::max(abs(diag[row]), abs(diag[col]));
                    if (agg_val[col] != -1 &&
                        device_std::tie(weight, col) >
                            device_std::tie(max_weight_agg, strongest_agg)) {
                        max_weight_agg = weight;
                        strongest_agg = col;
                    }
                }
                if (strongest_agg != -1) {
                    agg_val[row] = agg_val[strongest_agg];
                } else {
                    agg_val[row] = row;
                }
            },
            num, weight_mtx.row_ptrs, weight_mtx.col_idxs, weight_mtx.values,
            diag->get_const_values(), agg.get_data());
    }
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_ASSIGN_TO_EXIST_AGG);


template <typename IndexType>
void count_block_graph_nnz(std::shared_ptr<const DefaultExecutor> exec,
                           size_type num_nodes, unsigned block_size,
                           const IndexType* fine_row_ptrs,
                           const IndexType* fine_col_idxs,
                           IndexType* node_row_ptrs)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto node, auto bs, auto fine_row_ptrs,
                      auto fine_col_idxs, auto node_row_ptrs) {
            constexpr unsigned max_bs = 8;
            IndexType pos[max_bs];
            IndexType end[max_bs];
            const auto base_row = static_cast<size_type>(node) * bs;
            for (unsigned r = 0; r < bs; ++r) {
                pos[r] = fine_row_ptrs[base_row + r];
                end[r] = fine_row_ptrs[base_row + r + 1];
            }
            const auto bs_idx = static_cast<IndexType>(bs);
            IndexType count = 0;
            while (true) {
                IndexType min_bcol = std::numeric_limits<IndexType>::max();
                bool any = false;
                for (unsigned r = 0; r < bs; ++r) {
                    if (pos[r] < end[r]) {
                        const IndexType bcol = fine_col_idxs[pos[r]] / bs_idx;
                        if (!any || bcol < min_bcol) {
                            min_bcol = bcol;
                            any = true;
                        }
                    }
                }
                if (!any) {
                    break;
                }
                ++count;
                for (unsigned r = 0; r < bs; ++r) {
                    while (pos[r] < end[r] &&
                           fine_col_idxs[pos[r]] / bs_idx == min_bcol) {
                        ++pos[r];
                    }
                }
            }
            node_row_ptrs[node] = count;
        },
        num_nodes, block_size, fine_row_ptrs, fine_col_idxs, node_row_ptrs);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(
    GKO_DECLARE_PGM_COUNT_BLOCK_GRAPH_NNZ_KERNEL);


template <typename ValueType, typename IndexType>
void fill_block_graph(
    std::shared_ptr<const DefaultExecutor> exec, size_type num_nodes,
    unsigned block_size,
    matrix::view::csr<const ValueType, const IndexType> fine_csr,
    const IndexType* node_row_ptrs, IndexType* node_col_idxs,
    remove_complex<ValueType>* node_vals)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto node, auto bs, auto fine_row_ptrs,
                      auto fine_col_idxs, auto fine_vals, auto node_row_ptrs,
                      auto node_col_idxs, auto node_vals) {
            using real_t = remove_complex<ValueType>;
            using acc_t =
                std::conditional_t<std::is_same_v<real_t, double>, double, float>;
            using dev_real_t = device_type<real_t>;
            constexpr unsigned max_bs = 8;
            IndexType pos[max_bs];
            IndexType end[max_bs];
            const auto base_row = static_cast<size_type>(node) * bs;
            for (unsigned r = 0; r < bs; ++r) {
                pos[r] = fine_row_ptrs[base_row + r];
                end[r] = fine_row_ptrs[base_row + r + 1];
            }
            const auto bs_idx = static_cast<IndexType>(bs);
            IndexType out = node_row_ptrs[node];
            while (true) {
                IndexType min_bcol = std::numeric_limits<IndexType>::max();
                bool any = false;
                for (unsigned r = 0; r < bs; ++r) {
                    if (pos[r] < end[r]) {
                        const IndexType bcol = fine_col_idxs[pos[r]] / bs_idx;
                        if (!any || bcol < min_bcol) {
                            min_bcol = bcol;
                            any = true;
                        }
                    }
                }
                if (!any) {
                    break;
                }
                acc_t sum_sq = 0;
                for (unsigned r = 0; r < bs; ++r) {
                    while (pos[r] < end[r] &&
                           fine_col_idxs[pos[r]] / bs_idx == min_bcol) {
                        const auto v_abs = static_cast<acc_t>(abs(fine_vals[pos[r]]));
                        sum_sq += v_abs * v_abs;
                        ++pos[r];
                    }
                }
                node_col_idxs[out] = min_bcol;
                node_vals[out] = static_cast<dev_real_t>(sqrt(sum_sq));
                ++out;
            }
        },
        num_nodes, block_size, fine_csr.row_ptrs, fine_csr.col_idxs,
        fine_csr.values, node_row_ptrs, node_col_idxs, node_vals);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_FILL_BLOCK_GRAPH_KERNEL);


template <typename IndexType>
void lift_block_agg(std::shared_ptr<const DefaultExecutor> exec,
                    size_type num_nodes, unsigned block_size,
                    const IndexType* node_agg, IndexType* scalar_agg)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto node, auto bs, auto node_agg, auto scalar_agg) {
            const IndexType coarse_node = node_agg[node];
            const IndexType bs_idx = static_cast<IndexType>(bs);
            const IndexType fine_base = static_cast<IndexType>(node) * bs_idx;
            const IndexType coarse_base = coarse_node * bs_idx;
            for (unsigned c = 0; c < bs; ++c) {
                scalar_agg[fine_base + static_cast<IndexType>(c)] =
                    coarse_base + static_cast<IndexType>(c);
            }
        },
        num_nodes, block_size, node_agg, scalar_agg);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_LIFT_BLOCK_AGG_KERNEL);


template <typename ValueType, typename IndexType>
void build_tentative_prolongation(std::shared_ptr<const DefaultExecutor> exec,
                                  size_type num_rows, const IndexType* agg,
                                  IndexType* row_ptrs, IndexType* col_idxs,
                                  ValueType* vals)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto idx, auto num_rows, auto agg, auto row_ptrs,
                      auto col_idxs, auto vals) {
            using value_type = device_type<ValueType>;
            row_ptrs[idx] = static_cast<IndexType>(idx);
            if (idx < num_rows) {
                col_idxs[idx] = agg[idx];
                vals[idx] = one<value_type>();
            }
        },
        num_rows + 1, num_rows, agg, row_ptrs, col_idxs, vals);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_BUILD_TENTATIVE_PROLONGATION_KERNEL);


template <typename ValueType, typename IndexType>
void count_jacobi_smoother_nnz(
    std::shared_ptr<const DefaultExecutor> exec,
    remove_complex<ValueType> drop_tol,
    matrix::view::csr<const ValueType, const IndexType> fine_csr,
    const ValueType* diag, IndexType* s_row_ptrs)
{
    const auto num_rows = fine_csr.size[0];
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto drop_tol_in, auto row_ptrs, auto col_idxs,
                      auto a_vals, auto diag, auto s_row_ptrs) {
            using value_type = device_type<ValueType>;
            using real_t = remove_complex<ValueType>;
            using acc_t =
                std::conditional_t<std::is_same_v<real_t, double>, double, float>;
            const auto start = row_ptrs[row];
            const auto end = row_ptrs[row + 1];
            const value_type d = diag[row];
            const acc_t drop_tol_v = static_cast<acc_t>(drop_tol_in);
            const acc_t drop_tol_sq = drop_tol_v * drop_tol_v;
            const acc_t diag_r = static_cast<acc_t>(abs(d));
            bool has_diag = false;
            IndexType kept_off = 0;
            for (auto idx = start; idx < end; ++idx) {
                const auto col = col_idxs[idx];
                if (col == static_cast<IndexType>(row)) {
                    has_diag = true;
                } else if (d != zero<value_type>()) {
                    const acc_t av = static_cast<acc_t>(abs(a_vals[idx]));
                    if (av > acc_t(0) &&
                        (drop_tol_v <= acc_t(0) ||
                         av * av >= drop_tol_sq * diag_r *
                                        static_cast<acc_t>(abs(diag[col])))) {
                        ++kept_off;
                    }
                }
            }
            if (d == zero<value_type>() || kept_off == 0) {
                s_row_ptrs[row] = has_diag ? IndexType{1} : IndexType{0};
            } else {
                s_row_ptrs[row] =
                    (has_diag ? IndexType{1} : IndexType{0}) + kept_off;
            }
        },
        num_rows, drop_tol, fine_csr.row_ptrs, fine_csr.col_idxs,
        fine_csr.values, diag, s_row_ptrs);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_COUNT_JACOBI_SMOOTHER_NNZ_KERNEL);


template <typename ValueType, typename IndexType>
void fill_jacobi_smoother(
    std::shared_ptr<const DefaultExecutor> exec, ValueType omega,
    remove_complex<ValueType> drop_tol, unsigned block_size,
    matrix::view::csr<const ValueType, const IndexType> fine_csr,
    const ValueType* diag, const IndexType* s_row_ptrs, IndexType* s_col_idxs,
    ValueType* s_vals)
{
    const auto num_rows = fine_csr.size[0];
    run_kernel(
        exec,
        [] GKO_KERNEL(auto row, auto omega_val, auto drop_tol_in, auto bs,
                      auto row_ptrs, auto col_idxs, auto a_vals, auto diag,
                      auto s_row_ptrs, auto s_col_idxs, auto s_vals) {
            using value_type = device_type<ValueType>;
            using real_t = remove_complex<ValueType>;
            using acc_t =
                std::conditional_t<std::is_same_v<real_t, double>, double, float>;
            const auto start = row_ptrs[row];
            const auto end = row_ptrs[row + 1];
            const value_type d = diag[row];
            const acc_t drop_tol_v = static_cast<acc_t>(drop_tol_in);
            const acc_t drop_tol_sq = drop_tol_v * drop_tol_v;
            const acc_t diag_r = static_cast<acc_t>(abs(d));

            IndexType kept_off = 0;
            value_type lumped_drop = zero<value_type>();
            const auto row_comp =
                static_cast<IndexType>(row) % static_cast<IndexType>(bs);
            if (d != zero<value_type>()) {
                for (auto idx = start; idx < end; ++idx) {
                    const auto col = col_idxs[idx];
                    if (col == static_cast<IndexType>(row)) {
                        continue;
                    }
                    const acc_t av = static_cast<acc_t>(abs(a_vals[idx]));
                    if (av <= acc_t(0)) {
                        continue;
                    }
                    const bool keep =
                        drop_tol_v <= acc_t(0) ||
                        av * av >= drop_tol_sq * diag_r *
                                       static_cast<acc_t>(abs(diag[col]));
                    if (keep) {
                        ++kept_off;
                    } else if (col % static_cast<IndexType>(bs) == row_comp) {
                        lumped_drop += a_vals[idx];
                    }
                }
            }

            IndexType out = s_row_ptrs[row];
            if (d == zero<value_type>() || kept_off == 0) {
                for (auto idx = start; idx < end; ++idx) {
                    if (col_idxs[idx] == static_cast<IndexType>(row)) {
                        s_col_idxs[out] = col_idxs[idx];
                        s_vals[out] = one<value_type>();
                        ++out;
                        break;
                    }
                }
                return;
            }

            value_type eff_diag = d + lumped_drop;
            if (static_cast<acc_t>(abs(eff_diag)) < acc_t(0.5) * diag_r) {
                eff_diag = d;
            }
            const value_type scale = omega_val / eff_diag;
            for (auto idx = start; idx < end; ++idx) {
                const auto col = col_idxs[idx];
                if (col == static_cast<IndexType>(row)) {
                    s_col_idxs[out] = col;
                    s_vals[out] = one<value_type>() - omega_val;
                    ++out;
                } else {
                    const acc_t av = static_cast<acc_t>(abs(a_vals[idx]));
                    if (av > acc_t(0) &&
                        (drop_tol_v <= acc_t(0) ||
                         av * av >= drop_tol_sq * diag_r *
                                        static_cast<acc_t>(abs(diag[col])))) {
                        s_col_idxs[out] = col;
                        s_vals[out] = -(scale * a_vals[idx]);
                        ++out;
                    }
                }
            }
        },
        num_rows, omega, drop_tol, block_size, fine_csr.row_ptrs,
        fine_csr.col_idxs, fine_csr.values, diag, s_row_ptrs, s_col_idxs,
        s_vals);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_FILL_JACOBI_SMOOTHER_KERNEL);


template <typename ValueType>
void fill_power_init(std::shared_ptr<const DefaultExecutor> exec,
                     size_type num_rows, ValueType* vals)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto idx, auto vals) {
            using value_type = device_type<ValueType>;
            vals[idx] = ((idx & 1) == 0) ? one<value_type>() : -one<value_type>();
        },
        num_rows, vals);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_PGM_FILL_POWER_INIT_KERNEL);


template <typename ValueType>
void inv_diag_scale(std::shared_ptr<const DefaultExecutor> exec,
                    size_type num_rows, const ValueType* diag, ValueType* vals)
{
    run_kernel(
        exec,
        [] GKO_KERNEL(auto idx, auto diag, auto vals) {
            using value_type = device_type<ValueType>;
            const value_type d = diag[idx];
            vals[idx] = (d != zero<value_type>()) ? (vals[idx] / d)
                                                  : zero<value_type>();
        },
        num_rows, diag, vals);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_PGM_INV_DIAG_SCALE_KERNEL);


}  // namespace pgm
}  // namespace GKO_DEVICE_NAMESPACE
}  // namespace kernels
}  // namespace gko
