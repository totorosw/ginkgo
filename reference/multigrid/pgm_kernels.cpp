// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/multigrid/pgm_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>

#include "core/base/allocator.hpp"
#include "core/base/iterator_factory.hpp"
#include "core/components/prefix_sum_kernels.hpp"
#include "core/matrix/csr_builder.hpp"


namespace gko {
namespace kernels {
namespace reference {
/**
 * @brief The PGM solver namespace.
 *
 */
namespace pgm {


template <typename IndexType>
void match_edge(std::shared_ptr<const ReferenceExecutor> exec,
                const array<IndexType>& strongest_neighbor,
                array<IndexType>& agg)
{
    auto agg_vals = agg.get_data();
    auto strongest_neighbor_vals = strongest_neighbor.get_const_data();
    for (size_type i = 0; i < agg.get_size(); i++) {
        if (agg_vals[i] == -1) {
            auto neighbor = strongest_neighbor_vals[i];
            // i < neighbor always holds when neighbor is not -1
            if (neighbor != -1 && strongest_neighbor_vals[neighbor] == i &&
                i <= neighbor) {
                // Use the smaller index as agg point
                agg_vals[i] = i;
                agg_vals[neighbor] = i;
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_MATCH_EDGE_KERNEL);


template <typename IndexType>
void count_unagg(std::shared_ptr<const ReferenceExecutor> exec,
                 const array<IndexType>& agg, IndexType* num_unagg)
{
    IndexType unagg = 0;
    for (size_type i = 0; i < agg.get_size(); i++) {
        unagg += (agg.get_const_data()[i] == -1);
    }
    *num_unagg = unagg;
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_COUNT_UNAGG_KERNEL);


template <typename IndexType>
void renumber(std::shared_ptr<const ReferenceExecutor> exec,
              array<IndexType>& agg, IndexType* num_agg)
{
    const auto num = agg.get_size();
    array<IndexType> agg_map(exec, num + 1);
    auto agg_vals = agg.get_data();
    auto agg_map_vals = agg_map.get_data();
    for (size_type i = 0; i < num + 1; i++) {
        agg_map_vals[i] = 0;
    }
    for (size_type i = 0; i < num; i++) {
        agg_map_vals[agg_vals[i]] = 1;
    }
    components::prefix_sum_nonnegative(exec, agg_map_vals, num + 1);
    for (size_type i = 0; i < num; i++) {
        agg_vals[i] = agg_map_vals[agg_vals[i]];
    }
    *num_agg = agg_map_vals[num];
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_RENUMBER_KERNEL);


template <typename IndexType>
void sort_agg(std::shared_ptr<const DefaultExecutor> exec, IndexType num,
              IndexType* row_idxs, IndexType* col_idxs)
{
    auto it = detail::make_zip_iterator(row_idxs, col_idxs);
    std::sort(it, it + num);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_SORT_AGG_KERNEL);


template <typename IndexType>
void map_row(std::shared_ptr<const DefaultExecutor> exec,
             size_type num_fine_row, const IndexType* fine_row_ptrs,
             const IndexType* agg, IndexType* row_idxs)
{
    for (size_type row = 0; row < num_fine_row; row++) {
        const auto coarse_row = agg[row];
        for (auto i = fine_row_ptrs[row]; i < fine_row_ptrs[row + 1]; i++) {
            row_idxs[i] = coarse_row;
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_MAP_ROW_KERNEL);


template <typename IndexType>
void map_col(std::shared_ptr<const DefaultExecutor> exec, size_type nnz,
             const IndexType* fine_col_idxs, const IndexType* agg,
             IndexType* col_idxs)
{
    for (size_type i = 0; i < nnz; i++) {
        col_idxs[i] = agg[fine_col_idxs[i]];
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_MAP_COL_KERNEL);


template <typename IndexType>
void count_unrepeated_nnz(std::shared_ptr<const DefaultExecutor> exec,
                          size_type nnz, const IndexType* row_idxs,
                          const IndexType* col_idxs, size_type* coarse_nnz)
{
    if (nnz > 1) {
        size_type result = 0;
        for (size_type i = 0; i < nnz - 1; i++) {
            if (row_idxs[i] != row_idxs[i + 1] ||
                col_idxs[i] != col_idxs[i + 1]) {
                result++;
            }
        }
        *coarse_nnz = result + 1;
    } else {
        *coarse_nnz = nnz;
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(
    GKO_DECLARE_PGM_COUNT_UNREPEATED_NNZ_KERNEL);


template <typename ValueType, typename IndexType>
void find_strongest_neighbor(
    std::shared_ptr<const ReferenceExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> weight_mtx,
    const matrix::Diagonal<ValueType>* diag, array<IndexType>& agg,
    array<IndexType>& strongest_neighbor)
{
    const auto row_ptrs = weight_mtx.row_ptrs;
    const auto col_idxs = weight_mtx.col_idxs;
    const auto vals = weight_mtx.values;
    const auto diag_vals = diag->get_const_values();
    for (size_type row = 0; row < agg.get_size(); row++) {
        auto max_weight_unagg = zero<ValueType>();
        auto max_weight_agg = zero<ValueType>();
        IndexType strongest_unagg = -1;
        IndexType strongest_agg = -1;
        if (agg.get_const_data()[row] == -1) {
            for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
                auto col = col_idxs[idx];
                if (col == row) {
                    continue;
                }
                auto weight =
                    vals[idx] / max(abs(diag_vals[row]), abs(diag_vals[col]));
                if (agg.get_const_data()[col] == -1 &&
                    std::tie(weight, col) >
                        std::tie(max_weight_unagg, strongest_unagg)) {
                    max_weight_unagg = weight;
                    strongest_unagg = col;
                } else if (agg.get_const_data()[col] != -1 &&
                           std::tie(weight, col) >
                               std::tie(max_weight_agg, strongest_agg)) {
                    max_weight_agg = weight;
                    strongest_agg = col;
                }
            }

            if (strongest_unagg == -1 && strongest_agg != -1) {
                // all neighbor is agg, connect to the strongest agg
                agg.get_data()[row] = agg.get_data()[strongest_agg];
            } else if (strongest_unagg != -1) {
                // set the strongest neighbor in the unagg group
                strongest_neighbor.get_data()[row] = strongest_unagg;
            } else {
                // no neighbor
                strongest_neighbor.get_data()[row] = row;
            }
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_FIND_STRONGEST_NEIGHBOR);


template <typename ValueType, typename IndexType>
void assign_to_exist_agg(
    std::shared_ptr<const ReferenceExecutor> exec,
    matrix::view::csr<const ValueType, const IndexType> weight_mtx,
    const matrix::Diagonal<ValueType>* diag, array<IndexType>& agg,
    array<IndexType>& intermediate_agg)
{
    const auto row_ptrs = weight_mtx.row_ptrs;
    const auto col_idxs = weight_mtx.col_idxs;
    const auto vals = weight_mtx.values;
    const auto agg_const_val = agg.get_const_data();
    auto agg_val = (intermediate_agg.get_size() > 0)
                       ? intermediate_agg.get_data()
                       : agg.get_data();
    const auto diag_vals = diag->get_const_values();
    for (IndexType row = 0; row < agg.get_size(); row++) {
        if (agg_const_val[row] != -1) {
            continue;
        }
        auto max_weight_agg = zero<ValueType>();
        IndexType strongest_agg = -1;
        for (auto idx = row_ptrs[row]; idx < row_ptrs[row + 1]; idx++) {
            auto col = col_idxs[idx];
            if (col == row) {
                continue;
            }
            auto weight =
                vals[idx] / max(abs(diag_vals[row]), abs(diag_vals[col]));
            if (agg_const_val[col] != -1 &&
                std::tie(weight, col) >
                    std::tie(max_weight_agg, strongest_agg)) {
                max_weight_agg = weight;
                strongest_agg = col;
            }
        }
        if (strongest_agg != -1) {
            agg_val[row] = agg_const_val[strongest_agg];
        } else {
            agg_val[row] = row;
        }
    }

    if (intermediate_agg.get_size() > 0) {
        // Copy the intermediate_agg to agg
        agg = intermediate_agg;
    }
}

GKO_INSTANTIATE_FOR_EACH_NON_COMPLEX_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_ASSIGN_TO_EXIST_AGG);


template <typename ValueType, typename IndexType>
void sort_row_major_with_mapping(std::shared_ptr<const DefaultExecutor> exec,
                                 size_type nnz, IndexType* row_idxs,
                                 IndexType* col_idxs, ValueType* vals,
                                 IndexType* mapping_cols)
{
    auto it = detail::make_zip_iterator(row_idxs, col_idxs, vals, mapping_cols);
    std::stable_sort(it, it + nnz, [](auto a, auto b) {
        return std::tie(get<0>(a), get<1>(a)) < std::tie(get<0>(b), get<1>(b));
    });
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_SORT_ROW_MAJOR_WITH_MAPPING);


template <typename ValueType, typename IndexType>
void compute_coarse_coo(std::shared_ptr<const DefaultExecutor> exec,
                        size_type fine_nnz, const IndexType* row_idxs,
                        const IndexType* col_idxs, const ValueType* vals,
                        matrix::view::coo<ValueType, IndexType> coarse_coo,
                        IndexType* mapping_rows)
{
    auto coarse_row = coarse_coo.row_idxs;
    auto coarse_col = coarse_coo.col_idxs;
    auto coarse_val = coarse_coo.values;
    size_type coarse_idxs = 0;
    IndexType curr_row = row_idxs[0];
    IndexType curr_col = col_idxs[0];
    ValueType temp_val = vals[0];
    IndexType count = 1;
    for (size_type idxs = 1; idxs < fine_nnz; idxs++) {
        if (curr_row != row_idxs[idxs] || curr_col != col_idxs[idxs]) {
            coarse_row[coarse_idxs] = curr_row;
            coarse_col[coarse_idxs] = curr_col;
            coarse_val[coarse_idxs] = temp_val;
            if (mapping_rows) {
                mapping_rows[coarse_idxs] = count;
            }
            curr_row = row_idxs[idxs];
            curr_col = col_idxs[idxs];
            temp_val = vals[idxs];
            count = 1;
            coarse_idxs++;
            continue;
        }
        temp_val += vals[idxs];
        count++;
    }
    GKO_ASSERT(coarse_idxs + 1 == coarse_coo.num_stored_elements);
    coarse_row[coarse_idxs] = curr_row;
    coarse_col[coarse_idxs] = curr_col;
    coarse_val[coarse_idxs] = temp_val;
    if (mapping_rows) {
        mapping_rows[coarse_idxs] = count;
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_COMPUTE_COARSE_COO);


template <typename IndexType>
void count_block_graph_nnz(std::shared_ptr<const DefaultExecutor> exec,
                           size_type num_nodes, unsigned block_size,
                           const IndexType* fine_row_ptrs,
                           const IndexType* fine_col_idxs,
                           IndexType* node_row_ptrs)
{
    constexpr unsigned max_bs = 8;
    const IndexType bs_idx = static_cast<IndexType>(block_size);
    for (size_type node = 0; node < num_nodes; ++node) {
        IndexType pos[max_bs];
        IndexType end[max_bs];
        const auto base_row = node * block_size;
        for (unsigned r = 0; r < block_size; ++r) {
            pos[r] = fine_row_ptrs[base_row + r];
            end[r] = fine_row_ptrs[base_row + r + 1];
        }
        IndexType count = 0;
        while (true) {
            IndexType min_bcol = std::numeric_limits<IndexType>::max();
            bool any = false;
            for (unsigned r = 0; r < block_size; ++r) {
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
            for (unsigned r = 0; r < block_size; ++r) {
                while (pos[r] < end[r] &&
                       fine_col_idxs[pos[r]] / bs_idx == min_bcol) {
                    ++pos[r];
                }
            }
        }
        node_row_ptrs[node] = count;
    }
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
    using real_t = remove_complex<ValueType>;
    using acc_t =
        std::conditional_t<std::is_same_v<real_t, double>, double, float>;
    constexpr unsigned max_bs = 8;
    const IndexType bs_idx = static_cast<IndexType>(block_size);
    const auto fine_row_ptrs = fine_csr.row_ptrs;
    const auto fine_col_idxs = fine_csr.col_idxs;
    const auto fine_vals = fine_csr.values;
    for (size_type node = 0; node < num_nodes; ++node) {
        IndexType pos[max_bs];
        IndexType end[max_bs];
        const auto base_row = node * block_size;
        for (unsigned r = 0; r < block_size; ++r) {
            pos[r] = fine_row_ptrs[base_row + r];
            end[r] = fine_row_ptrs[base_row + r + 1];
        }
        IndexType out = node_row_ptrs[node];
        while (true) {
            IndexType min_bcol = std::numeric_limits<IndexType>::max();
            bool any = false;
            for (unsigned r = 0; r < block_size; ++r) {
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
            for (unsigned r = 0; r < block_size; ++r) {
                while (pos[r] < end[r] &&
                       fine_col_idxs[pos[r]] / bs_idx == min_bcol) {
                    const auto v_abs = static_cast<acc_t>(abs(fine_vals[pos[r]]));
                    sum_sq += v_abs * v_abs;
                    ++pos[r];
                }
            }
            node_col_idxs[out] = min_bcol;
            node_vals[out] = static_cast<real_t>(std::sqrt(sum_sq));
            ++out;
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_FILL_BLOCK_GRAPH_KERNEL);


template <typename IndexType>
void lift_block_agg(std::shared_ptr<const DefaultExecutor> exec,
                    size_type num_nodes, unsigned block_size,
                    const IndexType* node_agg, IndexType* scalar_agg)
{
    const IndexType bs_idx = static_cast<IndexType>(block_size);
    for (size_type node = 0; node < num_nodes; ++node) {
        const IndexType fine_base = static_cast<IndexType>(node) * bs_idx;
        const IndexType coarse_base = node_agg[node] * bs_idx;
        for (unsigned c = 0; c < block_size; ++c) {
            scalar_agg[fine_base + static_cast<IndexType>(c)] =
                coarse_base + static_cast<IndexType>(c);
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_LIFT_BLOCK_AGG_KERNEL);


template <typename ValueType, typename IndexType>
void build_tentative_prolongation(std::shared_ptr<const DefaultExecutor> exec,
                                  size_type num_rows, const IndexType* agg,
                                  IndexType* row_ptrs, IndexType* col_idxs,
                                  ValueType* vals)
{
    for (size_type i = 0; i <= num_rows; ++i) {
        row_ptrs[i] = static_cast<IndexType>(i);
    }
    for (size_type i = 0; i < num_rows; ++i) {
        col_idxs[i] = agg[i];
        vals[i] = one<ValueType>();
    }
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
    using real_t = remove_complex<ValueType>;
    using acc_t =
        std::conditional_t<std::is_same_v<real_t, double>, double, float>;
    const auto num_rows = fine_csr.size[0];
    const auto row_ptrs = fine_csr.row_ptrs;
    const auto col_idxs = fine_csr.col_idxs;
    const auto a_vals = fine_csr.values;
    const acc_t drop_tol_v = static_cast<acc_t>(drop_tol);
    const acc_t drop_tol_sq = drop_tol_v * drop_tol_v;
    for (size_type row = 0; row < num_rows; ++row) {
        const auto start = row_ptrs[row];
        const auto end = row_ptrs[row + 1];
        const ValueType d = diag[row];
        const acc_t diag_r = static_cast<acc_t>(abs(d));
        bool has_diag = false;
        IndexType kept_off = 0;
        for (auto idx = start; idx < end; ++idx) {
            const auto col = col_idxs[idx];
            if (col == static_cast<IndexType>(row)) {
                has_diag = true;
            } else if (d != zero<ValueType>()) {
                const acc_t av = static_cast<acc_t>(abs(a_vals[idx]));
                if (av > acc_t(0) &&
                    (drop_tol_v <= acc_t(0) ||
                     av * av >= drop_tol_sq * diag_r *
                                    static_cast<acc_t>(abs(diag[col])))) {
                    ++kept_off;
                }
            }
        }
        if (d == zero<ValueType>() || kept_off == 0) {
            s_row_ptrs[row] = has_diag ? IndexType{1} : IndexType{0};
        } else {
            s_row_ptrs[row] =
                (has_diag ? IndexType{1} : IndexType{0}) + kept_off;
        }
    }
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
    using real_t = remove_complex<ValueType>;
    using acc_t =
        std::conditional_t<std::is_same_v<real_t, double>, double, float>;
    const auto num_rows = fine_csr.size[0];
    const auto row_ptrs = fine_csr.row_ptrs;
    const auto col_idxs = fine_csr.col_idxs;
    const auto a_vals = fine_csr.values;
    const acc_t drop_tol_v = static_cast<acc_t>(drop_tol);
    const acc_t drop_tol_sq = drop_tol_v * drop_tol_v;
    const IndexType bs_idx = static_cast<IndexType>(block_size);
    for (size_type row = 0; row < num_rows; ++row) {
        const auto start = row_ptrs[row];
        const auto end = row_ptrs[row + 1];
        const ValueType d = diag[row];
        const acc_t diag_r = static_cast<acc_t>(abs(d));
        const IndexType row_comp = static_cast<IndexType>(row) % bs_idx;

        IndexType kept_off = 0;
        ValueType lumped_drop = zero<ValueType>();
        if (d != zero<ValueType>()) {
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
                } else if (col % bs_idx == row_comp) {
                    lumped_drop += a_vals[idx];
                }
            }
        }

        IndexType out = s_row_ptrs[row];
        if (d == zero<ValueType>() || kept_off == 0) {
            for (auto idx = start; idx < end; ++idx) {
                if (col_idxs[idx] == static_cast<IndexType>(row)) {
                    s_col_idxs[out] = col_idxs[idx];
                    s_vals[out] = one<ValueType>();
                    ++out;
                    break;
                }
            }
            continue;
        }

        ValueType eff_diag = d + lumped_drop;
        if (static_cast<acc_t>(abs(eff_diag)) < acc_t(0.5) * diag_r) {
            eff_diag = d;
        }
        const ValueType scale = omega / eff_diag;
        for (auto idx = start; idx < end; ++idx) {
            const auto col = col_idxs[idx];
            if (col == static_cast<IndexType>(row)) {
                s_col_idxs[out] = col;
                s_vals[out] = one<ValueType>() - omega;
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
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_FILL_JACOBI_SMOOTHER_KERNEL);


template <typename ValueType>
void fill_power_init(std::shared_ptr<const DefaultExecutor> exec,
                     size_type num_rows, ValueType* vals)
{
    for (size_type i = 0; i < num_rows; ++i) {
        vals[i] = ((i & 1) == 0) ? one<ValueType>() : -one<ValueType>();
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_PGM_FILL_POWER_INIT_KERNEL);


template <typename ValueType>
void inv_diag_scale(std::shared_ptr<const DefaultExecutor> exec,
                    size_type num_rows, const ValueType* diag, ValueType* vals)
{
    for (size_type i = 0; i < num_rows; ++i) {
        const ValueType d = diag[i];
        vals[i] = (d != zero<ValueType>()) ? (vals[i] / d) : zero<ValueType>();
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_TYPE(GKO_DECLARE_PGM_INV_DIAG_SCALE_KERNEL);


}  // namespace pgm
}  // namespace reference
}  // namespace kernels
}  // namespace gko
