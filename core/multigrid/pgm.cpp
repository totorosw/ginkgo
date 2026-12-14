// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "ginkgo/core/multigrid/pgm.hpp"

#include <algorithm>
#include <limits>
#include <utility>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/mpi.hpp>
#include <ginkgo/core/base/polymorphic_object.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/base/utils.hpp>
#include <ginkgo/core/distributed/base.hpp>
#include <ginkgo/core/distributed/matrix.hpp>
#include <ginkgo/core/distributed/partition.hpp>
#include <ginkgo/core/distributed/partition_helpers.hpp>
#include <ginkgo/core/distributed/vector.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/dense.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>
#include <ginkgo/core/matrix/identity.hpp>
#include <ginkgo/core/matrix/multivector.hpp>
#include <ginkgo/core/matrix/row_gatherer.hpp>
#include <ginkgo/core/matrix/sparsity_csr.hpp>

#include "core/base/array_access.hpp"
#include "core/base/device_matrix_data_kernels.hpp"
#include "core/base/dispatch_helper.hpp"
#include "core/base/iterator_factory.hpp"
#include "core/base/utils.hpp"
#include "core/components/fill_array_kernels.hpp"
#include "core/components/format_conversion_kernels.hpp"
#include "core/components/gather_kernels.hpp"
#include "core/components/prefix_sum_kernels.hpp"
#include "core/config/config_helper.hpp"
#include "core/distributed/helpers.hpp"
#include "core/distributed/index_map_kernels.hpp"
#include "core/matrix/csr_builder.hpp"
#include "core/multigrid/pgm_kernels.hpp"


namespace gko {
namespace multigrid {
namespace pgm {
namespace {


GKO_REGISTER_OPERATION(match_edge, pgm::match_edge);
GKO_REGISTER_OPERATION(count_unagg, pgm::count_unagg);
GKO_REGISTER_OPERATION(renumber, pgm::renumber);
GKO_REGISTER_OPERATION(find_strongest_neighbor, pgm::find_strongest_neighbor);
GKO_REGISTER_OPERATION(assign_to_exist_agg, pgm::assign_to_exist_agg);
GKO_REGISTER_OPERATION(sort_agg, pgm::sort_agg);
GKO_REGISTER_OPERATION(map_row, pgm::map_row);
GKO_REGISTER_OPERATION(map_col, pgm::map_col);
GKO_REGISTER_OPERATION(sort_row_major, components::sort_row_major);
GKO_REGISTER_OPERATION(sort_row_major_with_mapping,
                       pgm::sort_row_major_with_mapping);
GKO_REGISTER_OPERATION(count_unrepeated_nnz, pgm::count_unrepeated_nnz);
GKO_REGISTER_OPERATION(compute_coarse_coo, pgm::compute_coarse_coo);
GKO_REGISTER_OPERATION(fill_array, components::fill_array);
GKO_REGISTER_OPERATION(fill_seq_array, components::fill_seq_array);
GKO_REGISTER_OPERATION(convert_idxs_to_ptrs, components::convert_idxs_to_ptrs);
GKO_REGISTER_OPERATION(gather, components::gather);
GKO_REGISTER_OPERATION(prefix_sum_nonnegative,
                       components::prefix_sum_nonnegative);
GKO_REGISTER_OPERATION(count_block_graph_nnz, pgm::count_block_graph_nnz);
GKO_REGISTER_OPERATION(fill_block_graph, pgm::fill_block_graph);
GKO_REGISTER_OPERATION(lift_block_agg, pgm::lift_block_agg);
GKO_REGISTER_OPERATION(build_tentative_prolongation,
                       pgm::build_tentative_prolongation);
GKO_REGISTER_OPERATION(count_jacobi_smoother_nnz,
                       pgm::count_jacobi_smoother_nnz);
GKO_REGISTER_OPERATION(fill_jacobi_smoother, pgm::fill_jacobi_smoother);
GKO_REGISTER_OPERATION(fill_power_init, pgm::fill_power_init);
GKO_REGISTER_OPERATION(inv_diag_scale, pgm::inv_diag_scale);


}  // anonymous namespace
}  // namespace pgm
namespace index_map {
namespace {


GKO_REGISTER_OPERATION(map_to_global, index_map::map_to_global);


}
}  // namespace index_map

namespace {


template <typename IndexType>
void agg_to_restrict(std::shared_ptr<const Executor> exec, IndexType num_agg,
                     const gko::array<IndexType>& agg, IndexType* row_ptrs,
                     IndexType* col_idxs)
{
    const IndexType num = agg.get_size();
    gko::array<IndexType> row_idxs(exec, agg);
    exec->run(pgm::make_fill_seq_array(col_idxs, num));
    // sort the pair (int, agg) to (row_idxs, col_idxs)
    exec->run(pgm::make_sort_agg(num, row_idxs.get_data(), col_idxs));
    // row_idxs->row_ptrs
    exec->run(pgm::make_convert_idxs_to_ptrs(row_idxs.get_data(), num, num_agg,
                                             row_ptrs));
}


/**
 * Builds the coarse matrix of an aggregation.
 *
 * If with_mapping is set, the coarse-to-fine mapping is built alongside it
 * and returned as the second element of the pair. The mapping is a
 * SparsityCsr of dimension (coarse nnz) x (fine nnz) whose row i holds the
 * fine nonzero indices summed into the coarse nonzero i, so that applying it
 * to the fine values recomputes the coarse values. Building it costs one
 * additional index array of the fine number of nonzeros, which is why it is
 * opt-in: without it the second element of the pair is a nullptr.
 */
template <typename ValueType, typename IndexType>
std::pair<std::shared_ptr<matrix::Csr<ValueType, IndexType>>,
          std::shared_ptr<matrix::SparsityCsr<ValueType, IndexType>>>
generate_coarse(std::shared_ptr<const Executor> exec,
                const matrix::Csr<ValueType, IndexType>* fine_csr,
                IndexType num_agg, const gko::array<IndexType>& agg,
                IndexType off_diag_num_agg,
                const gko::array<IndexType>& off_diag_agg, bool with_mapping)
{
    const auto num = fine_csr->get_size()[0];
    const auto nnz = fine_csr->get_num_stored_elements();
    // the mapping stores one fine index per nonzero, so IndexType has to be
    // able to address all of them
    if (with_mapping &&
        nnz > static_cast<size_type>(std::numeric_limits<IndexType>::max())) {
        throw OverflowError(__FILE__, __LINE__, "IndexType");
    }
    gko::array<IndexType> row_idxs(exec, nnz);
    gko::array<IndexType> col_idxs(exec, nnz);
    gko::array<ValueType> vals(exec, nnz);
    gko::array<IndexType> mapping_cols(exec, with_mapping ? nnz : 0);
    exec->copy_from(exec, nnz, fine_csr->get_const_values(), vals.get_data());

    if (nnz == 0) {
        // An empty fine block gives an empty coarse block. Still return a
        // valid (empty) mapping, such that value-only updates can apply it
        // unconditionally.
        auto empty_mapping =
            with_mapping ? matrix::SparsityCsr<ValueType, IndexType>::create(
                               exec, dim<2>{0, 0}, std::move(mapping_cols),
                               gko::array<IndexType>(exec, {zero<IndexType>()}))
                         : nullptr;
        return std::make_pair(matrix::Csr<ValueType, IndexType>::create(
                                  exec, dim<2>(num_agg, off_diag_num_agg)),
                              std::move(empty_mapping));
    }

    // map row_ptrs to coarse row index
    exec->run(pgm::make_map_row(num, fine_csr->get_const_row_ptrs(),
                                agg.get_const_data(), row_idxs.get_data()));
    // map col_idxs to coarse col index
    exec->run(pgm::make_map_col(nnz, fine_csr->get_const_col_idxs(),
                                off_diag_agg.get_const_data(),
                                col_idxs.get_data()));
    // sort by row, col
    // Because reduce_by_key is not deterministic, so we do not need
    // stable_sort_by_key
    // TODO: If we have deterministic reduce_by_key, we might consider
    // stable_sort_by_key
    if (with_mapping) {
        // carry the original position of every nonzero through the sort, it
        // becomes the column index of the mapping
        exec->run(pgm::make_fill_seq_array(mapping_cols.get_data(), nnz));
        exec->run(pgm::make_sort_row_major_with_mapping(
            nnz, row_idxs.get_data(), col_idxs.get_data(), vals.get_data(),
            mapping_cols.get_data()));
    } else {
        exec->run(pgm::make_sort_row_major(
            nnz, row_idxs.get_data(), col_idxs.get_data(), vals.get_data()));
    }
    // compute the total nnz and create the fine csr
    size_type coarse_nnz = 0;
    exec->run(pgm::make_count_unrepeated_nnz(nnz, row_idxs.get_const_data(),
                                             col_idxs.get_const_data(),
                                             &coarse_nnz));
    // the number of fine nonzeros reduced into each coarse nonzero, which
    // becomes the row pointers of the mapping after the prefix sum
    gko::array<IndexType> mapping_rows(exec, with_mapping ? coarse_nnz + 1 : 0);
    // reduce by key (row, col)
    auto coarse_coo = matrix::Coo<ValueType, IndexType>::create(
        exec,
        gko::dim<2>{static_cast<size_type>(num_agg),
                    static_cast<size_type>(off_diag_num_agg)},
        coarse_nnz);
    exec->run(pgm::make_compute_coarse_coo(
        nnz, row_idxs.get_const_data(), col_idxs.get_const_data(),
        vals.get_const_data(), coarse_coo->get_device_view(),
        with_mapping ? mapping_rows.get_data() : nullptr));
    // use move_to
    auto coarse_csr = matrix::Csr<ValueType, IndexType>::create(exec);
    coarse_csr->move_from(coarse_coo);
    if (!with_mapping) {
        return std::make_pair(std::move(coarse_csr), nullptr);
    }
    exec->run(pgm::make_prefix_sum_nonnegative(mapping_rows.get_data(),
                                               coarse_nnz + 1));
    auto mapping_csr = matrix::SparsityCsr<ValueType, IndexType>::create(
        exec, dim<2>{coarse_nnz, nnz}, std::move(mapping_cols),
        std::move(mapping_rows));
    return std::make_pair(std::move(coarse_csr), std::move(mapping_csr));
}


template <typename ValueType, typename IndexType>
std::pair<std::shared_ptr<matrix::Csr<ValueType, IndexType>>,
          std::shared_ptr<matrix::SparsityCsr<ValueType, IndexType>>>
generate_coarse(std::shared_ptr<const Executor> exec,
                const matrix::Csr<ValueType, IndexType>* fine_csr,
                IndexType num_agg, const gko::array<IndexType>& agg,
                bool with_mapping)
{
    return generate_coarse(exec, fine_csr, num_agg, agg, num_agg, agg,
                           with_mapping);
}


/**
 * Recomputes the values of a coarse matrix with an unchanged sparsity pattern
 * from the fine values, through the coarse-to-fine mapping.
 */
template <typename ValueType, typename IndexType>
void update_coarse_values(
    std::shared_ptr<const Executor> exec,
    const matrix::SparsityCsr<ValueType, IndexType>* mapping,
    const matrix::Csr<ValueType, IndexType>* fine,
    matrix::Csr<ValueType, IndexType>* coarse)
{
    auto fine_vals = matrix::MultiVector<ValueType>::create_const(
        exec, dim<2>{fine->get_num_stored_elements(), 1},
        make_const_array_view(exec, fine->get_num_stored_elements(),
                              fine->get_const_values()),
        1);
    auto coarse_vals = matrix::MultiVector<ValueType>::create(
        exec, dim<2>{coarse->get_num_stored_elements(), 1},
        make_array_view(exec, coarse->get_num_stored_elements(),
                        coarse->get_values()),
        1);
    mapping->apply(fine_vals, coarse_vals);
}


/**
 * Checks that a fine block still matches the mapping built for it.
 *
 * The mapping has one column per fine nonzero, so comparing the number of
 * columns against the number of nonzeros of the new block catches every
 * change in the number of nonzeros. A different pattern with the same number
 * of nonzeros is not detectable without comparing the patterns themselves,
 * which costs as much as the update, so it stays a precondition of
 * generate_reuse().
 */
template <typename ValueType, typename IndexType>
size_type mapping_nnz(const matrix::SparsityCsr<ValueType, IndexType>* mapping)
{
    return mapping ? mapping->get_size()[1] : size_type{};
}


template <typename ValueType, typename IndexType>
bool mapping_matches(const matrix::SparsityCsr<ValueType, IndexType>* mapping,
                     const matrix::Csr<ValueType, IndexType>* fine)
{
    return mapping != nullptr &&
           mapping->get_size()[1] == fine->get_num_stored_elements();
}


#if GINKGO_BUILD_MPI


/** The distributed matrix types the fine operator can take. */
template <typename ValueType, typename IndexType>
using fst_mtx_type = distributed::Matrix<ValueType, IndexType, IndexType>;
template <typename ValueType, typename IndexType>
using snd_mtx_type = distributed::Matrix<ValueType, IndexType, int64>;


#endif  // GINKGO_BUILD_MPI


}  // namespace


template <typename ValueType, typename IndexType>
typename Pgm<ValueType, IndexType>::parameters_type
Pgm<ValueType, IndexType>::parse(const config::pnode& config,
                                 const config::registry& context,
                                 const config::type_descriptor& td_for_child)
{
    auto params = Pgm<ValueType, IndexType>::build();
    config::config_check_decorator config_check(config);
    if (auto& obj = config_check.get("max_iterations")) {
        params.with_max_iterations(config::get_value<unsigned>(obj));
    }
    if (auto& obj = config_check.get("max_unassigned_ratio")) {
        params.with_max_unassigned_ratio(config::get_value<double>(obj));
    }
    if (auto& obj = config_check.get("deterministic")) {
        params.with_deterministic(config::get_value<bool>(obj));
    }
    if (auto& obj = config_check.get("skip_sorting")) {
        params.with_skip_sorting(config::get_value<bool>(obj));
    }
    if (auto& obj = config_check.get("block_size")) {
        params.with_block_size(config::get_value<unsigned>(obj));
    }
    if (auto& obj = config_check.get("coarsening_passes")) {
        params.with_coarsening_passes(config::get_value<unsigned>(obj));
    }
    if (auto& obj = config_check.get("smoothing_factor")) {
        params.with_smoothing_factor(config::get_value<double>(obj));
    }
    if (auto& obj = config_check.get("smoothing_drop_tol")) {
        params.with_smoothing_drop_tol(config::get_value<double>(obj));
    }

    return params;
}


namespace detail {


template <typename RealValueType, typename IndexType>
void run_single_pass_matching(
    std::shared_ptr<const Executor> exec,
    const matrix::Csr<RealValueType, IndexType>* weight_mtx,
    unsigned max_iterations, double max_unassigned_ratio, bool deterministic,
    array<IndexType>& agg, IndexType* out_num_agg)
{
    const auto num_rows = weight_mtx->get_size()[0];
    agg.resize_and_reset(num_rows);
    array<IndexType> strongest_neighbor(exec, num_rows);
    array<IndexType> intermediate_agg(exec, deterministic ? num_rows : 0);

    exec->run(
        pgm::make_fill_array(agg.get_data(), agg.get_size(), -one<IndexType>()));
    IndexType num_unagg = static_cast<IndexType>(num_rows);
    IndexType num_unagg_prev = num_unagg;
    auto diag = weight_mtx->extract_diagonal();
    for (unsigned i = 0; i < max_iterations; i++) {
        exec->run(pgm::make_find_strongest_neighbor(
            weight_mtx->get_const_device_view(), diag.get(), agg,
            strongest_neighbor));
        exec->run(pgm::make_match_edge(strongest_neighbor, agg));
        exec->run(pgm::make_count_unagg(agg, &num_unagg));
        if (num_unagg == 0 || num_unagg == num_unagg_prev ||
            num_unagg < max_unassigned_ratio * num_rows) {
            break;
        }
        num_unagg_prev = num_unagg;
    }
    if (num_unagg != 0 && deterministic) {
        intermediate_agg = agg;
    }
    if (num_unagg != 0) {
        exec->run(pgm::make_assign_to_exist_agg(
            weight_mtx->get_const_device_view(), diag.get(), agg,
            intermediate_agg));
    }
    exec->run(pgm::make_renumber(agg, out_num_agg));
}


template <typename ValueType, typename IndexType>
remove_complex<ValueType> estimate_inv_diag_spectral_radius(
    std::shared_ptr<const Executor> exec,
    const matrix::Csr<ValueType, IndexType>* local_matrix,
    const matrix::Diagonal<ValueType>* diag)
{
    using vec_t = matrix::MultiVector<ValueType>;
    using real_t = remove_complex<ValueType>;
    using norm_t = matrix::MultiVector<real_t>;

    const auto num_rows = local_matrix->get_size()[0];
    if (num_rows == 0) {
        return one<real_t>();
    }
    auto v = vec_t::create(exec, dim<2>{num_rows, 1});
    auto w = vec_t::create(exec, dim<2>{num_rows, 1});
    auto nrm = norm_t::create(exec, dim<2>{1, 1});
    auto nrm_h = norm_t::create(exec->get_host(), dim<2>{1, 1});

    exec->run(pgm::make_fill_power_init(num_rows, v->get_values()));
    v->compute_norm2(nrm.get());
    nrm->convert_to(nrm_h.get());
    real_t init_norm = nrm_h->at(0, 0);
    if (init_norm > zero<real_t>()) {
        auto inv = initialize<vec_t>(
            {static_cast<ValueType>(one<real_t>() / init_norm)}, exec);
        v->scale(inv.get());
    }

    real_t rho = one<real_t>();
    for (int it = 0; it < 10; ++it) {
        local_matrix->apply(v.get(), w.get());
        exec->run(pgm::make_inv_diag_scale(
            num_rows, diag->get_const_values(), w->get_values()));
        w->compute_norm2(nrm.get());
        nrm->convert_to(nrm_h.get());
        rho = nrm_h->at(0, 0);
        if (!(rho > zero<real_t>())) {
            return one<real_t>();
        }
        auto inv = initialize<vec_t>(
            {static_cast<ValueType>(one<real_t>() / rho)}, exec);
        w->scale(inv.get());
        std::swap(v, w);
    }
    return rho;
}


}  // namespace detail


template <typename ValueType, typename IndexType>
std::tuple<std::shared_ptr<LinOp>, std::shared_ptr<LinOp>,
           std::shared_ptr<LinOp>>
Pgm<ValueType, IndexType>::generate_local(
    std::shared_ptr<const matrix::Csr<ValueType, IndexType>> local_matrix,
    std::shared_ptr<const matrix::SparsityCsr<ValueType, IndexType>>* mapping)
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    using real_type = remove_complex<ValueType>;
    using weight_csr_type = remove_complex<csr_type>;
    auto exec = this->get_executor();
    const auto num_rows = local_matrix->get_size()[0];
    const unsigned bs =
        (parameters_.block_size > 1u && parameters_.block_size <= 8u &&
         num_rows % parameters_.block_size == 0)
            ? parameters_.block_size
            : 1u;
    const size_type num_nodes = num_rows / bs;
    auto half_scalar = initialize<matrix::MultiVector<real_type>>(
        {static_cast<real_type>(0.5)}, exec);

    std::shared_ptr<const weight_csr_type> cur_weight;
    if (bs > 1u) {
        array<IndexType> node_row_ptrs(exec, num_nodes + 1);
        exec->run(pgm::make_count_block_graph_nnz(
            num_nodes, bs, local_matrix->get_const_row_ptrs(),
            local_matrix->get_const_col_idxs(), node_row_ptrs.get_data()));
        exec->run(pgm::make_prefix_sum_nonnegative(node_row_ptrs.get_data(),
                                                   num_nodes + 1));
        const auto node_nnz =
            static_cast<size_type>(get_element(node_row_ptrs, num_nodes));
        array<IndexType> node_col_idxs(exec, node_nnz);
        array<real_type> node_vals(exec, node_nnz);
        exec->run(pgm::make_fill_block_graph(
            num_nodes, bs, local_matrix->get_const_device_view(),
            node_row_ptrs.get_const_data(), node_col_idxs.get_data(),
            node_vals.get_data()));
        auto block_csr = share(weight_csr_type::create(
            exec, dim<2>{num_nodes, num_nodes}, std::move(node_vals),
            std::move(node_col_idxs), std::move(node_row_ptrs)));
        cur_weight = share(block_csr->scale_add(
            half_scalar, half_scalar,
            as<weight_csr_type>(block_csr->transpose())));
    } else {
        auto abs_mtx = local_matrix->compute_absolute();
        cur_weight = share(abs_mtx->scale_add(
            half_scalar, half_scalar,
            as<weight_csr_type>(abs_mtx->transpose())));
    }

    array<IndexType> node_agg(exec, num_nodes);
    IndexType cur_num_agg = 0;
    detail::run_single_pass_matching(
        exec, cur_weight.get(), parameters_.max_iterations,
        parameters_.max_unassigned_ratio, parameters_.deterministic, node_agg,
        &cur_num_agg);

    const unsigned passes = std::max(1u, parameters_.coarsening_passes);
    array<IndexType> pass_agg = node_agg;
    for (unsigned p = 1; p < passes; ++p) {
        if (cur_num_agg <= 2 ||
            static_cast<size_type>(cur_num_agg) >= cur_weight->get_size()[0]) {
            break;
        }
        auto [contracted, unused_map] = generate_coarse(
            exec, cur_weight.get(), cur_num_agg, pass_agg, false);
        (void)unused_map;
        cur_weight = contracted;
        IndexType next_num_agg = 0;
        detail::run_single_pass_matching(
            exec, cur_weight.get(), parameters_.max_iterations,
            parameters_.max_unassigned_ratio, parameters_.deterministic,
            pass_agg, &next_num_agg);
        array<IndexType> composed_agg(exec, num_nodes);
        exec->run(pgm::make_gather(num_nodes, pass_agg.get_const_data(),
                                   node_agg.get_const_data(),
                                   composed_agg.get_data()));
        node_agg = std::move(composed_agg);
        cur_num_agg = next_num_agg;
    }

    IndexType num_agg = 0;
    if (bs > 1u) {
        agg_.resize_and_reset(num_rows);
        exec->run(pgm::make_lift_block_agg(
            num_nodes, bs, node_agg.get_const_data(), agg_.get_data()));
        num_agg = cur_num_agg * static_cast<IndexType>(bs);
    } else {
        agg_ = std::move(node_agg);
        num_agg = cur_num_agg;
    }

    const gko::dim<2>::dimension_type coarse_dim = num_agg;
    const auto fine_dim = num_rows;

    if (parameters_.smoothing_factor != 0.0) {
        auto diag = local_matrix->extract_diagonal();
        real_type omega_real;
        if (parameters_.smoothing_factor > 0.0) {
            omega_real = static_cast<real_type>(parameters_.smoothing_factor);
        } else {
            const real_type rho = detail::estimate_inv_diag_spectral_radius(
                exec, local_matrix.get(), diag.get());
            const double rho_d = std::max<double>(static_cast<double>(rho), 1.0);
            const double est = std::clamp(4.0 / (3.0 * 1.05 * rho_d), 0.1, 0.85);
            omega_real = static_cast<real_type>(est);
        }
        const ValueType omega_val = static_cast<ValueType>(omega_real);

        array<IndexType> p0_row_ptrs(exec, fine_dim + 1);
        array<IndexType> p0_col_idxs(exec, fine_dim);
        array<ValueType> p0_vals(exec, fine_dim);
        exec->run(pgm::make_build_tentative_prolongation(
            fine_dim, agg_.get_const_data(), p0_row_ptrs.get_data(),
            p0_col_idxs.get_data(), p0_vals.get_data()));
        auto P0 = share(csr_type::create(
            exec, gko::dim<2>{fine_dim, coarse_dim}, std::move(p0_vals),
            std::move(p0_col_idxs), std::move(p0_row_ptrs)));

        const real_type drop_tol =
            static_cast<real_type>(std::max(0.0, parameters_.smoothing_drop_tol));
        array<IndexType> s_row_ptrs(exec, fine_dim + 1);
        exec->run(pgm::make_count_jacobi_smoother_nnz(
            drop_tol, local_matrix->get_const_device_view(),
            diag->get_const_values(), s_row_ptrs.get_data()));
        exec->run(pgm::make_prefix_sum_nonnegative(s_row_ptrs.get_data(),
                                                   fine_dim + 1));
        const auto s_nnz =
            static_cast<size_type>(get_element(s_row_ptrs, fine_dim));
        array<IndexType> s_col_idxs(exec, s_nnz);
        array<ValueType> s_vals(exec, s_nnz);
        exec->run(pgm::make_fill_jacobi_smoother(
            omega_val, drop_tol, bs, local_matrix->get_const_device_view(),
            diag->get_const_values(), s_row_ptrs.get_const_data(),
            s_col_idxs.get_data(), s_vals.get_data()));
        auto S = share(csr_type::create(
            exec, gko::dim<2>{fine_dim, fine_dim}, std::move(s_vals),
            std::move(s_col_idxs), std::move(s_row_ptrs)));

        auto P = share(as<csr_type>(S->multiply(P0)));
        auto R = share(as<csr_type>(P->conj_transpose()));
        auto AP = local_matrix->multiply(P);
        auto coarse_matrix = share(as<csr_type>(R->multiply(AP)));
        if (mapping) {
            *mapping = nullptr;
        }
        return std::make_tuple(std::static_pointer_cast<LinOp>(P),
                               std::static_pointer_cast<LinOp>(coarse_matrix),
                               std::static_pointer_cast<LinOp>(R));
    }

    // prolong_row_gather is the lightway implementation for prolongation
    auto prolong_row_gather = share(matrix::RowGatherer<IndexType>::create(
        exec, gko::dim<2>{fine_dim, coarse_dim}));
    exec->copy_from(exec, agg_.get_size(), agg_.get_const_data(),
                    prolong_row_gather->get_row_idxs());
    auto restrict_sparsity =
        share(matrix::SparsityCsr<ValueType, IndexType>::create(
            exec, gko::dim<2>{coarse_dim, fine_dim}, fine_dim));
    agg_to_restrict(exec, num_agg, agg_, restrict_sparsity->get_row_ptrs(),
                    restrict_sparsity->get_col_idxs());

    // Construct the coarse matrix
    // TODO: improve it
    auto [coarse_matrix, mapping_matrix] = generate_coarse(
        exec, local_matrix.get(), num_agg, agg_, mapping != nullptr);
    if (mapping) {
        *mapping = mapping_matrix;
    }
    return std::tie(prolong_row_gather, coarse_matrix, restrict_sparsity);
}


#if GINKGO_BUILD_MPI


template <typename ValueType, typename IndexType>
template <typename GlobalIndexType>
array<GlobalIndexType> Pgm<ValueType, IndexType>::communicate_off_diag_agg(
    std::shared_ptr<
        const distributed::Matrix<ValueType, IndexType, GlobalIndexType>>
        matrix,
    std::shared_ptr<distributed::Partition<IndexType, GlobalIndexType>>
        coarse_partition,
    const array<IndexType>& local_agg)
{
    auto exec = matrix->get_executor();
    const auto comm = matrix->get_communicator();
    auto coll_comm = matrix->row_gatherer_->get_collective_communicator();
    auto row_gatherer = matrix->row_gatherer_;

    array<IndexType> send_agg(exec, coll_comm->get_send_size());
    exec->run(pgm::make_gather(send_agg.get_size(), local_agg.get_const_data(),
                               row_gatherer->get_const_send_idxs(),
                               send_agg.get_data()));

    // There is no index map on the coarse level yet, so map the local indices
    // to global indices on the coarse level manually
    array<GlobalIndexType> send_global_agg(exec, send_agg.get_size());
    exec->run(index_map::make_map_to_global(
        to_device_const(coarse_partition.get()),
        device_segmented_array<const GlobalIndexType>{}, comm.rank(), send_agg,
        distributed::index_space::local, send_global_agg));

    return distributed::detail::exchange_with_neighbors(
        exec, comm, coll_comm.get(), send_global_agg);
}


#endif


#if GINKGO_BUILD_MPI


template <typename ValueType, typename IndexType>
std::shared_ptr<const LinOp>
Pgm<ValueType, IndexType>::convert_distributed_fine_op(
    std::shared_ptr<const LinOp> system_matrix) const
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    using fst_mtx = fst_mtx_type<ValueType, IndexType>;
    using snd_mtx = snd_mtx_type<ValueType, IndexType>;
    std::shared_ptr<const LinOp> fine_op;
    auto convert_fine_op = [&](auto matrix) {
        using global_index_type = typename std::decay_t<
            decltype(*matrix)>::result_type::global_index_type;
        auto exec = this->get_executor();
        auto comm =
            as<distributed::DistributedBase>(matrix)->get_communicator();
        auto fine =
            share(distributed::Matrix<ValueType, IndexType, global_index_type>::
                      create(exec, comm, csr_type::create(exec),
                             csr_type::create(exec)));
        matrix->convert_to(fine);
        fine_op = fine;
    };
    auto setup_fine_op = [&](auto matrix) {
        // Only support csr matrix currently.
        auto diag_csr = std::dynamic_pointer_cast<const csr_type>(
            matrix->get_diag_matrix());
        auto off_diag_csr = std::dynamic_pointer_cast<const csr_type>(
            matrix->get_off_diag_matrix());
        // If system matrix is not csr, lives on another executor or needs
        // sorting, generate the csr.
        if (!parameters_.skip_sorting || !diag_csr || !off_diag_csr ||
            as<LinOp>(matrix)->get_executor() != this->get_executor()) {
            using global_index_type =
                typename std::decay_t<decltype(*matrix)>::global_index_type;
            convert_fine_op(
                as<ConvertibleTo<distributed::Matrix<ValueType, IndexType,
                                                     global_index_type>>>(
                    matrix));
        } else {
            // No conversion is required, so the system matrix is directly
            // usable as the fine op.
            fine_op = matrix;
        }
    };

    // setup the fine op using Csr with current ValueType
    // we do not use dispatcher run in the first place because we have the
    // fallback option for that.
    if (auto obj = std::dynamic_pointer_cast<const fst_mtx>(system_matrix)) {
        setup_fine_op(obj);
    } else if (auto obj =
                   std::dynamic_pointer_cast<const snd_mtx>(system_matrix)) {
        setup_fine_op(obj);
    } else {
        // handle other ValueTypes.
        run<ConvertibleTo, fst_mtx, snd_mtx>(system_matrix, convert_fine_op);
    }
    return fine_op;
}


#endif  // GINKGO_BUILD_MPI


template <typename ValueType, typename IndexType>
std::shared_ptr<const matrix::Csr<ValueType, IndexType>>
Pgm<ValueType, IndexType>::convert_local_fine_op(
    std::shared_ptr<const LinOp> system_matrix) const
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    // Only support csr matrix currently.
    auto pgm_op = std::dynamic_pointer_cast<const csr_type>(system_matrix);
    // If system matrix is not csr, lives on another executor or needs
    // sorting, generate the csr.
    // TODO: UniformCoarsening::generate does the same conversion, the two
    // should be deduplicated.
    if (!parameters_.skip_sorting || !pgm_op ||
        pgm_op->get_executor() != this->get_executor()) {
        pgm_op = convert_to_with_sorting<csr_type>(
            this->get_executor(), system_matrix, parameters_.skip_sorting);
    }
    return pgm_op;
}


template <typename ValueType, typename IndexType>
void Pgm<ValueType, IndexType>::generate(reuse_data_type* reuse_data)
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    const bool with_mapping = reuse_data != nullptr;
    std::shared_ptr<const matrix::SparsityCsr<ValueType, IndexType>>
        mapping_local;
    std::shared_ptr<const matrix::SparsityCsr<ValueType, IndexType>>
        mapping_off_diag;
    bool distributed = false;
#if GINKGO_BUILD_MPI
    if (std::dynamic_pointer_cast<const distributed::DistributedBase>(
            system_matrix_)) {
        distributed = true;
        this->set_fine_op(this->convert_distributed_fine_op(system_matrix_));

        auto distributed_setup = [&](auto matrix) {
            using global_index_type =
                typename std::decay_t<decltype(*matrix)>::global_index_type;

            auto exec = gko::as<LinOp>(matrix)->get_executor();
            auto comm = gko::as<distributed::DistributedBase>(matrix)
                            ->get_communicator();
            auto pgm_local_op =
                gko::as<const csr_type>(matrix->get_diag_matrix());
            auto result = this->generate_local(
                pgm_local_op, with_mapping ? &mapping_local : nullptr);

            // create the coarse partition
            // the coarse partition will have only one range per part
            // and only one part per rank.
            // The global indices are ordered block-wise by rank, i.e. rank
            // 0 owns [0, ..., N_1), rank 1 [N_1, ..., N_2), ...
            auto coarse_local_size =
                static_cast<int64>(std::get<1>(result)->get_size()[0]);
            auto coarse_partition = gko::share(
                distributed::build_partition_from_local_size<IndexType,
                                                             global_index_type>(
                    exec, comm, coarse_local_size));

            // get the off-diag aggregates as coarse global indices
            auto off_diag_agg =
                communicate_off_diag_agg(matrix, coarse_partition, agg_);

            // create a coarse index map based on the connection given by
            // the off-diag aggregates
            auto coarse_imap =
                distributed::index_map<IndexType, global_index_type>(
                    exec, coarse_partition, comm.rank(), off_diag_agg);

            // a mapping from the fine off-diag indices to the coarse
            // off-diag indices.
            // off_diag_agg already maps the fine off-diag indices to
            // coarse global indices, so mapping it with the coarse index
            // map results in the coarse off-diag indices.
            auto off_diag_num_agg =
                static_cast<IndexType>(coarse_imap.get_non_local_size());
            auto off_diag_map = coarse_imap.map_to_local(
                off_diag_agg, distributed::index_space::non_local);

            // build csr from row and col map
            // unlike non-distributed version, generate_coarse uses
            // different row and col maps.
            auto off_diag_csr =
                as<const csr_type>(matrix->get_off_diag_matrix());
            auto [result_off_diag_csr, off_diag_mapping] = generate_coarse(
                exec, off_diag_csr.get(),
                static_cast<IndexType>(std::get<1>(result)->get_size()[0]),
                agg_, off_diag_num_agg, off_diag_map, with_mapping);
            mapping_off_diag = off_diag_mapping;

            // setup the generated linop.
            auto coarse = share(
                distributed::Matrix<ValueType, IndexType, global_index_type>::
                    create(exec, comm, std::move(coarse_imap),
                           std::get<1>(result), result_off_diag_csr));
            auto restrict_op = share(
                distributed::Matrix<ValueType, IndexType, global_index_type>::
                    create(exec, comm,
                           dim<2>(coarse->get_size()[0],
                                  gko::as<LinOp>(matrix)->get_size()[0]),
                           std::get<2>(result)));
            auto prolong_op = share(
                distributed::Matrix<ValueType, IndexType, global_index_type>::
                    create(exec, comm,
                           dim<2>(gko::as<LinOp>(matrix)->get_size()[0],
                                  coarse->get_size()[0]),
                           std::get<0>(result)));
            this->set_multigrid_level(prolong_op, coarse, restrict_op);
        };

        // the fine op is using csr with the current ValueType
        run<fst_mtx_type<ValueType, IndexType>,
            snd_mtx_type<ValueType, IndexType>>(this->get_fine_op(),
                                                distributed_setup);
    } else
#endif  // GINKGO_BUILD_MPI
    {
        auto pgm_op = this->convert_local_fine_op(system_matrix_);
        // keep the same precision data in fine_op
        this->set_fine_op(pgm_op);
        auto result = this->generate_local(
            pgm_op, with_mapping ? &mapping_local : nullptr);
        this->set_multigrid_level(std::get<0>(result), std::get<1>(result),
                                  std::get<2>(result));
    }
    // record everything only once the generation succeeded
    if (reuse_data) {
        reuse_data->agg_ = agg_;
        reuse_data->prolong_op_ = this->get_prolong_op();
        reuse_data->restrict_op_ = this->get_restrict_op();
        reuse_data->coarse_op_ = this->get_coarse_op();
        reuse_data->mapping_local_ = std::move(mapping_local);
        reuse_data->mapping_off_diag_ = std::move(mapping_off_diag);
        reuse_data->size_ = system_matrix_->get_size();
        reuse_data->distributed_ = distributed;
        reuse_data->initialized_ = true;
    }
}


template <typename ValueType, typename IndexType>
void Pgm<ValueType, IndexType>::generate_from(const reuse_data_type& reuse_data)
{
    using csr_type = matrix::Csr<ValueType, IndexType>;
    auto exec = this->get_executor();
#if GINKGO_BUILD_MPI
    if (reuse_data.distributed_) {
        auto fine_op = this->convert_distributed_fine_op(system_matrix_);
        // cloning shares the communication setup of the recorded coarse
        // matrix, so no MPI call is needed
        auto coarse = gko::clone(reuse_data.coarse_op_);
        auto distributed_update = [&](auto fine) {
            using global_index_type =
                typename std::decay_t<decltype(*fine)>::global_index_type;
            using dist_mtx_type =
                distributed::Matrix<ValueType, IndexType, global_index_type>;
            auto diag_csr = gko::as<const csr_type>(fine->get_diag_matrix());
            auto off_diag_csr =
                gko::as<const csr_type>(fine->get_off_diag_matrix());
            // All ranks have to agree on whether the update can go ahead.
            // Throwing on some of them only would leave the others hanging in
            // the next collective call.
            // The recorded aggregates and transfer operators belong to the
            // recorded row partition, so the local rows have to match too.
            const auto local_rows = diag_csr->get_size()[0];
            int local_matches = static_cast<int>(
                local_rows == reuse_data.agg_.get_size() &&
                mapping_matches(reuse_data.mapping_local_.get(),
                                diag_csr.get()) &&
                mapping_matches(reuse_data.mapping_off_diag_.get(),
                                off_diag_csr.get()));
            int matches = local_matches;
            fine->get_communicator().all_reduce(
                exec->get_host(), &local_matches, &matches, 1, MPI_MIN);
            if (!matches) {
                throw DimensionMismatch(
                    __FILE__, __LINE__, __func__,
                    "input [local rows x nonzeros]", local_rows,
                    diag_csr->get_num_stored_elements() +
                        off_diag_csr->get_num_stored_elements(),
                    "reuse data [local rows x nonzeros]",
                    reuse_data.agg_.get_size(),
                    mapping_nnz(reuse_data.mapping_local_.get()) +
                        mapping_nnz(reuse_data.mapping_off_diag_.get()),
                    "at least one rank got a matrix with a different number "
                    "of local rows or nonzeros than the reuse data was "
                    "initialized with");
            }
            // the blocks of the distributed matrix are only reachable as
            // const, but the clone was created above and nothing else refers
            // to it, so writing its values is safe
            auto typed_coarse = gko::as<dist_mtx_type>(coarse.get());
            update_coarse_values(
                exec, reuse_data.mapping_local_.get(), diag_csr.get(),
                std::const_pointer_cast<csr_type>(
                    gko::as<csr_type>(typed_coarse->get_diag_matrix()))
                    .get());
            update_coarse_values(
                exec, reuse_data.mapping_off_diag_.get(), off_diag_csr.get(),
                std::const_pointer_cast<csr_type>(
                    gko::as<csr_type>(typed_coarse->get_off_diag_matrix()))
                    .get());
        };
        // the fine op is using csr with the current ValueType
        run<fst_mtx_type<ValueType, IndexType>,
            snd_mtx_type<ValueType, IndexType>>(fine_op, distributed_update);
        this->set_fine_op(fine_op);
        this->set_multigrid_level(reuse_data.prolong_op_,
                                  share(std::move(coarse)),
                                  reuse_data.restrict_op_);
    } else
#endif  // GINKGO_BUILD_MPI
    {
        auto pgm_op = this->convert_local_fine_op(system_matrix_);
        if (reuse_data.mapping_local_) {
            if (!mapping_matches(reuse_data.mapping_local_.get(), pgm_op.get())) {
                throw DimensionMismatch(
                    __FILE__, __LINE__, __func__, "input nonzeros",
                    pgm_op->get_num_stored_elements(), 1, "recorded nonzeros",
                    mapping_nnz(reuse_data.mapping_local_.get()), 1,
                    "the new matrix does not have the same number of nonzeros as "
                    "the reuse data was initialized with");
            }
            auto coarse = gko::clone(gko::as<csr_type>(reuse_data.coarse_op_));
            update_coarse_values(exec, reuse_data.mapping_local_.get(),
                                 pgm_op.get(), coarse.get());
            this->set_fine_op(pgm_op);
            this->set_multigrid_level(reuse_data.prolong_op_,
                                      share(std::move(coarse)),
                                      reuse_data.restrict_op_);
        } else {
            auto prolong_csr = gko::as<csr_type>(reuse_data.prolong_op_);
            auto restrict_csr = gko::as<csr_type>(reuse_data.restrict_op_);
            auto AP = pgm_op->multiply(prolong_csr);
            auto coarse = share(as<csr_type>(restrict_csr->multiply(AP)));
            this->set_fine_op(pgm_op);
            this->set_multigrid_level(reuse_data.prolong_op_, std::move(coarse),
                                      reuse_data.restrict_op_);
        }
    }
    agg_ = reuse_data.agg_;
}


template <typename ValueType, typename IndexType>
void Pgm<ValueType, IndexType>::check_reuse_consistent(
    const Factory* factory, const LinOp* input,
    const reuse_data_type& reuse_data)
{
    if (!reuse_data.initialized_) {
        return;
    }
    // the recorded operators are used and written in place on this factory's
    // executor, so they have to live there
    if (reuse_data.coarse_op_->get_executor() != factory->get_executor()) {
        GKO_INVALID_STATE(
            "generate_reuse needs reuse data recorded on the executor of this "
            "factory");
    }
    GKO_ASSERT_EQUAL_DIMENSIONS(input, reuse_data.size_);
#if GINKGO_BUILD_MPI
    const bool distributed =
        dynamic_cast<const distributed::DistributedBase*>(input) != nullptr;
#else
    const bool distributed = false;
#endif
    if (distributed != reuse_data.distributed_) {
        GKO_INVALID_STATE(
            "generate_reuse needs a distributed matrix exactly if the reuse "
            "data was initialized with one");
    }
}


#define GKO_DECLARE_PGM(ValueType, IndexType) class Pgm<ValueType, IndexType>
GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(GKO_DECLARE_PGM);


}  // namespace multigrid
}  // namespace gko
