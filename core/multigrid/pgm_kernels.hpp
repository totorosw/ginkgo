// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_MULTIGRID_PGM_KERNELS_HPP_
#define GKO_CORE_MULTIGRID_PGM_KERNELS_HPP_


#include <memory>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/matrix/coo.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/matrix/device_views.hpp>
#include <ginkgo/core/matrix/diagonal.hpp>

#include "core/base/kernel_declaration.hpp"


namespace gko {
namespace kernels {
namespace pgm {


#define GKO_DECLARE_PGM_MATCH_EDGE_KERNEL(IndexType)             \
    void match_edge(std::shared_ptr<const DefaultExecutor> exec, \
                    const array<IndexType>& strongest_neighbor,  \
                    array<IndexType>& agg)

#define GKO_DECLARE_PGM_COUNT_UNAGG_KERNEL(IndexType)             \
    void count_unagg(std::shared_ptr<const DefaultExecutor> exec, \
                     const array<IndexType>& agg, IndexType* num_unagg)

#define GKO_DECLARE_PGM_RENUMBER_KERNEL(IndexType)             \
    void renumber(std::shared_ptr<const DefaultExecutor> exec, \
                  array<IndexType>& agg, IndexType* num_agg)

#define GKO_DECLARE_PGM_SORT_AGG_KERNEL(IndexType)                            \
    void sort_agg(std::shared_ptr<const DefaultExecutor> exec, IndexType num, \
                  IndexType* row_idxs, IndexType* col_idxs)

#define GKO_DECLARE_PGM_MAP_ROW_KERNEL(IndexType)                        \
    void map_row(std::shared_ptr<const DefaultExecutor> exec,            \
                 size_type num_fine_row, const IndexType* fine_row_ptrs, \
                 const IndexType* agg, IndexType* row_idxs)

#define GKO_DECLARE_PGM_MAP_COL_KERNEL(IndexType)                            \
    void map_col(std::shared_ptr<const DefaultExecutor> exec, size_type nnz, \
                 const IndexType* fine_col_idxs, const IndexType* agg,       \
                 IndexType* col_idxs)

#define GKO_DECLARE_PGM_COUNT_UNREPEATED_NNZ_KERNEL(IndexType)             \
    void count_unrepeated_nnz(std::shared_ptr<const DefaultExecutor> exec, \
                              size_type nnz, const IndexType* row_idxs,    \
                              const IndexType* col_idxs,                   \
                              size_type* coarse_nnz)

#define GKO_DECLARE_PGM_FIND_STRONGEST_NEIGHBOR(ValueType, IndexType)   \
    void find_strongest_neighbor(                                       \
        std::shared_ptr<const DefaultExecutor> exec,                    \
        matrix::view::csr<const ValueType, const IndexType> weight_mtx, \
        const matrix::Diagonal<ValueType>* diag, array<IndexType>& agg, \
        array<IndexType>& strongest_neighbor)

#define GKO_DECLARE_PGM_ASSIGN_TO_EXIST_AGG(ValueType, IndexType)       \
    void assign_to_exist_agg(                                           \
        std::shared_ptr<const DefaultExecutor> exec,                    \
        matrix::view::csr<const ValueType, const IndexType> weight_mtx, \
        const matrix::Diagonal<ValueType>* diag, array<IndexType>& agg, \
        array<IndexType>& intermediate_agg)

#define GKO_DECLARE_PGM_SORT_ROW_MAJOR_WITH_MAPPING(ValueType, IndexType) \
    void sort_row_major_with_mapping(                                     \
        std::shared_ptr<const DefaultExecutor> exec, size_type nnz,       \
        IndexType* row_idxs, IndexType* col_idxs, ValueType* vals,        \
        IndexType* mapping_cols)

// mapping_rows may be a nullptr, in which case the number of fine nonzeros
// reduced into each coarse nonzero is not written out.
#define GKO_DECLARE_PGM_COMPUTE_COARSE_COO(ValueType, IndexType)         \
    void compute_coarse_coo(                                             \
        std::shared_ptr<const DefaultExecutor> exec, size_type fine_nnz, \
        const IndexType* row_idxs, const IndexType* col_idxs,            \
        const ValueType* vals,                                           \
        matrix::view::coo<ValueType, IndexType> coarse_coo,              \
        IndexType* mapping_rows)

#define GKO_DECLARE_PGM_COUNT_BLOCK_GRAPH_NNZ_KERNEL(IndexType)           \
    void count_block_graph_nnz(                                           \
        std::shared_ptr<const DefaultExecutor> exec, size_type num_nodes, \
        unsigned block_size, const IndexType* fine_row_ptrs,              \
        const IndexType* fine_col_idxs, IndexType* node_row_ptrs)

#define GKO_DECLARE_PGM_FILL_BLOCK_GRAPH_KERNEL(ValueType, IndexType)      \
    void fill_block_graph(                                                 \
        std::shared_ptr<const DefaultExecutor> exec, size_type num_nodes,  \
        unsigned block_size,                                               \
        matrix::view::csr<const ValueType, const IndexType> fine_csr,      \
        const IndexType* node_row_ptrs, IndexType* node_col_idxs,          \
        remove_complex<ValueType>* node_vals)

#define GKO_DECLARE_PGM_LIFT_BLOCK_AGG_KERNEL(IndexType)                   \
    void lift_block_agg(std::shared_ptr<const DefaultExecutor> exec,       \
                        size_type num_nodes, unsigned block_size,          \
                        const IndexType* node_agg, IndexType* scalar_agg)

#define GKO_DECLARE_PGM_BUILD_TENTATIVE_PROLONGATION_KERNEL(ValueType,       \
                                                            IndexType)       \
    void build_tentative_prolongation(                                       \
        std::shared_ptr<const DefaultExecutor> exec, size_type num_rows,     \
        const IndexType* agg, IndexType* row_ptrs, IndexType* col_idxs,      \
        ValueType* vals)

#define GKO_DECLARE_PGM_COUNT_JACOBI_SMOOTHER_NNZ_KERNEL(ValueType,           \
                                                         IndexType)           \
    void count_jacobi_smoother_nnz(                                           \
        std::shared_ptr<const DefaultExecutor> exec,                          \
        remove_complex<ValueType> drop_tol,                                   \
        matrix::view::csr<const ValueType, const IndexType> fine_csr,         \
        const ValueType* diag, IndexType* s_row_ptrs)

#define GKO_DECLARE_PGM_FILL_JACOBI_SMOOTHER_KERNEL(ValueType, IndexType) \
    void fill_jacobi_smoother(                                            \
        std::shared_ptr<const DefaultExecutor> exec, ValueType omega,     \
        remove_complex<ValueType> drop_tol, unsigned block_size,          \
        matrix::view::csr<const ValueType, const IndexType> fine_csr,     \
        const ValueType* diag, const IndexType* s_row_ptrs,               \
        IndexType* s_col_idxs, ValueType* s_vals)

#define GKO_DECLARE_PGM_FILL_POWER_INIT_KERNEL(ValueType) \
    void fill_power_init(std::shared_ptr<const DefaultExecutor> exec, \
                         size_type num_rows, ValueType* vals)

#define GKO_DECLARE_PGM_INV_DIAG_SCALE_KERNEL(ValueType) \
    void inv_diag_scale(std::shared_ptr<const DefaultExecutor> exec, \
                        size_type num_rows, const ValueType* diag, \
                        ValueType* vals)

#define GKO_DECLARE_ALL_AS_TEMPLATES                                         \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_MATCH_EDGE_KERNEL(IndexType);                            \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_COUNT_UNAGG_KERNEL(IndexType);                           \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_RENUMBER_KERNEL(IndexType);                              \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_SORT_AGG_KERNEL(IndexType);                              \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_MAP_ROW_KERNEL(IndexType);                               \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_MAP_COL_KERNEL(IndexType);                               \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_COUNT_UNREPEATED_NNZ_KERNEL(IndexType);                  \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_FIND_STRONGEST_NEIGHBOR(ValueType, IndexType);           \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_ASSIGN_TO_EXIST_AGG(ValueType, IndexType);               \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_SORT_ROW_MAJOR_WITH_MAPPING(ValueType, IndexType);       \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_COMPUTE_COARSE_COO(ValueType, IndexType);                \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_COUNT_BLOCK_GRAPH_NNZ_KERNEL(IndexType);                 \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_FILL_BLOCK_GRAPH_KERNEL(ValueType, IndexType);           \
    template <typename IndexType>                                            \
    GKO_DECLARE_PGM_LIFT_BLOCK_AGG_KERNEL(IndexType);                        \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_BUILD_TENTATIVE_PROLONGATION_KERNEL(ValueType,           \
                                                        IndexType);          \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_COUNT_JACOBI_SMOOTHER_NNZ_KERNEL(ValueType, IndexType);  \
    template <typename ValueType, typename IndexType>                        \
    GKO_DECLARE_PGM_FILL_JACOBI_SMOOTHER_KERNEL(ValueType, IndexType);       \
    template <typename ValueType>                                            \
    GKO_DECLARE_PGM_FILL_POWER_INIT_KERNEL(ValueType);                       \
    template <typename ValueType>                                            \
    GKO_DECLARE_PGM_INV_DIAG_SCALE_KERNEL(ValueType)


}  // namespace pgm


GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES(pgm, GKO_DECLARE_ALL_AS_TEMPLATES);


#undef GKO_DECLARE_ALL_AS_TEMPLATES


}  // namespace kernels
}  // namespace gko


#endif  // GKO_CORE_MULTIGRID_PGM_KERNELS_HPP_
