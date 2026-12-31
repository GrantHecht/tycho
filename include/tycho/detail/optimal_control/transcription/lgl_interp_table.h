// =============================================================================
// Originally from ASSET (AlabamaASRL/asset_asrl)
// Copyright 2020-present The University of Alabama-Astrodynamics and Space
//   Research Lab. Licensed under the Apache License, Version 2.0
// License: notices/asset-apache2.txt.
// Source: https://github.com/AlabamaASRL/asset_asrl
// Original Developer: James B. Pezent
//
// Modifications in Tycho (Copyright 2026-present Grant R. Hecht,
//   Apache 2.0 — see LICENSE.txt):
//   - Namespace renamed: asset -> tycho (with sub-namespaces tycho::vf, tycho::oc, etc.)
//   - Python binding methods moved to src/bindings/ (nanobind)
// =============================================================================

#pragma once

#include "tycho/detail/optimal_control/core/optimal_control_flags.h"
#include "tycho/detail/optimal_control/transcription/lgl_coeffs.h"
#include "tycho/detail/vf/derivatives/fd_deriv_arbitrary.h"
#include "tycho/vector_functions.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/Sparse>

#include "tycho/detail/hven_namespaces.h"
#include "tycho/detail/typedefs/eigen_types.h"
#include "tycho/detail/utils/flat_map.h"
#include "tycho/detail/utils/function_return_type.h"
#include "tycho/detail/utils/get_core_count.h"
#include "tycho/detail/utils/math_functions.h"
#include "tycho/detail/utils/sizing_helpers.h"
#include "tycho/detail/utils/std_extensions.h"
#include "tycho/detail/utils/thread_pool.h"
#include "tycho/detail/utils/type_name.h"
#include "tycho/detail/utils/type_storage.h"

namespace tycho::oc {

using vf::FDDerivArbitrary;
using vf::GenericFunction;

/// @brief Upper bound on the number of rows of @c x_weights_/@c dx_weights_
/// (interpolation-polynomial degree + 1) across every @c TranscriptionModes
/// value @ref LGLInterpTable::set_method() can produce.
///
/// @c set_method()'s exhaustive switch (@c src/optimal_control/lgl_interp_table.cpp)
/// only ever populates @c x_weights_ with @c LGLCoeffs<CS>::Order @c + @c 1
/// rows for @c CS in @c {2,3,4} (LGL3/LGL5/LGL7); LGL7 (@c CS=4, @c Order=7) is
/// the highest-order case today, so this is tied directly to
/// @c LGLCoeffs<4>::Order rather than duplicated as a bare literal.
/// @ref LGLInterpTable::interp_block_gen, @ref LGLInterpTable::interp_block_deriv_gen, and
/// @ref LGLInterpTable::interp_block_deriv2_gen size their
/// @c MaxVector<Scalar,kMaxLGLWeightRows> stack buffers to this bound
/// (fixed-max-size, no heap fallback -- see the invariant comment at each
/// call site). Any future higher-order LGL specialization added to
/// @ref LGLCoeffs and wired into @c set_method() MUST bump this bound in
/// lockstep, or those buffers silently overflow their stack storage
/// (an `eigen_assert` in Debug; UB under `NDEBUG`).
inline constexpr int kMaxLGLWeightRows = static_cast<int>(LGLCoeffs<4>::Order) + 1;
static_assert(kMaxLGLWeightRows == 8,
             "kMaxLGLWeightRows no longer matches LGL7's (LGLCoeffs<4>) coefficient table -- "
             "update every MaxVector<Scalar, kMaxLGLWeightRows> call site in "
             "interp_block_gen/interp_block_deriv_gen/interp_block_deriv2_gen if this is "
             "an intentional bound change");

/// @ingroup optimal_control
/// @brief Piecewise polynomial interpolation table over a discretized trajectory.
///
/// Stores a trajectory as per-block LGL (or trapezoidal) polynomial segments and
/// provides time-continuous interpolation of the state, control, and their first
/// and second derivatives, plus mesh-error estimation and node-redistribution
/// helpers. Backs @ref InterpFunction and the phase's trajectory queries.
struct LGLInterpTable {
    using VectorFunctionalX =
        GenericFunction<-1, -1>; ///< @brief Type-erased vector function (the ODE).

    Eigen::MatrixXd xtu_data_;  ///< Per-node state/time/control data (columns are nodes).
    Eigen::MatrixXd xdot_data_; ///< Per-node state-derivative data.
    /// @brief Per-block state-derivative columns of the interpolation.
    ///
    /// Holds @c block_size_ columns per block, one block after the other: columns 0 to
    /// @c block_size_ - 2 of block @c b are columns @c (block_size_ - 1) * b and following
    /// of @c xdot_data_, and the last column is the derivative at the block's last node
    /// evaluated with the block's own control. Only filled when
    /// @c blocked_controls_ && @c has_ode_ && @c u_vars_ > 0; otherwise empty and the
    /// evaluation uses @c xdot_data_ directly.
    Eigen::MatrixXd block_xdot_data_;

    int x_vars_ = 0;   ///< Number of state variables.
    int u_vars_ = 0;   ///< Number of control variables.
    int xtu_vars_ = 0; ///< Total state + time + control variables per node.
    int axis_ = 0;     ///< Index of the time axis within a node vector.

    double delta_t_ = 0.0; ///< Time span of one block (even data), otherwise 0.
    double total_t_ = 0.0; ///< Total time span of the trajectory.
    double t0_ = 0;        ///< Initial time.
    double tf_ = 0;        ///< Final time.
    /// Fraction of the block width within which a local time counts as the block end.
    static constexpr double kBlockEndTol = 1.0e-9;

    TranscriptionModes method_ = TranscriptionModes::LGL3; ///< Interpolation/transcription scheme.
    bool blocked_controls_ = false; ///< Whether each block holds the control of its first node.
    bool has_ode_ = false; ///< Whether an ODE is available for derivatives.
    double order_ = 3.0;   ///< Polynomial order of the interpolant.
    double error_weight_;  ///< Error-estimate weighting coefficient.

    int block_size_ = 0; ///< Number of nodes per interpolation block.
    int num_blocks_ = 0; ///< Number of interpolation blocks.
    int num_states_ = 0; ///< Total number of stored nodes.
    /// @brief Cache of the last block hit (search hint).
    ///
    /// Written by @ref find_block, a `const` member function that may be invoked
    /// concurrently from multiple threads evaluating this table (e.g. multi-threaded
    /// Jacobian evaluation of an @ref InterpFunction composed over this table).
    /// `std::atomic` with relaxed ordering: it is only a search-direction hint, so a
    /// stale value read by one thread while another updates it costs at most a few
    /// extra `check_ith_block` probes, never incorrect results.
    mutable std::atomic<int> last_block_accessed_{0};

    bool periodic_ = false;  ///< Whether the trajectory is treated as periodic.
    bool even_data_ = false; ///< Whether nodes are evenly spaced in time.

    Eigen::VectorXd t_spacing_;  ///< Normalized within-block node spacing.
    Eigen::MatrixXd x_weights_;  ///< Polynomial weights for the state interpolant.
    Eigen::MatrixXd dx_weights_; ///< Polynomial weights for the state-derivative interpolant.
    Eigen::MatrixXd u_weights_;  ///< Polynomial weights for the control interpolant.
    VectorFunctionalX ode_;      ///< The ODE used to compute node derivatives.

  private:
    /// @internal
    /// @brief Starts a load, and marks the table empty unless the load reaches its end.
    ///
    /// The periodic flag and the block width belong to the old data, so every load clears them.
    /// @endinternal
    struct LoadGuard {
        LGLInterpTable *table_;
        bool committed_ = false;

        explicit LoadGuard(LGLInterpTable &table) : table_(&table) {
            this->table_->periodic_ = false;
            this->table_->delta_t_ = 0.0;
            this->table_->block_xdot_data_.resize(0, 0);
        }
        ~LoadGuard() {
            if (!this->committed_) {
                this->table_->num_states_ = 0;
                this->table_->num_blocks_ = 0;
                this->table_->t0_ = 0.0;
                this->table_->tf_ = 0.0;
                this->table_->total_t_ = 0.0;
                this->table_->delta_t_ = 0.0;
                this->table_->block_xdot_data_.resize(0, 0);
            }
        }
        LoadGuard(const LoadGuard &) = delete;
        LoadGuard &operator=(const LoadGuard &) = delete;
        void commit() { this->committed_ = true; }
    };

  public:
    /// @internal
    /// @brief Throw unless trajectory data has been loaded.
    /// @throws std::invalid_argument if the table holds no nodes.
    /// @endinternal
    void check_not_empty() const {
        if (this->num_states_ == 0) {
            throw std::invalid_argument(
                "LGLInterpTable: table is empty; load trajectory data first.");
        }
    }
    /// @internal
    /// @brief Validate every node vector has the expected length.
    /// @tparam VecType  Node-vector type.
    /// @param nodes     Node vectors.
    /// @param expected  Expected length.
    /// @throws std::invalid_argument naming the first row whose length differs.
    /// @endinternal
    template <class VecType>
    static void check_node_lengths(const std::vector<VecType> &nodes, Eigen::Index expected) {
        for (Eigen::Index i = 0; i < static_cast<Eigen::Index>(nodes.size()); i++) {
            if (nodes[i].size() != expected) {
                throw std::invalid_argument(
                    fmt::format("LGLInterpTable: row {0} has length {1}, expected {2}.", i,
                                nodes[i].size(), expected));
            }
        }
    }
    /// @brief Construct an empty table bound to an ODE and transcription mode.
    /// @param od  The ODE used to compute node derivatives.
    /// @param xv  Number of state variables.
    /// @param uv  Number of control variables.
    /// @param m   Transcription mode.
    LGLInterpTable(VectorFunctionalX od, int xv, int uv, TranscriptionModes m) {
        this->x_vars_ = xv;
        this->u_vars_ = uv;
        this->axis_ = xv;
        this->xtu_vars_ = xv + uv + 1;
        this->ode_ = od;
        this->has_ode_ = true;
        this->set_method(m);
    }
    /// @brief Construct from an ODE, dimensions, mode, and trajectory data.
    /// @param od      The ODE used to compute node derivatives.
    /// @param xv      Number of state variables.
    /// @param uv      Number of control variables.
    /// @param m       Transcription mode.
    /// @param xtudat  Trajectory node data (one packed state per node).
    /// @param dnum    Number of defect intervals to resample to.
    LGLInterpTable(VectorFunctionalX od, int xv, int uv, TranscriptionModes m,
                   const std::vector<Eigen::VectorXd> &xtudat, int dnum) {
        this->x_vars_ = xv;
        this->u_vars_ = uv;
        this->axis_ = xv;
        this->xtu_vars_ = xv + uv + 1;
        this->ode_ = od;
        this->has_ode_ = true;
        this->set_method(m);
        this->load_uneven_data(dnum, xtudat);
    }

    /// @brief Construct from an ODE, dimensions (with params), mode name, and data.
    /// @param od      The ODE used to compute node derivatives.
    /// @param xv      Number of state variables.
    /// @param uv      Number of control variables.
    /// @param pv      Number of parameter variables (folded into controls).
    /// @param m       Transcription-mode name.
    /// @param xtudat  Trajectory node data.
    /// @param dnum    Number of defect intervals to resample to.
    LGLInterpTable(VectorFunctionalX od, int xv, int uv, int pv, std::string m,
                   const std::vector<Eigen::VectorXd> &xtudat, int dnum) {
        this->x_vars_ = xv;
        this->u_vars_ = uv + pv;
        this->axis_ = xv;
        this->xtu_vars_ = xv + uv + 1 + pv;
        this->ode_ = od;
        this->has_ode_ = true;
        this->set_method(strto_TranscriptionMode(m));
        this->load_uneven_data(dnum, xtudat);
    }
    /// @brief Construct with params and default LGL3 mode, resampling the whole trajectory.
    /// @param od      The ODE used to compute node derivatives.
    /// @param xv      Number of state variables.
    /// @param uv      Number of control variables.
    /// @param pv      Number of parameter variables.
    /// @param xtudat  Trajectory node data.
    LGLInterpTable(VectorFunctionalX od, int xv, int uv, int pv,
                   const std::vector<Eigen::VectorXd> &xtudat)
        : LGLInterpTable(od, xv, uv, pv, "LGL3", xtudat, xtudat.size() - 1) {}
    /// @brief Construct with default LGL3 mode, resampling the whole trajectory.
    /// @param od      The ODE used to compute node derivatives.
    /// @param xv      Number of state variables.
    /// @param uv      Number of control variables.
    /// @param xtudat  Trajectory node data.
    LGLInterpTable(VectorFunctionalX od, int xv, int uv, const std::vector<Eigen::VectorXd> &xtudat)
        : LGLInterpTable(od, xv, uv, 0, "LGL3", xtudat, xtudat.size() - 1) {}

    /// @brief Construct from an ODE, dimensions, mode name, and data.
    /// @param od      The ODE used to compute node derivatives.
    /// @param xv      Number of state variables.
    /// @param uv      Number of control variables.
    /// @param m       Transcription-mode name.
    /// @param xtudat  Trajectory node data.
    /// @param dnum    Number of defect intervals to resample to.
    LGLInterpTable(VectorFunctionalX od, int xv, int uv, std::string m,
                   const std::vector<Eigen::VectorXd> &xtudat, int dnum)
        : LGLInterpTable(od, xv, uv, 0, m, xtudat, dnum) {}

    /// @brief Construct without an ODE, deriving node derivatives by finite difference.
    /// @param xv      Number of state variables.
    /// @param uv      Number of control variables.
    /// @param m       Transcription mode.
    /// @param xtudat  Trajectory node data.
    /// @param dnum    Number of defect intervals to resample to.
    LGLInterpTable(int xv, int uv, TranscriptionModes m, const std::vector<Eigen::VectorXd> &xtudat,
                   int dnum) {
        this->x_vars_ = xv;
        this->u_vars_ = uv;
        this->axis_ = xv;
        this->xtu_vars_ = xv + uv + 1;
        this->set_method(m);
        this->load_uneven_data(dnum, xtudat);
    }

    /// @brief Construct a state-only table (no controls, FD derivatives).
    /// @param xv      Number of state variables.
    /// @param xtudat  Trajectory node data.
    /// @param dnum    Number of defect intervals to resample to.
    LGLInterpTable(int xv, const std::vector<Eigen::VectorXd> &xtudat, int dnum) {
        this->x_vars_ = xv;
        this->u_vars_ = 0;
        this->axis_ = xv;
        this->xtu_vars_ = xv + 0 + 1;
        this->set_method(TranscriptionModes::LGL3);
        this->load_uneven_data(dnum, xtudat);
    }
    /// @brief Construct a state-only table inferring dimensions from the data.
    /// @param xtudat  Trajectory node data (last entry of each is time).
    LGLInterpTable(const std::vector<Eigen::VectorXd> &xtudat) {
        if (xtudat.empty()) {
            throw std::invalid_argument(
                "LGLInterpTable: input trajectory node data is empty; cannot infer dimensions.");
        }
        check_node_lengths(xtudat, xtudat[0].size());
        this->x_vars_ = xtudat[0].size() - 1;
        this->u_vars_ = 0;
        this->axis_ = xtudat[0].size() - 1;
        this->xtu_vars_ = xtudat[0].size();
        this->set_method(TranscriptionModes::LGL3);
        this->load_uneven_data(xtudat.size() - 1, xtudat);
    }
    /// @brief Construct an empty table with the given dimensions and mode.
    /// @param xv  Number of state variables.
    /// @param uv  Number of control variables.
    /// @param m   Transcription mode.
    LGLInterpTable(int xv, int uv, TranscriptionModes m) {
        this->x_vars_ = xv;
        this->u_vars_ = uv;
        this->axis_ = xv;
        this->xtu_vars_ = xv + uv + 1;
        this->set_method(m);
    }
    /// @brief Default constructor; produces an empty, unconfigured table.
    LGLInterpTable() {}

    /// @brief Copy constructor.
    ///
    /// `last_block_accessed_` is a `std::atomic` search-hint cache (see its
    /// declaration), not part of the table's logical value, so it is deliberately
    /// NOT read from @p other -- doing so would race against concurrent
    /// interpolation calls on @p other. The copy simply starts with a fresh hint
    /// of 0; correctness is unaffected (see the member's doc comment), only the
    /// first post-copy `find_block` search may cost a few extra probes.
    ///
    /// `ode_` is copied only when @p other actually holds one (`has_ode_`):
    /// GenericFunction's copy *constructor* throws "Attempting to copy null
    /// function" on an empty (default-constructed) source, so an unconditional
    /// init-list `ode_(other.ode_)` would make every loaded-but-ODE-less table
    /// (a perfectly valid state -- the FD-derivative constructors never set an
    /// ODE) uncopyable. Copy *assignment* shares ownership without an empty
    /// check, so the body-assign below is safe. The `has_ode_` gate is sound
    /// because only this class's own constructors ever assign `ode_`, and each
    /// sets `has_ode_ = true` in the same statement sequence.
    LGLInterpTable(const LGLInterpTable &other)
        : xtu_data_(other.xtu_data_), xdot_data_(other.xdot_data_),
          block_xdot_data_(other.block_xdot_data_), x_vars_(other.x_vars_), u_vars_(other.u_vars_),
          xtu_vars_(other.xtu_vars_), axis_(other.axis_), delta_t_(other.delta_t_),
          total_t_(other.total_t_), t0_(other.t0_), tf_(other.tf_), method_(other.method_),
          blocked_controls_(other.blocked_controls_), has_ode_(other.has_ode_),
          order_(other.order_), error_weight_(other.error_weight_), block_size_(other.block_size_),
          num_blocks_(other.num_blocks_), num_states_(other.num_states_), last_block_accessed_(0),
          periodic_(other.periodic_), even_data_(other.even_data_), t_spacing_(other.t_spacing_),
          x_weights_(other.x_weights_), dx_weights_(other.dx_weights_),
          u_weights_(other.u_weights_) {
        if (other.has_ode_) {
            this->ode_ = other.ode_;
        }
    }

    /// @brief Copy assignment operator.
    ///
    /// See the copy constructor: `last_block_accessed_` resets to 0 rather than
    /// copying @p other's (possibly concurrently-updated) hint. Unlike the copy
    /// constructor, `ode_` is assigned unconditionally: GenericFunction's copy
    /// *assignment* (unlike its copy constructor) has no empty-source check, so
    /// this works for ODE-less tables too and correctly clears the target's ODE
    /// when @p other has none.
    LGLInterpTable &operator=(const LGLInterpTable &other) {
        if (this == &other) {
            return *this;
        }
        xtu_data_ = other.xtu_data_;
        xdot_data_ = other.xdot_data_;
        block_xdot_data_ = other.block_xdot_data_;
        x_vars_ = other.x_vars_;
        u_vars_ = other.u_vars_;
        xtu_vars_ = other.xtu_vars_;
        axis_ = other.axis_;
        delta_t_ = other.delta_t_;
        total_t_ = other.total_t_;
        t0_ = other.t0_;
        tf_ = other.tf_;
        method_ = other.method_;
        blocked_controls_ = other.blocked_controls_;
        has_ode_ = other.has_ode_;
        order_ = other.order_;
        error_weight_ = other.error_weight_;
        block_size_ = other.block_size_;
        num_blocks_ = other.num_blocks_;
        num_states_ = other.num_states_;
        last_block_accessed_.store(0, std::memory_order_relaxed);
        periodic_ = other.periodic_;
        even_data_ = other.even_data_;
        t_spacing_ = other.t_spacing_;
        x_weights_ = other.x_weights_;
        dx_weights_ = other.dx_weights_;
        u_weights_ = other.u_weights_;
        ode_ = other.ode_;
        return *this;
    }

    /// @internal
    /// @brief Compute the per-block derivative columns for given node and derivative data.
    ///
    /// Returns an empty matrix unless @c blocked_controls_ && @c has_ode_ && @c u_vars_ > 0.
    /// @param xtu_data   Per-node state/time/control data.
    /// @param xdot_data  Per-node state-derivative data.
    /// @return Per-block state-derivative columns.
    /// @endinternal
    Eigen::MatrixXd compute_block_xdot_data(const Eigen::MatrixXd &xtu_data,
                                            const Eigen::MatrixXd &xdot_data) const {
        if (!(this->blocked_controls_ && this->has_ode_ && this->u_vars_ > 0) ||
            this->num_states_ == 0 || this->num_blocks_ <= 0) {
            return Eigen::MatrixXd();
        }
        Eigen::MatrixXd block_xdot(this->x_vars_, this->block_size_ * this->num_blocks_);
        Eigen::VectorXd node(this->xtu_vars_);
        Eigen::VectorXd temp(this->x_vars_);
        for (int b = 0; b < this->num_blocks_; b++) {
            const int start = (this->block_size_ - 1) * b;
            const int last = start + this->block_size_ - 1;
            block_xdot.middleCols(this->block_size_ * b, this->block_size_ - 1) =
                xdot_data.middleCols(start, this->block_size_ - 1);
            node = xtu_data.col(last);
            node.tail(this->u_vars_) = xtu_data.col(start).tail(this->u_vars_);
            temp.setZero();
            this->ode_.compute(node, temp);
            block_xdot.col(this->block_size_ * b + this->block_size_ - 1) = temp;
        }
        return block_xdot;
    }
    /// @internal
    /// @brief Recompute the per-block derivative columns from the loaded nodes and derivatives.
    ///
    /// Empties the matrix unless @c blocked_controls_ && @c has_ode_ && @c u_vars_ > 0.
    /// @endinternal
    void update_block_xdot_data() {
        this->block_xdot_data_ = this->compute_block_xdot_data(this->xtu_data_, this->xdot_data_);
    }
    /// @brief Set whether controls are block-constant.
    ///
    /// Clears the stored per-block derivative columns; the next load fills them when
    /// @c blocked_controls_ && @c has_ode_ && @c u_vars_ > 0.
    /// @param blocked  Whether each block holds the control of its first node.
    void set_blocked_controls(bool blocked) {
        this->blocked_controls_ = blocked;
        this->block_xdot_data_.resize(0, 0);
    }
    /// @internal
    /// @brief Whether stored per-block derivative columns are used for evaluation.
    /// @return True when @c block_xdot_data_ holds @c block_size_ columns per block.
    /// @endinternal
    bool has_block_xdot_data() const {
        return this->blocked_controls_ && this->num_blocks_ > 0 && this->block_size_ > 0 &&
               this->block_xdot_data_.cols() == this->block_size_ * this->num_blocks_;
    }
    /// @brief Return a non-owning shared pointer aliasing this table.
    ///
    /// The returned pointer shares no ownership (use_count() == 0) and never
    /// deletes the table. It must not outlive the table it aliases.
    /// @return Non-owning shared pointer aliasing this table.
    std::shared_ptr<LGLInterpTable> get_table_ptr() {
        return std::shared_ptr<LGLInterpTable>(std::shared_ptr<LGLInterpTable>(), this);
    }
    /// @brief Set the interpolation method and load the corresponding polynomial weights.
    /// @param m  Transcription mode.
    void set_method(TranscriptionModes m);

    /// @internal
    /// @brief Validate that input node times are strictly monotonic and non-duplicated.
    /// @tparam VecType  The node-vector type.
    /// @param xtudat  Trajectory node data.
    /// @throws std::invalid_argument if @p xtudat is empty, or on duplicate or non-monotonic
    ///         times.
    /// @endinternal
    template <class VecType> void check_input(const std::vector<VecType> &xtudat) const {
        if (xtudat.empty()) {
            throw std::invalid_argument("LGLInterpTable: input trajectory node data is empty.");
        }
        check_node_lengths(xtudat, this->xtu_vars_);

        double t0 = xtudat.front()[this->axis_];
        double tf = xtudat.back()[this->axis_];

        for (int i = 0; i < xtudat.size() - 1; i++) {
            double ti = xtudat[i][this->axis_];
            double tip1 = xtudat[i + 1][this->axis_];
            if (tip1 == ti) {
                throw std::invalid_argument(
                    fmt::format("Duplicate time coordinates in LGLInterpTable."));
            }

            if (((tip1 < ti) && tf > t0) || (((tip1 > ti) && tf < t0))) {
                throw std::invalid_argument(
                    fmt::format("Non monotonic time coordinates in LGLInterpTable."));
            }
        }
    }

    /// @internal
    /// @brief Validate that @p num_states nodes fill at least one block of `block_size_` and
    ///        divide evenly into blocks.
    /// @param num_states  Number of stored nodes.
    /// @throws std::invalid_argument if @p num_states is less than `block_size_`, or if
    ///         @p num_states - 1 is not evenly divisible by `block_size_ - 1`.
    /// @endinternal
    void check_num_states(Eigen::Index num_states) const {
        if (num_states < this->block_size_ || (num_states - 1) % (this->block_size_ - 1) != 0) {
            throw std::invalid_argument(
                fmt::format("LGLInterpTable: node count {} is incompatible with block size {} "
                            "(node count must be at least the block size, and node count - 1 "
                            "must be evenly divisible by block size - 1).",
                            num_states, this->block_size_));
        }
    }
    /// @internal
    /// @brief Validate the arguments of a loader that resamples its input.
    /// @param loader     Name of the loader, for the message.
    /// @param dnum       Number of defect intervals to resample to.
    /// @param num_nodes  Number of input nodes.
    /// @throws std::invalid_argument if @p num_nodes < 2 or @p dnum < 1.
    /// @endinternal
    static void check_resample_args(const char *loader, int dnum, Eigen::Index num_nodes) {
        if (num_nodes < 2) {
            throw std::invalid_argument(
                fmt::format("LGLInterpTable::{}: xtudat must have at least 2 nodes, got {}.",
                            loader, num_nodes));
        }
        if (dnum < 1) {
            throw std::invalid_argument(
                fmt::format("LGLInterpTable::{}: dnum must be at least 1, got {}.", loader, dnum));
        }
    }
    /// @internal
    /// @brief Compute `num_blocks_` from `num_states_` and `block_size_`, validating that the
    ///        node count evenly divides into blocks.
    ///
    /// A block spans `block_size_` nodes sharing `block_size_ - 1` interior edges, so
    /// `num_states_ - 1` must be an exact multiple of `block_size_ - 1`; otherwise the trailing
    /// nodes beyond the last complete block would be silently dropped from all block-indexed
    /// queries (interpolation, defect indexing, etc.) via integer-division truncation.
    /// @throws std::invalid_argument if `num_states_` is less than `block_size_`, or if
    ///         `num_states_ - 1` is not evenly divisible by `block_size_ - 1`.
    /// @endinternal
    void compute_num_blocks() {
        this->check_num_states(this->num_states_);
        this->num_blocks_ = (this->num_states_ - 1) / (this->block_size_ - 1);
    }

    /// @brief Mark the trajectory periodic and snap the last node to the first state.
    ///
    /// Holds for the data in the table: the next load clears the periodic flag.
    void make_periodic() {
        this->check_not_empty();

        const Eigen::Index last = xtu_data_.cols() - 1;
        Eigen::VectorXd x0 = xtu_data_.col(0);
        Eigen::VectorXd xd0 = xdot_data_.col(0);
        Eigen::VectorXd xf = xtu_data_.col(last);

        double diff = (x0.head(this->x_vars_) - xf.head(this->x_vars_)).cwiseAbs().maxCoeff();

        if (diff > 1.0e-8) {
            std::cout << "Warning: Calling make_periodic on non-periodic_ table data" << std::endl;
        }
        Eigen::MatrixXd new_xtu = this->xtu_data_;
        Eigen::MatrixXd new_xdot = this->xdot_data_;
        new_xtu.col(last).head(this->x_vars_) = x0.head(this->x_vars_);
        new_xdot.col(last).head(this->x_vars_) = xd0.head(this->x_vars_);
        // Evaluate the ODE before committing, so a throw leaves the table unchanged.
        Eigen::MatrixXd new_block_xdot = this->compute_block_xdot_data(new_xtu, new_xdot);
        this->xtu_data_ = std::move(new_xtu);
        this->xdot_data_ = std::move(new_xdot);
        this->block_xdot_data_ = std::move(new_block_xdot);
        this->periodic_ = true;
    }
    /// @internal
    /// @brief Load evenly-time-spaced node data, computing derivatives from the ODE or FD.
    /// @param xtudat  Trajectory node data (evenly spaced).
    /// @throws std::invalid_argument if @p xtudat is empty, has mismatched node dimension, has
    ///         duplicate/non-monotonic times, or has a node count incompatible with the block
    ///         size.
    /// @endinternal
    void load_even_data(const std::vector<Eigen::VectorXd> &xtudat) {
        if (xtudat.empty()) {
            throw std::invalid_argument(
                "LGLInterpTable::load_even_data: input trajectory node data is empty.");
        }
        check_node_lengths(xtudat, this->xtu_vars_);
        check_input(xtudat);
        this->check_num_states(xtudat.size());
        LoadGuard guard(*this);
        this->xtu_data_.resize(this->xtu_vars_, xtudat.size());
        this->xdot_data_.resize(this->x_vars_, xtudat.size());
        this->t0_ = xtudat[0][axis_];
        this->tf_ = xtudat.back()[axis_];
        this->total_t_ = xtudat.back()[axis_] - xtudat[0][axis_];
        this->num_states_ = xtudat.size();
        this->compute_num_blocks();
        this->delta_t_ = this->total_t_ / double(this->num_blocks_);
        this->even_data_ = true;
        this->last_block_accessed_ = 0;
        Eigen::VectorXd temp(this->x_vars_);

        for (int i = 0; i < this->num_states_; i++) {
            this->xtu_data_.col(i) = xtudat[i];
            if (this->has_ode_) {
                temp.setZero();
                this->ode_.compute(xtudat[i], temp);
                this->xdot_data_.col(i) = temp;
            }
        }

        if (!this->has_ode_) {
            FDDerivArbitrary<Eigen::VectorXd> dterp;
            dterp.set_axis(this->axis_);
            dterp.set_data(xtudat);
            std::vector<Eigen::VectorXd> datatmp;
            if (xtudat.size() > 8) {
                datatmp = dterp.deriv<Eigen::VectorXd>(1, 4);
            } else {
                datatmp = dterp.deriv<Eigen::VectorXd>(1, 1);
            }

            for (int i = 0; i < this->num_states_; i++) {
                this->xdot_data_.col(i) = datatmp[i].head(this->x_vars_);
            }
        }
        this->update_block_xdot_data();
        guard.commit();
    }

    /// @internal
    /// @brief Load evenly-spaced node data together with supplied derivatives.
    /// @param xtudat   Trajectory node data (evenly spaced).
    /// @param xdotdat  Per-node state derivatives.
    /// @throws std::invalid_argument if @p xtudat is empty, has mismatched node dimension, has
    ///         duplicate/non-monotonic times, or has a node count incompatible with the block
    ///         size.
    /// @endinternal
    void load_even_data2(const std::vector<Eigen::VectorXd> &xtudat,
                         const std::vector<Eigen::VectorXd> &xdotdat) {
        if (xtudat.empty()) {
            throw std::invalid_argument(
                "LGLInterpTable::load_even_data2: input trajectory node data is empty.");
        }
        check_node_lengths(xtudat, this->xtu_vars_);
        if (xdotdat.size() != xtudat.size()) {
            throw std::invalid_argument(fmt::format(
                "LGLInterpTable::load_even_data2: derivative row count {0} does not match "
                "trajectory row count {1}.",
                xdotdat.size(), xtudat.size()));
        }
        check_node_lengths(xdotdat, this->x_vars_);

        check_input(xtudat);
        this->check_num_states(xtudat.size());
        LoadGuard guard(*this);

        this->xtu_data_.resize(this->xtu_vars_, xtudat.size());
        this->xdot_data_.resize(this->x_vars_, xtudat.size());
        this->t0_ = xtudat[0][axis_];
        this->tf_ = xtudat.back()[axis_];

        this->total_t_ = xtudat.back()[axis_] - xtudat[0][axis_];
        this->num_states_ = xtudat.size();
        this->compute_num_blocks();
        this->delta_t_ = this->total_t_ / double(this->num_blocks_);
        this->even_data_ = true;
        this->last_block_accessed_ = 0;
        Eigen::VectorXd temp(this->x_vars_);

        for (int i = 0; i < this->num_states_; i++) {
            this->xtu_data_.col(i) = xtudat[i];
            this->xdot_data_.col(i) = xdotdat[i];
        }
        this->update_block_xdot_data();
        guard.commit();
    }

    /// @internal
    /// @brief Load arbitrarily-spaced node data and resample onto an even mesh.
    /// @param dnum    Number of defect intervals to resample to, at least 1.
    /// @param xtudat  Trajectory node data (unevenly spaced), at least 2 nodes.
    /// @throws std::invalid_argument if @p xtudat has fewer than 2 nodes, has mismatched node
    ///         dimension, or has duplicate/non-monotonic times, or if @p dnum < 1.
    /// @endinternal
    void load_uneven_data(int dnum, const std::vector<Eigen::VectorXd> &xtudat) {
        if (xtudat.empty()) {
            throw std::invalid_argument(
                "LGLInterpTable::load_uneven_data: input trajectory node data is empty.");
        }
        check_node_lengths(xtudat, this->xtu_vars_);
        check_input(xtudat);
        check_resample_args("load_uneven_data", dnum, xtudat.size());
        LoadGuard guard(*this);

        // The input nodes are interpolated with LGL3 whatever the method of this table is. That
        // is done in a second table, so that a failed load cannot leave this one on LGL3.
        LGLInterpTable raw(*this);
        raw.set_method(TranscriptionModes::LGL3);
        if (this->has_ode_) {
            raw.load_exact_data(xtudat);
        } else {
            FDDerivArbitrary<Eigen::VectorXd> dterp;
            dterp.set_axis(this->axis_);
            dterp.set_data(xtudat);
            std::vector<Eigen::VectorXd> datatmp;
            if (xtudat.size() > 8) {
                dterp.deriv<Eigen::VectorXd>(datatmp, 1, 4);
            } else {
                dterp.deriv<Eigen::VectorXd>(datatmp, 1, 1);
            }
            for (auto &deriv : datatmp) {
                deriv = deriv.head(this->x_vars_).eval();
            }
            raw.load_exact_data(xtudat, datatmp);
        }

        this->load_even_data(raw.nd_equidist(this->t_spacing_, dnum, 0.0, 1.0));
        guard.commit();
    }

    /// @internal
    /// @brief Load node data and resample it onto an even mesh using the ODE for derivatives.
    /// @param dnum    Number of defect intervals to resample to, at least 1.
    /// @param xtudat  Trajectory node data, at least 2 nodes.
    /// @throws std::invalid_argument if @p xtudat has fewer than 2 nodes, has duplicate or
    ///         non-monotonic times, or has a node count incompatible with the table's block size,
    ///         or if @p dnum < 1.
    /// @endinternal
    void load_regular_data(int dnum, const std::vector<Eigen::VectorXd> &xtudat) {

        check_node_lengths(xtudat, this->xtu_vars_);
        check_input(xtudat);
        check_resample_args("load_regular_data", dnum, xtudat.size());
        this->check_num_states(xtudat.size());
        LoadGuard guard(*this);

        this->xtu_data_.resize(this->xtu_vars_, xtudat.size());
        this->xtu_data_.setZero();
        this->xdot_data_.resize(this->x_vars_, xtudat.size());
        this->xdot_data_.setZero();
        this->t0_ = xtudat[0][axis_];
        this->tf_ = xtudat.back()[axis_];

        this->total_t_ = xtudat.back()[axis_] - xtudat[0][axis_];
        this->num_states_ = xtudat.size();
        this->compute_num_blocks();
        this->even_data_ = false;
        this->last_block_accessed_ = 0;
        Eigen::VectorXd temp(this->x_vars_);
        for (int i = 0; i < this->num_states_; i++) {
            temp.setZero();
            this->ode_.compute(xtudat[i], temp);
            this->xtu_data_.col(i) = xtudat[i];
            this->xdot_data_.col(i) = temp;
        }
        this->update_block_xdot_data();
        std::vector<Eigen::VectorXd> nxs = this->nd_equidist(dnum, 0.0, 1.0);
        this->load_even_data(nxs);
        guard.commit();
    }
    /// @internal
    /// @brief Load node data exactly (no resampling), computing derivatives from the ODE.
    /// @param xtudat  Trajectory node data.
    /// @throws std::invalid_argument if @p xtudat is empty, has duplicate/non-monotonic times,
    ///         or has a node count incompatible with the table's block size.
    /// @endinternal
    void load_exact_data(const std::vector<Eigen::VectorXd> &xtudat) {

        check_node_lengths(xtudat, this->xtu_vars_);
        check_input(xtudat);
        this->check_num_states(xtudat.size());
        LoadGuard guard(*this);

        this->xtu_data_.resize(this->xtu_vars_, xtudat.size());
        this->xtu_data_.setZero();
        this->xdot_data_.resize(this->x_vars_, xtudat.size());
        this->xdot_data_.setZero();
        this->t0_ = xtudat[0][axis_];
        this->tf_ = xtudat.back()[axis_];

        this->total_t_ = xtudat.back()[axis_] - xtudat[0][axis_];
        this->num_states_ = xtudat.size();
        this->compute_num_blocks();
        this->even_data_ = false;
        this->last_block_accessed_ = 0;
        Eigen::VectorXd temp(this->x_vars_);
        for (int i = 0; i < this->num_states_; i++) {
            temp.setZero();
            this->ode_.compute(xtudat[i], temp);
            this->xtu_data_.col(i) = xtudat[i];
            this->xdot_data_.col(i) = temp;
        }
        this->update_block_xdot_data();
        guard.commit();
    }
    /// @internal
    /// @brief Load node data and explicit derivatives exactly (no resampling).
    /// @tparam V1  Node-vector type.
    /// @tparam V2  Derivative-vector type.
    /// @param xtudat   Trajectory node data.
    /// @param xdotdat  Per-node state derivatives.
    /// @throws std::invalid_argument if @p xtudat is empty, has duplicate/non-monotonic times,
    ///         or has a node count incompatible with the table's block size.
    /// @endinternal
    template <class V1, class V2>
    void load_exact_data(const std::vector<V1> &xtudat, const std::vector<V2> &xdotdat) {
        check_node_lengths(xtudat, this->xtu_vars_);
        if (xdotdat.size() != xtudat.size()) {
            throw std::invalid_argument(fmt::format(
                "LGLInterpTable::load_exact_data: derivative row count {0} does not match "
                "trajectory row count {1}.",
                xdotdat.size(), xtudat.size()));
        }
        check_node_lengths(xdotdat, this->x_vars_);
        check_input(xtudat);
        this->check_num_states(xtudat.size());
        LoadGuard guard(*this);
        this->xtu_data_.resize(this->xtu_vars_, xtudat.size());
        this->xtu_data_.setZero();
        this->xdot_data_.resize(this->x_vars_, xtudat.size());
        this->xdot_data_.setZero();
        this->t0_ = xtudat[0][axis_];
        this->tf_ = xtudat.back()[axis_];

        this->total_t_ = xtudat.back()[axis_] - xtudat[0][axis_];
        this->num_states_ = xtudat.size();
        this->compute_num_blocks();
        this->even_data_ = false;
        this->last_block_accessed_ = 0;
        for (int i = 0; i < this->num_states_; i++) {
            this->xtu_data_.col(i) = xtudat[i];
            this->xdot_data_.col(i) = xdotdat[i];
        }
        this->update_block_xdot_data();
        guard.commit();
    }

    /// @brief Resample the trajectory onto a custom within-block spacing over a sub-range.
    /// @param spacing  Normalized within-block node spacing.
    /// @param dnum     Number of blocks to produce.
    /// @param low      Lower fractional time bound in @f$[0,1]@f$.
    /// @param high     Upper fractional time bound in @f$[0,1]@f$.
    /// @return Resampled trajectory nodes.
    std::vector<Eigen::VectorXd> nd_equidist(Eigen::VectorXd spacing, int dnum, double low,
                                             double high) { // 0 to 1;
        this->check_not_empty();
        Eigen::VectorXd node_space;
        node_space.setLinSpaced(dnum + 1, low, high);
        Eigen::VectorXd all_space(dnum * (spacing.size() - 1) + 1);
        for (int i = 0; i < dnum; i++) {
            all_space.segment(i * (spacing.size() - 1), spacing.size()) =
                Eigen::VectorXd::Constant(spacing.size(), node_space[i]) +
                spacing * (node_space[i + 1] - node_space[i]);
        }
        all_space *= this->total_t_;
        all_space += Eigen::VectorXd::Constant(all_space.size(), this->t0_);
        std::vector<Eigen::VectorXd> mesh(all_space.size());
        for (int i = 0; i < all_space.size(); i++) {
            mesh[i] = this->interpolate(all_space[i]);
        }
        return mesh;
    }
    /// @brief Resample using the table's default spacing over a sub-range.
    /// @param dnum  Number of blocks to produce.
    /// @param low   Lower fractional time bound in @f$[0,1]@f$.
    /// @param high  Upper fractional time bound in @f$[0,1]@f$.
    /// @return Resampled trajectory nodes.
    std::vector<Eigen::VectorXd> nd_equidist(int dnum, double low, double high) {
        return this->nd_equidist(this->t_spacing_, dnum, low, high);
    }
    /// @brief Resample with per-segment block counts and node times (custom spacing).
    /// @param ndspacing  Normalized within-block node spacing.
    /// @param ndtimes    Fractional segment boundary times (length defper.size()+1).
    /// @param defper     Number of defect intervals per segment.
    /// @return Resampled trajectory nodes.
    ///
    /// When @ref blocked_controls_ is set, each new block's other nodes take its first node's
    /// last @ref u_vars_ entries, and the last node takes the last block's.
    std::vector<Eigen::VectorXd> nd_distribute(Eigen::VectorXd ndspacing, Eigen::VectorXd ndtimes,
                                               Eigen::VectorXi defper) { // 0-1
        std::vector<Eigen::VectorXd> mesh;
        for (int i = 0; i < defper.size(); i++) {
            std::vector<Eigen::VectorXd> submesh =
                this->nd_equidist(ndspacing, defper[i], ndtimes[i], ndtimes[i + 1]);
            int jstart = 1;
            if (i == 0)
                jstart = 0;
            for (int j = jstart; j < (submesh.size()); j++) {
                mesh.push_back(submesh[j]);
            }
        }
        if (this->blocked_controls_ && this->u_vars_ > 0 && mesh.size() > 1) {
            int stride = static_cast<int>(ndspacing.size()) - 1;
            int num_blocks = (static_cast<int>(mesh.size()) - 1) / stride;
            for (int b = 0; b < num_blocks; b++) {
                int start = b * stride;
                for (int j = start + 1; j < start + stride; j++) {
                    mesh[j].tail(this->u_vars_) = mesh[start].tail(this->u_vars_);
                }
            }
            mesh.back().tail(this->u_vars_) = mesh[(num_blocks - 1) * stride].tail(this->u_vars_);
        }
        return mesh;
    }
    /// @brief Resample with per-segment block counts using the default spacing.
    /// @param ndtimes  Fractional segment boundary times.
    /// @param defper   Number of defect intervals per segment.
    /// @return Resampled trajectory nodes.
    std::vector<Eigen::VectorXd> nd_distribute(Eigen::VectorXd ndtimes, Eigen::VectorXi defper) {
        return this->nd_distribute(this->t_spacing_, ndtimes, defper);
    }

    /// @brief Resample @p dnum equally-spaced segments over an absolute time sub-range.
    /// @param dnum  Number of equally-spaced segments to divide the range into.
    /// @param tlow  Lower absolute time bound.
    /// @param thig  Upper absolute time bound.
    /// @return Resampled node vectors spanning the range; nodes within each segment follow
    ///         the table's LGL node spacing, so there are more than @p dnum of them.
    std::vector<Eigen::VectorXd> interp_range(int dnum, double tlow, double thig) {
        this->check_not_empty();
        double frac1 = (tlow - this->t0_) / this->total_t_;
        double frac2 = (thig - this->t0_) / this->total_t_;
        return this->nd_equidist(dnum, frac1, frac2);
    }
    /// @brief Resample @p dnum equally-spaced segments over the full trajectory time range.
    /// @param dnum  Number of equally-spaced segments to divide the range into.
    /// @return Resampled node vectors spanning the full range; nodes within each segment follow
    ///         the table's LGL node spacing, so there are more than @p dnum of them.
    std::vector<Eigen::VectorXd> interp_whole_range(int dnum) {
        this->check_not_empty();
        return this->nd_equidist(dnum, 0.0, 1.0);
    }

    /// @internal
    /// @brief Compute the cumulative discretization-error integral over the trajectory.
    /// @param num_samps  Number of time samples.
    /// @return Per-sample @c [cumulative-error, time] pairs.
    /// @throws std::invalid_argument if the table has no ODE (the error integral needs
    ///         `ode_.compute()` to evaluate the true derivative), or if @p num_samps < 2 (the
    ///         step `h = ts[1] - ts[0]` requires at least two samples).
    /// @endinternal
    std::vector<Eigen::VectorXd> error_integral(int num_samps) {
        this->check_not_empty();
        if (!this->has_ode_) {
            throw std::invalid_argument(
                "LGLInterpTable::error_integral: table has no ODE; cannot evaluate the "
                "discretization error, which requires the true derivative from the ODE.");
        }
        if (num_samps < 2) {
            throw std::invalid_argument(fmt::format(
                "LGLInterpTable::error_integral: num_samps must be >= 2, got {}.", num_samps));
        }
        Eigen::VectorXd ts;
        ts.setLinSpaced(num_samps, this->t0_, this->tf_);
        std::vector<Eigen::VectorXd> errint(ts.size(), Eigen::VectorXd(2));
        errint[0][0] = 0.0;
        errint[0][1] = ts[0];

        Eigen::Matrix<double, -1, 2> XXd;
        Eigen::VectorXd temp(this->x_vars_);
        Eigen::VectorXd temp2(this->x_vars_);

        double h = ts[1] - ts[0];
        for (int i = 1; i < ts.size(); i++) {
            XXd = this->interpolate_deriv(ts[i]);
            temp.setZero();
            temp2 = XXd.col(0);
            this->ode_.compute(temp2, temp);
            errint[i][0] =
                errint[i - 1][0] +
                std::pow((temp - XXd.col(1).head(this->x_vars_)).norm(), 1.0 / (this->order_ + 1)) *
                    h;
            errint[i][1] = ts[i];
        }
        return errint;
    }

    /// @internal
    /// @brief Compute the updated-formulation cumulative error integral.
    /// @return Per-sample @c [cumulative-error, time] pairs.
    /// @endinternal
    std::vector<Eigen::VectorXd> new_error_integral();

    /// @internal
    /// @brief Estimate per-segment mesh error and distribution via the de Boor method.
    /// @param tsnd         Output non-dimensional node times.
    /// @param mesh_errors  Output per-segment error matrix.
    /// @param mesh_dist    Output per-segment error-distribution matrix.
    /// @endinternal
    void deboor_mesh_error(Eigen::VectorXd &tsnd, Eigen::MatrixXd &mesh_errors,
                           Eigen::MatrixXd &mesh_dist) const;

    /// @brief Interpolate the full state/time/control vector at a global time.
    /// @tparam Scalar  Arithmetic scalar type.
    /// @param tglobal  Global query time.
    /// @return The interpolated packed state vector.
    template <class Scalar> VectorX<Scalar> interpolate(Scalar tglobal) const {
        this->check_not_empty();
        VectorX<Scalar> fx(this->xtu_vars_);
        fx.setZero();
        this->interpolate_ref(tglobal, fx);
        return fx;
    }
    /// @brief Interpolate the state and its time derivative at a global time.
    /// @tparam Scalar  Arithmetic scalar type.
    /// @param tglobal  Global query time.
    /// @return A two-column matrix of @c [value, d/dt].
    template <class Scalar> Eigen::Matrix<Scalar, -1, 2> interpolate_deriv(Scalar tglobal) const {
        this->check_not_empty();
        Eigen::Matrix<Scalar, -1, 2> fx(this->xtu_vars_, 2);
        fx.setZero();
        this->interpolate_deriv_ref(tglobal, fx);
        return fx;
    }
    /// @internal
    /// @brief Tolerance on the within-block fraction for rounding at a block end.
    /// @param width  Block width in time.
    /// @return Fraction of @p width within which a time counts as the block end.
    /// @endinternal
    double block_end_tolerance(double width) const {
        const double time_scale = std::max(std::abs(this->t0_), std::abs(this->tf_));
        const double tol = std::max(kBlockEndTol, 4.0 * std::numeric_limits<double>::epsilon() *
                                                      time_scale / std::abs(width));
        return std::min(tol, 0.5);
    }
    /// @internal
    /// @brief Locate the block containing a global time and the local fractional time.
    /// @tparam Scalar  Arithmetic scalar type.
    /// @param tglobal  Global query time.
    /// @param tnd      Output local (within-block) fractional time.
    /// @param element  Output block index.
    /// @endinternal
    template <class Scalar> void find_block(Scalar tglobal, Scalar &tnd, int &element) const {
        if (this->even_data_) {
            Scalar tlocal = tglobal - this->t0_;

            if (this->periodic_) {

                Scalar frac = tlocal / this->total_t_;
                if (frac > 1.0) {
                    tlocal -= std::floor(frac) * this->total_t_;
                } else if (frac < 0.0) {
                    tlocal += (std::floor(std::abs(frac)) + 1) * this->total_t_;
                }
            }

            element = int((tlocal / this->delta_t_));
            if (element < 0)
                element = 0;
            element = std::min(element, this->num_blocks_ - 1);
            double root = double(element) * (this->delta_t_);
            Scalar remainder = tlocal - root;
            tnd = remainder / this->delta_t_;
            if (this->blocked_controls_ && element < this->num_blocks_ - 1 &&
                tnd >= Scalar(1.0) - Scalar(this->block_end_tolerance(this->delta_t_))) {
                element += 1;
                root = double(element) * this->delta_t_;
                tnd = (tlocal - root) / this->delta_t_;
            }
            return;
        }
        element = this->last_block_accessed_.load(std::memory_order_relaxed);
        int sd = 0;
        do {
            sd = this->check_ith_block(tglobal, element);

            element += sd;
            if (element < 0) {
                element = 0;
                break;
            } else if (element == this->num_blocks_) {
                element = this->num_blocks_ - 1;
                break;
            }
        } while (sd != 0);
        double tb0 = this->xtu_data_.middleCols((this->block_size_ - 1) * element,
                                                this->block_size_)(axis_, 0);
        double tbf = this->xtu_data_.middleCols((this->block_size_ - 1) * element,
                                                this->block_size_)(axis_, this->block_size_ - 1);
        tnd = (tglobal - tb0) / (tbf - tb0);
        if (this->blocked_controls_ && element < this->num_blocks_ - 1 &&
            tnd >= Scalar(1.0) - Scalar(this->block_end_tolerance(tbf - tb0))) {
            element += 1;
            tb0 = this->xtu_data_.middleCols((this->block_size_ - 1) * element,
                                             this->block_size_)(axis_, 0);
            tbf = this->xtu_data_.middleCols((this->block_size_ - 1) * element,
                                             this->block_size_)(axis_, this->block_size_ - 1);
            tnd = (tglobal - tb0) / (tbf - tb0);
        }
        this->last_block_accessed_.store(element, std::memory_order_relaxed);
    }

    /// @internal
    /// @brief Interpolate the packed state at a global time into @p fx.
    /// @tparam Scalar   Arithmetic scalar type.
    /// @tparam OutType  Eigen output type.
    /// @param tglobal  Global query time.
    /// @param fx       Output packed-state vector to write.
    /// @endinternal
    template <class Scalar, class OutType>
    void interpolate_ref(Scalar tglobal, const Eigen::MatrixBase<OutType> &fx) const {
        int element = 0;
        Scalar tnd = 0;
        this->find_block(tglobal, tnd, element);

        return interp_ith_block(tnd, fx, element);
    }
    /// @internal
    /// @brief Interpolate the state and its time derivative at a global time into @p fx.
    /// @tparam Scalar   Arithmetic scalar type.
    /// @tparam OutType  Eigen output type.
    /// @param tglobal  Global query time.
    /// @param fx       Output @c [value, d/dt] matrix to write.
    /// @endinternal
    template <class Scalar, class OutType>
    void interpolate_deriv_ref(Scalar tglobal, const Eigen::MatrixBase<OutType> &fx) const {
        int element = 0;
        Scalar tnd = 0;
        this->find_block(tglobal, tnd, element);
        return interp_ith_block_deriv(tnd, fx, element);
    }
    /// @internal
    /// @brief Interpolate the state and its first/second time derivatives at a global time.
    /// @tparam Scalar   Arithmetic scalar type.
    /// @tparam OutType  Eigen output type.
    /// @param tglobal  Global query time.
    /// @param fx       Output @c [value, d/dt, d2/dt2] matrix to write.
    /// @endinternal
    template <class Scalar, class OutType>
    void interpolate_2nd_deriv_ref(Scalar tglobal, const Eigen::MatrixBase<OutType> &fx) const {
        int element = 0;
        Scalar tnd = 0;
        this->find_block(tglobal, tnd, element);
        return interp_ith_block_2nd_deriv(tnd, fx, element);
    }

    /// @internal
    /// @brief Derivative columns of block @p i as a map over @c xdot_data_ or @c block_xdot_data_.
    ///
    /// Both matrices have @c x_vars_ rows and are column-major, so only the start pointer
    /// differs. The caller must ensure @c xdot_data_ is not empty when @c block_xdot_data_ is.
    /// @param i  Block index.
    /// @return Map over the @c x_vars_ by @c block_size_ derivative columns of block @p i.
    /// @endinternal
    Eigen::Map<const Eigen::MatrixXd> block_xdot_cols(int i) const {
        if (this->has_block_xdot_data()) {
            return Eigen::Map<const Eigen::MatrixXd>(this->block_xdot_data_.data() +
                                                         static_cast<Eigen::Index>(i) *
                                                             this->block_size_ * this->x_vars_,
                                                     this->x_vars_, this->block_size_);
        }
        return Eigen::Map<const Eigen::MatrixXd>(this->xdot_data_.data() +
                                                     static_cast<Eigen::Index>(i) *
                                                         (this->block_size_ - 1) * this->x_vars_,
                                                 this->x_vars_, this->block_size_);
    }
    /// @internal
    /// @brief Interpolate the state within block @p i at local fractional time @p t.
    /// @tparam Scalar   Arithmetic scalar type.
    /// @tparam OutType  Eigen output type.
    /// @param t   Local fractional time in @f$[0,1]@f$.
    /// @param fx  Output packed-state vector to write.
    /// @param i   Block index.
    /// @endinternal
    template <class Scalar, class OutType>
    void interp_ith_block(Scalar t, const Eigen::MatrixBase<OutType> &fx, int i) const {
        const int start = (this->block_size_ - 1) * i;
        const auto xtublk = this->xtu_data_.middleCols(start, this->block_size_);
        return this->interp_block(t, fx, xtublk, this->block_xdot_cols(i));
    }
    /// @internal
    /// @brief Interpolate the state and derivative within block @p i at local time @p t.
    /// @tparam Scalar   Arithmetic scalar type.
    /// @tparam OutType  Eigen output type.
    /// @param t   Local fractional time in @f$[0,1]@f$.
    /// @param fx  Output @c [value, d/dt] matrix to write.
    /// @param i   Block index.
    /// @endinternal
    template <class Scalar, class OutType>
    void interp_ith_block_deriv(Scalar t, const Eigen::MatrixBase<OutType> &fx, int i) const {
        const int start = (this->block_size_ - 1) * i;
        const auto xtublk = this->xtu_data_.middleCols(start, this->block_size_);
        return this->interp_block_deriv(t, fx, xtublk, this->block_xdot_cols(i));
    }
    /// @internal
    /// @brief Interpolate state and first/second derivatives within block @p i at local time @p t.
    /// @tparam Scalar   Arithmetic scalar type.
    /// @tparam OutType  Eigen output type.
    /// @param t   Local fractional time in @f$[0,1]@f$.
    /// @param fx  Output @c [value, d/dt, d2/dt2] matrix to write.
    /// @param i   Block index.
    /// @endinternal
    template <class Scalar, class OutType>
    void interp_ith_block_2nd_deriv(Scalar t, const Eigen::MatrixBase<OutType> &fx, int i) const {
        const int start = (this->block_size_ - 1) * i;
        const auto xtublk = this->xtu_data_.middleCols(start, this->block_size_);
        return this->interp_block_2nd_deriv(t, fx, xtublk, this->block_xdot_cols(i));
    }

    /// @internal
    /// @brief General (any-order) polynomial state interpolation within a block.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output packed-state vector to write; must be zero on entry because the
    ///                kernel adds to it.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_gen(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                          const Eigen::MatrixBase<XtUBlockType> &xtublk,
                          const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        // Fixed-max-size (stack) buffer -- avoids a malloc/free pair on every
        // interp_block_gen call (OC review 2.2). INVARIANT: LGL order is
        // bounded by kMaxLGLWeightRows - 1 (LGL7, x_weights_.rows() ==
        // kMaxLGLWeightRows; set_method's exhaustive switch is the only
        // writer). MaxVector has NO heap fallback: resizing past
        // kMaxLGLWeightRows is an eigen_assert in Debug and silent stack
        // overflow (UB) under NDEBUG -- any future higher-order LGL mode
        // must bump kMaxLGLWeightRows (see its docstring) in lockstep.
        MaxVector<Scalar, kMaxLGLWeightRows> tpow(x_weights_.rows());
        tpow[0] = Scalar(1.0);
        for (int i = 1; i < x_weights_.rows(); i++) {
            tpow[i] = tpow[i - 1] * t;
        }

        Eigen::MatrixBase<OutType> &xtu_n = fx.const_cast_derived();
        Scalar t0 = xtublk(axis_, 0);
        Scalar tf = xtublk(axis_, this->block_size_ - 1);
        Scalar h = tf - t0;

        for (int i = 0; i < this->block_size_; i++) {
            Scalar xsc = tpow.dot(this->x_weights_.col(i).template cast<Scalar>());
            Scalar dxsc = tpow.dot(this->dx_weights_.col(i).template cast<Scalar>());
            xtu_n.head(this->x_vars_) +=
                xtublk.col(i).head(this->x_vars_).template cast<Scalar>() * xsc +
                dxblk.col(i).head(this->x_vars_).template cast<Scalar>() * dxsc * h;
        }
        xtu_n[axis_] = t0 + h * t;

        if (this->u_vars_ > 0) {
            if (this->blocked_controls_) {
                xtu_n.tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>();
            } else {
                MaxVector<Scalar, kMaxLGLWeightRows> utpow = tpow.head(u_weights_.rows());
                for (int i = 0; i < this->block_size_; i++) {
                    Scalar usc = utpow.dot(this->u_weights_.col(i).template cast<Scalar>());
                    xtu_n.tail(this->u_vars_) +=
                        xtublk.col(i).tail(this->u_vars_).template cast<Scalar>() * usc;
                }
            }
        }
    }

    /// @internal
    /// @brief General-order interpolation of state, control, and their time derivatives within a
    ///        block; block-constant controls hold the first node's value with zero derivative.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output @c [value, d/dt] matrix to write; must be zero on entry because the
    ///                kernel adds to it.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_deriv_gen(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                                const Eigen::MatrixBase<XtUBlockType> &xtublk,
                                const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        // Fixed-max-size (stack) buffers -- see interp_block_gen() above
        // (OC review 2.2); same bound (rows() <= kMaxLGLWeightRows) applies.
        MaxVector<Scalar, kMaxLGLWeightRows> tpow(x_weights_.rows());
        tpow[0] = Scalar(1.0);
        MaxVector<Scalar, kMaxLGLWeightRows> tpow2(x_weights_.rows());
        tpow2[0] = Scalar(0.0);
        tpow2[1] = Scalar(1.0);
        for (int i = 1; i < x_weights_.rows(); i++) {
            tpow[i] = tpow[i - 1] * t;
        }
        for (int i = 2; i < x_weights_.rows(); i++) {
            tpow2[i] = tpow[i - 1] * Scalar(i);
        }

        Eigen::MatrixBase<OutType> &xtu_n = fx.const_cast_derived();
        Scalar t0 = xtublk(axis_, 0);
        Scalar tf = xtublk(axis_, this->block_size_ - 1);
        Scalar h = tf - t0;

        for (int i = 0; i < this->block_size_; i++) {
            Scalar xsc = tpow.dot(this->x_weights_.col(i).template cast<Scalar>());
            Scalar dxsc = tpow.dot(this->dx_weights_.col(i).template cast<Scalar>());
            Scalar xsc_dt = tpow2.dot(this->x_weights_.col(i).template cast<Scalar>());
            Scalar dxsc_dt = tpow2.dot(this->dx_weights_.col(i).template cast<Scalar>());
            xtu_n.col(0).head(this->x_vars_) +=
                xtublk.col(i).head(this->x_vars_).template cast<Scalar>() * xsc +
                dxblk.col(i).head(this->x_vars_).template cast<Scalar>() * dxsc * h;
            xtu_n.col(1).head(this->x_vars_) +=
                xtublk.col(i).head(this->x_vars_).template cast<Scalar>() * xsc_dt / h +
                dxblk.col(i).head(this->x_vars_).template cast<Scalar>() * dxsc_dt;
        }
        xtu_n.col(0)[axis_] = t0 + h * t;
        xtu_n.col(1)[axis_] = 1.0;

        if (this->u_vars_ > 0) {
            if (this->blocked_controls_) {
                xtu_n.col(0).tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>();
                xtu_n.col(1).tail(this->u_vars_).setZero();
            } else {
                MaxVector<Scalar, kMaxLGLWeightRows> utpow = tpow.head(u_weights_.rows());
                MaxVector<Scalar, kMaxLGLWeightRows> utpow2 = tpow2.head(u_weights_.rows());

                for (int i = 0; i < this->block_size_; i++) {
                    Scalar usc = utpow.dot(this->u_weights_.col(i).template cast<Scalar>());
                    Scalar usc_dt = utpow2.dot(this->u_weights_.col(i).template cast<Scalar>());

                    xtu_n.col(0).tail(this->u_vars_) +=
                        xtublk.col(i).tail(this->u_vars_).template cast<Scalar>() * usc;
                    xtu_n.col(1).tail(this->u_vars_) +=
                        xtublk.col(i).tail(this->u_vars_).template cast<Scalar>() * usc_dt / h;
                }
            }
        }
    }

    /// @internal
    /// @brief General-order interpolation of state, control, and their first two time
    ///        derivatives within a block; block-constant controls hold the first node's value
    ///        with zero derivatives.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output @c [value, d/dt, d2/dt2] matrix to write; must be zero on entry
    ///                because the kernel adds to it.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_deriv2_gen(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                                 const Eigen::MatrixBase<XtUBlockType> &xtublk,
                                 const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        // Fixed-max-size (stack) buffers -- see interp_block_gen() above
        // (OC review 2.2); same bound (rows() <= kMaxLGLWeightRows) applies.
        MaxVector<Scalar, kMaxLGLWeightRows> tpow(x_weights_.rows());
        tpow[0] = Scalar(1.0);
        MaxVector<Scalar, kMaxLGLWeightRows> tpow2(x_weights_.rows());
        tpow2[0] = Scalar(0.0);
        tpow2[1] = Scalar(1.0);
        MaxVector<Scalar, kMaxLGLWeightRows> tpow3(x_weights_.rows());
        tpow3.setZero();
        for (int i = 1; i < x_weights_.rows(); i++) {
            tpow[i] = tpow[i - 1] * t;
        }
        for (int i = 2; i < x_weights_.rows(); i++) {
            tpow2[i] = tpow[i - 1] * Scalar(i);
            tpow3[i] = tpow[i - 2] * Scalar(i * (i - 1));
        }

        Eigen::MatrixBase<OutType> &xtu_n = fx.const_cast_derived();
        Scalar t0 = xtublk(axis_, 0);
        Scalar tf = xtublk(axis_, this->block_size_ - 1);
        Scalar h = tf - t0;

        for (int i = 0; i < this->block_size_; i++) {
            Scalar xsc = tpow.dot(this->x_weights_.col(i).template cast<Scalar>());
            Scalar dxsc = tpow.dot(this->dx_weights_.col(i).template cast<Scalar>());
            Scalar xsc_dt = tpow2.dot(this->x_weights_.col(i).template cast<Scalar>());
            Scalar dxsc_dt = tpow2.dot(this->dx_weights_.col(i).template cast<Scalar>());
            Scalar xsc_dt2 = tpow3.dot(this->x_weights_.col(i).template cast<Scalar>());
            Scalar dxsc_dt2 = tpow3.dot(this->dx_weights_.col(i).template cast<Scalar>());
            xtu_n.col(0).head(this->x_vars_) +=
                xtublk.col(i).head(this->x_vars_).template cast<Scalar>() * xsc +
                dxblk.col(i).head(this->x_vars_).template cast<Scalar>() * dxsc * h;
            xtu_n.col(1).head(this->x_vars_) +=
                xtublk.col(i).head(this->x_vars_).template cast<Scalar>() * xsc_dt / h +
                dxblk.col(i).head(this->x_vars_).template cast<Scalar>() * dxsc_dt;
            xtu_n.col(2).head(this->x_vars_) +=
                xtublk.col(i).head(this->x_vars_).template cast<Scalar>() * xsc_dt2 / (h * h) +
                dxblk.col(i).head(this->x_vars_).template cast<Scalar>() * dxsc_dt2 / h;
        }
        xtu_n.col(0)[axis_] = t0 + h * t;
        xtu_n.col(1)[axis_] = 1.0;
        xtu_n.col(2)[axis_] = 0.0;

        if (this->u_vars_ > 0) {
            if (this->blocked_controls_) {
                xtu_n.col(0).tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>();
                xtu_n.col(1).tail(this->u_vars_).setZero();
                xtu_n.col(2).tail(this->u_vars_).setZero();
            } else {
                MaxVector<Scalar, kMaxLGLWeightRows> utpow = tpow.head(u_weights_.rows());
                MaxVector<Scalar, kMaxLGLWeightRows> utpow2 = tpow2.head(u_weights_.rows());
                MaxVector<Scalar, kMaxLGLWeightRows> utpow3 = tpow3.head(u_weights_.rows());

                for (int i = 0; i < this->block_size_; i++) {
                    Scalar usc = utpow.dot(this->u_weights_.col(i).template cast<Scalar>());
                    Scalar usc_dt = utpow2.dot(this->u_weights_.col(i).template cast<Scalar>());
                    Scalar usc_dt2 = utpow3.dot(this->u_weights_.col(i).template cast<Scalar>());

                    xtu_n.col(0).tail(this->u_vars_) +=
                        xtublk.col(i).tail(this->u_vars_).template cast<Scalar>() * usc;
                    xtu_n.col(1).tail(this->u_vars_) +=
                        xtublk.col(i).tail(this->u_vars_).template cast<Scalar>() * usc_dt / h;
                    xtu_n.col(2).tail(this->u_vars_) +=
                        xtublk.col(i).tail(this->u_vars_).template cast<Scalar>() * usc_dt2 /
                        (h * h);
                }
            }
        }
    }

    /// @internal
    /// @brief Cubic-Hermite (LGL3) interpolation of state within a block.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output packed-state vector to write.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_lgl3(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                           const Eigen::MatrixBase<XtUBlockType> &xtublk,
                           const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        Eigen::MatrixBase<OutType> &xtu_n = fx.const_cast_derived();
        Scalar t0 = xtublk(axis_, 0);
        Scalar tf = xtublk(axis_, this->block_size_ - 1);
        Scalar h = tf - t0;
        Scalar t2 = t * t;
        Scalar t3 = t2 * t;
        Scalar xsc0 = (2.0 * t3 - 3.0 * t2 + 1.0);
        Scalar dxsc0 = (t3 - 2.0 * t2 + t) * h;
        Scalar xsc1 = (-2.0 * t3 + 3.0 * t2);
        Scalar dxsc1 = (t3 - t2) * h;

        xtu_n.head(this->x_vars_) =
            xtublk.col(0).head(this->x_vars_).template cast<Scalar>() * xsc0 +
            dxblk.col(0).head(this->x_vars_).template cast<Scalar>() * dxsc0 +
            xtublk.col(1).head(this->x_vars_).template cast<Scalar>() * xsc1 +
            dxblk.col(1).head(this->x_vars_).template cast<Scalar>() * dxsc1;
        xtu_n[axis_] = t0 + h * t;

        if (this->u_vars_ > 0) {

            if (this->blocked_controls_) {
                xtu_n.tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>();
            } else {
                Scalar usc0 = 1.0 - t;
                Scalar usc1 = t;
                xtu_n.tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>() * usc0 +
                    xtublk.col(1).tail(this->u_vars_).template cast<Scalar>() * usc1;
            }
        }
    }

    /// @internal
    /// @brief Cubic-Hermite (LGL3) interpolation of state and time derivative within a block;
    ///        block-constant controls hold the first node's value with zero derivative.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output @c [value, d/dt] matrix to write.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_deriv_lgl3(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                                 const Eigen::MatrixBase<XtUBlockType> &xtublk,
                                 const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        Eigen::MatrixBase<OutType> &xtu_n = fx.const_cast_derived();
        Scalar t0 = xtublk(axis_, 0);
        Scalar tf = xtublk(axis_, this->block_size_ - 1);
        Scalar h = tf - t0;
        Scalar t2 = t * t;
        Scalar t3 = t2 * t;

        Scalar xsc0 = (2.0 * t3 - 3.0 * t2 + 1.0);
        Scalar dxsc0 = (t3 - 2.0 * t2 + t) * h;
        Scalar xsc1 = (-2.0 * t3 + 3.0 * t2);
        Scalar dxsc1 = (t3 - t2) * h;

        Scalar xsc0_dt = (6.0 * t2 - 6.0 * t) / h;
        Scalar dxsc0_dt = (3.0 * t2 - 4.0 * t + 1.0);
        Scalar xsc1_dt = (-6.0 * t2 + 6.0 * t) / h;
        Scalar dxsc1_dt = (3.0 * t2 - 2.0 * t);

        if constexpr (std::is_same<Scalar, double>::value) {
            xtu_n.col(0).head(this->x_vars_) = xtublk.col(0).head(this->x_vars_) * xsc0 +
                                               dxblk.col(0).head(this->x_vars_) * dxsc0 +
                                               xtublk.col(1).head(this->x_vars_) * xsc1 +
                                               dxblk.col(1).head(this->x_vars_) * dxsc1;
            xtu_n.col(1).head(this->x_vars_) = xtublk.col(0).head(this->x_vars_) * xsc0_dt +
                                               dxblk.col(0).head(this->x_vars_) * dxsc0_dt +
                                               xtublk.col(1).head(this->x_vars_) * xsc1_dt +
                                               dxblk.col(1).head(this->x_vars_) * dxsc1_dt;
        } else {
            xtu_n.col(0).head(this->x_vars_) =
                xtublk.col(0).head(this->x_vars_).template cast<Scalar>() * xsc0 +
                dxblk.col(0).head(this->x_vars_).template cast<Scalar>() * dxsc0 +
                xtublk.col(1).head(this->x_vars_).template cast<Scalar>() * xsc1 +
                dxblk.col(1).head(this->x_vars_).template cast<Scalar>() * dxsc1;
            xtu_n.col(1).head(this->x_vars_) =
                xtublk.col(0).head(this->x_vars_).template cast<Scalar>() * xsc0_dt +
                dxblk.col(0).head(this->x_vars_).template cast<Scalar>() * dxsc0_dt +
                xtublk.col(1).head(this->x_vars_).template cast<Scalar>() * xsc1_dt +
                dxblk.col(1).head(this->x_vars_).template cast<Scalar>() * dxsc1_dt;
        }

        xtu_n.col(0)[axis_] = t0 + h * t;
        xtu_n.col(1)[axis_] = 1;

        if (this->u_vars_ > 0) {
            if (this->blocked_controls_) {
                xtu_n.col(0).tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>();
                xtu_n.col(1).tail(this->u_vars_).setZero();
            } else {
                Scalar usc0 = 1.0 - t;
                Scalar usc1 = t;
                Scalar usc0_dt = -1.0 / h;
                Scalar usc1_dt = 1.0 / h;
                xtu_n.col(0).tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>() * usc0 +
                    xtublk.col(1).tail(this->u_vars_).template cast<Scalar>() * usc1;
                xtu_n.col(1).tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>() * usc0_dt +
                    xtublk.col(1).tail(this->u_vars_).template cast<Scalar>() * usc1_dt;
            }
        }
    }

    /// @internal
    /// @brief Cubic-Hermite (LGL3) interpolation of state and 1st/2nd derivatives within a block;
    ///        block-constant controls hold the first node's value with zero derivative.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output @c [value, d/dt, d2/dt2] matrix to write.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_deriv2_lgl3(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                                  const Eigen::MatrixBase<XtUBlockType> &xtublk,
                                  const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        Eigen::MatrixBase<OutType> &xtu_n = fx.const_cast_derived();
        Scalar t0 = xtublk(axis_, 0);
        Scalar tf = xtublk(axis_, this->block_size_ - 1);
        Scalar h = tf - t0;
        Scalar t2 = t * t;
        Scalar t3 = t2 * t;

        Scalar xsc0 = (2.0 * t3 - 3.0 * t2 + 1.0);
        Scalar dxsc0 = (t3 - 2.0 * t2 + t) * h;
        Scalar xsc1 = (-2.0 * t3 + 3.0 * t2);
        Scalar dxsc1 = (t3 - t2) * h;

        Scalar xsc0_dt = (6.0 * t2 - 6.0 * t) / h;
        Scalar dxsc0_dt = (3.0 * t2 - 4.0 * t + 1.0);
        Scalar xsc1_dt = (-6.0 * t2 + 6.0 * t) / h;
        Scalar dxsc1_dt = (3.0 * t2 - 2.0 * t);

        Scalar xsc0_dt2 = (12.0 * t - 6.0) / (h * h);
        Scalar dxsc0_dt2 = (6.0 * t - 4.0) / h;
        Scalar xsc1_dt2 = (-12.0 * t + 6.0) / (h * h);
        Scalar dxsc1_dt2 = (6.0 * t - 2.0) / h;

        xtu_n.col(0).head(this->x_vars_) =
            xtublk.col(0).head(this->x_vars_) * xsc0 + dxblk.col(0).head(this->x_vars_) * dxsc0 +
            xtublk.col(1).head(this->x_vars_) * xsc1 + dxblk.col(1).head(this->x_vars_) * dxsc1;
        xtu_n.col(1).head(this->x_vars_) = xtublk.col(0).head(this->x_vars_) * xsc0_dt +
                                           dxblk.col(0).head(this->x_vars_) * dxsc0_dt +
                                           xtublk.col(1).head(this->x_vars_) * xsc1_dt +
                                           dxblk.col(1).head(this->x_vars_) * dxsc1_dt;
        xtu_n.col(2).head(this->x_vars_) = xtublk.col(0).head(this->x_vars_) * xsc0_dt2 +
                                           dxblk.col(0).head(this->x_vars_) * dxsc0_dt2 +
                                           xtublk.col(1).head(this->x_vars_) * xsc1_dt2 +
                                           dxblk.col(1).head(this->x_vars_) * dxsc1_dt2;

        xtu_n.col(0)[axis_] = t0 + h * t;
        xtu_n.col(1)[axis_] = 1;
        xtu_n.col(2)[axis_] = 0;

        if (this->u_vars_ > 0) {
            if (this->blocked_controls_) {
                xtu_n.col(0).tail(this->u_vars_) =
                    xtublk.col(0).tail(this->u_vars_).template cast<Scalar>();
                xtu_n.col(1).tail(this->u_vars_).setZero();
                xtu_n.col(2).tail(this->u_vars_).setZero();
            } else {
                Scalar usc0 = 1.0 - t;
                Scalar usc1 = t;
                Scalar usc0_dt = -1.0 / h;
                Scalar usc1_dt = 1.0 / h;
                xtu_n.col(0).tail(this->u_vars_) = xtublk.col(0).tail(this->u_vars_) * usc0 +
                                                   xtublk.col(1).tail(this->u_vars_) * usc1;
                xtu_n.col(1).tail(this->u_vars_) = xtublk.col(0).tail(this->u_vars_) * usc0_dt +
                                                   xtublk.col(1).tail(this->u_vars_) * usc1_dt;
                xtu_n.col(2).tail(this->u_vars_).setZero();
            }
        }
    }

    /// @internal
    /// @brief Dispatch state interpolation to the cubic-Hermite (LGL3/Trapezoidal) or
    ///        general-order kernel by method.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output packed-state vector to write.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                      const Eigen::MatrixBase<XtUBlockType> &xtublk,
                      const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        if (this->method_ == TranscriptionModes::LGL3 ||
            this->method_ == TranscriptionModes::Trapezoidal) {
            return this->interp_block_lgl3(t, fx, xtublk, dxblk);
        }
        return this->interp_block_gen(t, fx, xtublk, dxblk);
    }
    /// @internal
    /// @brief Dispatch state+derivative interpolation to the cubic-Hermite (LGL3/Trapezoidal)
    ///        or general-order kernel by method.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output @c [value, d/dt] matrix to write.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_deriv(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                            const Eigen::MatrixBase<XtUBlockType> &xtublk,
                            const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        if (this->method_ == TranscriptionModes::LGL3 ||
            this->method_ == TranscriptionModes::Trapezoidal) {
            return this->interp_block_deriv_lgl3(t, fx, xtublk, dxblk);
        }
        return this->interp_block_deriv_gen(t, fx, xtublk, dxblk);
    }

    /// @internal
    /// @brief Dispatch second-derivative interpolation to the cubic-Hermite (LGL3) or
    ///        general-order kernel by method.
    /// @tparam Scalar       Arithmetic scalar type.
    /// @tparam OutType      Eigen output type.
    /// @tparam XtUBlockType Eigen state-block type.
    /// @tparam DXBlockType  Eigen derivative-block type.
    /// @param t       Local fractional time in @f$[0,1]@f$.
    /// @param fx      Output @c [value, d/dt, d2/dt2] matrix to write.
    /// @param xtublk  State/time/control data columns of the block.
    /// @param dxblk   State-derivative data columns of the block.
    /// @endinternal
    template <class Scalar, class OutType, class XtUBlockType, class DXBlockType>
    void interp_block_2nd_deriv(Scalar t, const Eigen::MatrixBase<OutType> &fx,
                                const Eigen::MatrixBase<XtUBlockType> &xtublk,
                                const Eigen::MatrixBase<DXBlockType> &dxblk) const {
        if (this->method_ == TranscriptionModes::LGL3) {
            return this->interp_block_deriv2_lgl3(t, fx, xtublk, dxblk);
        }
        return this->interp_block_deriv2_gen(t, fx, xtublk, dxblk);
    }

    /// @internal
    /// @brief Determine the search direction for the block containing a global time.
    /// @tparam Scalar  Arithmetic scalar type.
    /// @param tglob  Global query time.
    /// @param i      Candidate block index.
    /// @return -1 to search earlier blocks, +1 for later, 0 if @p i contains the time.
    /// @endinternal
    template <class Scalar> int check_ith_block(Scalar tglob, int i) const {
        Scalar t0 =
            this->xtu_data_.middleCols((this->block_size_ - 1) * i, this->block_size_)(axis_, 0);
        Scalar tf = this->xtu_data_.middleCols((this->block_size_ - 1) * i,
                                               this->block_size_)(axis_, this->block_size_ - 1);

        int sd = 0;

        if (tf > t0) {
            if (t0 <= tglob && tf >= tglob)
                sd = 0;
            else if (tglob > tf)
                sd = 1;
            else if (tglob < t0)
                sd = -1;
        } else {
            if (t0 >= tglob && tf <= tglob)
                sd = 0;
            else if (tglob < tf)
                sd = 1;
            else if (tglob > t0)
                sd = -1;
        }

        return sd;
    }
};

} // namespace tycho::oc
