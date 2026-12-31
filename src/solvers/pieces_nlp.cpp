// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#include "tycho/detail/solvers_vf/pieces_nlp.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <fmt/format.h>

#include <hven/detail/model/non_linear_program.h>
#include <hven/model/assembly_declaration.h>

namespace tycho::solvers {

namespace {

/// @brief The declared pieces as one callback problem.
///
/// One view may be evaluated by one thread at a time; the evaluation itself
/// uses the thread pool. The view owns the program together with every buffer
/// and scratch vector it evaluates with.
class PiecesNlp final : public hven::Nlp {
  public:
    explicit PiecesNlp(const hven::AssemblyDeclaration &declaration);

    hven::NlpDimensions dimensions() const override;
    void bounds(hven::VecRef x_lower, hven::VecRef x_upper, hven::VecRef g_lower,
                hven::VecRef g_upper) const override;
    double eval_f(hven::ConstVecRef x) const override;
    void eval_grad_f(hven::ConstVecRef x, hven::VecRef grad) const override;
    void eval_g(hven::ConstVecRef x, hven::VecRef g) const override;
    void jacobian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const override;
    void eval_jacobian(hven::ConstVecRef x, hven::VecRef values) const override;
    void hessian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const override;
    void eval_hessian(hven::ConstVecRef x, double obj_factor, hven::ConstVecRef lambda,
                      hven::VecRef values) const override;
    std::string name() const override;

  private:
    void prepare_assembly() const;
    void values_at(hven::ConstVecRef x) const;
    void first_order_at(hven::ConstVecRef x) const;

    std::unique_ptr<hven::detail::NonLinearProgram> program_;
    hven::Index n_ = 0;
    hven::Index me_ = 0;
    hven::Index mi_ = 0;
    Eigen::VectorXd x_lower_;
    Eigen::VectorXd x_upper_;
    mutable Eigen::SparseMatrix<double, Eigen::RowMajor> kkt_;
    std::vector<hven::Index> hess_slots_;
    std::vector<hven::Index> hess_rows_;
    std::vector<hven::Index> hess_cols_;
    std::vector<hven::Index> jac_slots_;
    std::vector<hven::Index> jac_rows_;
    std::vector<hven::Index> jac_cols_;

    mutable Eigen::VectorXd values_x_;
    mutable bool values_valid_ = false;
    mutable double values_f_ = 0.0;
    mutable Eigen::VectorXd values_g_;

    mutable Eigen::VectorXd first_order_x_;
    mutable bool first_order_valid_ = false;
    mutable double first_order_f_ = 0.0;
    mutable Eigen::VectorXd first_order_grad_;
    mutable Eigen::VectorXd first_order_g_;
    mutable Eigen::VectorXd jac_values_;

    mutable Eigen::VectorXd fxe_scratch_;
    mutable Eigen::VectorXd fxi_scratch_;
    mutable Eigen::VectorXd agx_scratch_;
    mutable Eigen::VectorXd zero_le_;
    mutable Eigen::VectorXd zero_li_;
    mutable Eigen::VectorXd le_scratch_;
    mutable Eigen::VectorXd li_scratch_;
    mutable Eigen::VectorXd hess_pgx_;
    mutable Eigen::VectorXd hess_agx_;
    mutable Eigen::VectorXd hess_fxe_;
    mutable Eigen::VectorXd hess_fxi_;
};

PiecesNlp::PiecesNlp(const hven::AssemblyDeclaration &declaration) {
    this->program_ = std::make_unique<hven::detail::NonLinearProgram>(declaration.partition_count);
    this->program_->adopt_declaration(declaration);

    this->n_ = this->program_->primal_vars_;
    this->me_ = this->program_->equal_cons_;
    this->mi_ = this->program_->inequal_cons_;

    this->x_lower_.setConstant(this->n_, -hven::kInfinity);
    this->x_upper_.setConstant(this->n_, hven::kInfinity);
    for (const hven::VariableBound &bound : declaration.materialize_variable_bounds()) {
        const hven::Index index = static_cast<hven::Index>(bound.index);
        this->x_lower_[index] = bound.lower;
        this->x_upper_[index] = bound.upper;
    }

    this->kkt_.resize(this->program_->kkt_dim_, this->program_->kkt_dim_);
    this->program_->analyze_sparsity(this->kkt_);

    const hven::Index cons_start = this->n_ + this->program_->slack_vars_;
    const std::size_t nnz = static_cast<std::size_t>(this->kkt_.nonZeros());
    this->hess_slots_.reserve(nnz);
    this->hess_rows_.reserve(nnz);
    this->hess_cols_.reserve(nnz);
    this->jac_slots_.reserve(nnz);
    this->jac_rows_.reserve(nnz);
    this->jac_cols_.reserve(nnz);

    const auto *outer = this->kkt_.outerIndexPtr();
    const auto *inner = this->kkt_.innerIndexPtr();
    for (hven::Index r = 0; r < this->kkt_.outerSize(); ++r) {
        for (hven::Index k = outer[r]; k < outer[r + 1]; ++k) {
            const hven::Index c = static_cast<hven::Index>(inner[k]);
            const hven::Index lo = std::min(r, c);
            const hven::Index hi = std::max(r, c);

            if (hi < this->n_) {
                this->hess_slots_.push_back(k);
                this->hess_rows_.push_back(hi);
                this->hess_cols_.push_back(lo);
            } else if (lo < this->n_ && hi >= cons_start) {
                this->jac_slots_.push_back(k);
                this->jac_rows_.push_back(hi - cons_start);
                this->jac_cols_.push_back(lo);
            }
        }
    }

    this->values_x_.setZero(this->n_);
    this->values_g_.setZero(this->me_ + this->mi_);
    this->first_order_x_.setZero(this->n_);
    this->first_order_grad_.setZero(this->n_);
    this->first_order_g_.setZero(this->me_ + this->mi_);
    this->jac_values_.setZero(static_cast<hven::Index>(this->jac_slots_.size()));
    this->fxe_scratch_.setZero(this->me_);
    this->fxi_scratch_.setZero(this->mi_);
    this->agx_scratch_.setZero(this->n_);
    this->zero_le_.setZero(this->me_);
    this->zero_li_.setZero(this->mi_);
    this->le_scratch_.setZero(this->me_);
    this->li_scratch_.setZero(this->mi_);
    this->hess_pgx_.setZero(this->n_);
    this->hess_agx_.setZero(this->n_);
    this->hess_fxe_.setZero(this->me_);
    this->hess_fxi_.setZero(this->mi_);
}

hven::NlpDimensions PiecesNlp::dimensions() const {
    return {this->n_, this->me_ + this->mi_, static_cast<hven::Index>(this->jac_slots_.size()),
            static_cast<hven::Index>(this->hess_slots_.size())};
}

void PiecesNlp::bounds(hven::VecRef x_lower, hven::VecRef x_upper, hven::VecRef g_lower,
                       hven::VecRef g_upper) const {
    // Every solve starts by reading the bounds, and the functions behind the
    // pieces may have changed since the last one.
    this->values_valid_ = false;
    this->first_order_valid_ = false;

    x_lower = this->x_lower_;
    x_upper = this->x_upper_;
    for (hven::Index i = 0; i < this->me_; ++i) {
        g_lower[i] = 0.0;
        g_upper[i] = 0.0;
    }
    for (hven::Index i = this->me_; i < this->me_ + this->mi_; ++i) {
        g_lower[i] = -hven::kInfinity;
        g_upper[i] = 0.0;
    }
}

double PiecesNlp::eval_f(hven::ConstVecRef x) const {
    this->values_at(x);
    return this->values_f_;
}

void PiecesNlp::eval_grad_f(hven::ConstVecRef x, hven::VecRef grad) const {
    this->first_order_at(x);
    grad = this->first_order_grad_;
}

void PiecesNlp::eval_g(hven::ConstVecRef x, hven::VecRef g) const {
    this->values_at(x);
    g = this->values_g_;
}

void PiecesNlp::jacobian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const {
    const std::size_t count = this->jac_rows_.size();
    for (std::size_t i = 0; i < count; ++i) {
        const hven::Index slot = static_cast<hven::Index>(i);
        rows[slot] = this->jac_rows_[i];
        cols[slot] = this->jac_cols_[i];
    }
}

void PiecesNlp::eval_jacobian(hven::ConstVecRef x, hven::VecRef values) const {
    this->first_order_at(x);
    values = this->jac_values_;
}

void PiecesNlp::hessian_structure(hven::IndexVecRef rows, hven::IndexVecRef cols) const {
    const std::size_t count = this->hess_rows_.size();
    for (std::size_t i = 0; i < count; ++i) {
        const hven::Index slot = static_cast<hven::Index>(i);
        rows[slot] = this->hess_rows_[i];
        cols[slot] = this->hess_cols_[i];
    }
}

void PiecesNlp::eval_hessian(hven::ConstVecRef x, double obj_factor, hven::ConstVecRef lambda,
                             hven::VecRef values) const {
    if (x.size() != this->n_) {
        throw std::invalid_argument(fmt::format(
            "PiecesNlp::eval_hessian: x has {0} entries, expected {1}", x.size(), this->n_));
    }

    if (this->me_ > 0) {
        this->le_scratch_ = lambda.head(this->me_);
    }
    if (this->mi_ > 0) {
        this->li_scratch_ = lambda.tail(this->mi_);
    }

    this->prepare_assembly();
    double value = 0.0;
    this->hess_pgx_.setZero();
    this->hess_agx_.setZero();
    this->hess_fxe_.setZero();
    this->hess_fxi_.setZero();
    this->program_->eval_kkt(obj_factor, x, this->le_scratch_, this->li_scratch_, value,
                             this->hess_pgx_, this->hess_agx_, this->hess_fxe_, this->hess_fxi_,
                             this->kkt_);

    const double *kkt_values = this->kkt_.valuePtr();
    const std::size_t count = this->hess_slots_.size();
    for (std::size_t i = 0; i < count; ++i) {
        values[static_cast<hven::Index>(i)] = kkt_values[this->hess_slots_[i]];
    }
}

std::string PiecesNlp::name() const { return "tycho transcription"; }

void PiecesNlp::prepare_assembly() const {
    std::fill_n(this->kkt_.valuePtr(), this->kkt_.nonZeros(), 0.0);
    this->program_->set_primal_diags(0.0);
    this->program_->set_slack_diags(0.0);
    this->program_->set_e_pivots(0.0);
    this->program_->set_i_pivots(0.0);
}

void PiecesNlp::values_at(hven::ConstVecRef x) const {
    if (x.size() != this->n_) {
        throw std::invalid_argument(fmt::format(
            "PiecesNlp::values_at: x has {0} entries, expected {1}", x.size(), this->n_));
    }
    if (this->values_valid_ && (this->values_x_.array() == x.array()).all()) {
        return;
    }

    this->values_valid_ = false;
    this->values_x_ = x;
    this->values_f_ = 0.0;
    this->fxe_scratch_.setZero();
    this->fxi_scratch_.setZero();
    this->program_->eval_occ(1.0, this->values_x_, this->values_f_, this->fxe_scratch_,
                             this->fxi_scratch_);

    this->values_g_.head(this->me_) = this->fxe_scratch_;
    this->values_g_.tail(this->mi_) = this->fxi_scratch_;
    this->values_valid_ = true;
}

void PiecesNlp::first_order_at(hven::ConstVecRef x) const {
    if (x.size() != this->n_) {
        throw std::invalid_argument(fmt::format(
            "PiecesNlp::first_order_at: x has {0} entries, expected {1}", x.size(), this->n_));
    }
    if (this->first_order_valid_ && (this->first_order_x_.array() == x.array()).all()) {
        this->values_x_ = this->first_order_x_;
        this->values_f_ = this->first_order_f_;
        this->values_g_ = this->first_order_g_;
        this->values_valid_ = true;
        return;
    }

    this->first_order_valid_ = false;
    this->first_order_x_ = x;
    this->first_order_f_ = 0.0;
    this->first_order_grad_.setZero();
    this->fxe_scratch_.setZero();
    this->fxi_scratch_.setZero();
    this->agx_scratch_.setZero();
    this->prepare_assembly();
    this->program_->eval_aug(1.0, this->first_order_x_, this->zero_le_, this->zero_li_,
                             this->first_order_f_, this->first_order_grad_, this->agx_scratch_,
                             this->fxe_scratch_, this->fxi_scratch_, this->kkt_);

    this->first_order_g_.head(this->me_) = this->fxe_scratch_;
    this->first_order_g_.tail(this->mi_) = this->fxi_scratch_;

    const double *kkt_values = this->kkt_.valuePtr();
    const std::size_t count = this->jac_slots_.size();
    for (std::size_t i = 0; i < count; ++i) {
        this->jac_values_[static_cast<hven::Index>(i)] = kkt_values[this->jac_slots_[i]];
    }

    this->first_order_valid_ = true;
    this->values_x_ = this->first_order_x_;
    this->values_f_ = this->first_order_f_;
    this->values_g_ = this->first_order_g_;
    this->values_valid_ = true;
}

} // namespace

std::shared_ptr<hven::Nlp> make_pieces_nlp(const hven::AssemblyDeclaration &declaration) {
    return std::make_shared<PiecesNlp>(declaration);
}

} // namespace tycho::solvers
