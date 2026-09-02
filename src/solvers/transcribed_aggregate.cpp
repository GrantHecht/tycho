// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================

#include "tycho/detail/solvers_vf/transcribed_aggregate.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

#include <fmt/format.h>

namespace tycho::solvers {

namespace {

/// The request's flags, by name, so a refusal says which shape was asked for
/// rather than which bit pattern.
std::string request_shape_name(hven::solvers::EvalRequest request) {
    using hven::solvers::EvalRequest;
    struct Flag {
        EvalRequest bit_;
        const char *name_;
    };
    static constexpr Flag kFlags[] = {
        {EvalRequest::kObjectiveValue, "objective value"},
        {EvalRequest::kObjectiveGradient, "objective gradient"},
        {EvalRequest::kObjectiveHessian, "objective Hessian"},
        {EvalRequest::kConstraintValues, "constraint values"},
        {EvalRequest::kConstraintAdjointGradient, "constraint adjoint gradient"},
        {EvalRequest::kConstraintJacobian, "constraint Jacobian"},
        {EvalRequest::kConstraintAdjointHessian, "constraint adjoint Hessian"},
    };

    std::string named;
    for (const Flag &flag : kFlags) {
        if (hven::solvers::has_request(request, flag.bit_)) {
            if (!named.empty()) {
                named += " + ";
            }
            named += flag.name_;
        }
    }
    if (named.empty()) {
        named = "no output";
    }
    return fmt::format("{0} (flags 0x{1:x})", named, static_cast<std::uint32_t>(request));
}

} // namespace

TranscribedAggregate::TranscribedAggregate(std::shared_ptr<NonLinearProgram> host)
    : host_(std::move(host)) {
    if (this->host_ == nullptr) {
        throw std::invalid_argument("TranscribedAggregate: the program handle must not be null");
    }
}

int TranscribedAggregate::negotiate_partition_count(int requested) {
    // Re-laying a reduced program into a different claim structure leaves it
    // with no declaration-space stream: the slots it would lay name coordinates
    // in the reduced space, and there is nothing to restate them from. The
    // program would serve the re-lay and drop the stream; this view refuses
    // first, so a refused call leaves the program's partition count, structure
    // epoch, and solver binding exactly as they were.
    if (this->host_->is_reduced()) {
        throw std::invalid_argument(
            "TranscribedAggregate: the program's fixed-variable treatment has eliminated "
            "variables, so negotiating a partition count would re-lay it into a claim structure "
            "it cannot state in declaration space. Negotiate partitions before configuring a "
            "fixed-variable treatment, or switch to a treatment that eliminates nothing first");
    }
    return this->host_->negotiate_partition_count(requested);
}

int TranscribedAggregate::kkt_dimension() const {
    // The program's own dimensions rather than its declaration's. They are the
    // same three numbers -- the declaration reports what was laid -- and reading
    // them here keeps the call from copying the master piece lists into the
    // declaration cache for the sake of three integers.
    const NonLinearProgram &host = *this->host_;
    return host.primal_vars_ + host.equal_cons_ + host.inequal_cons_;
}

Eigen::Ref<const Eigen::VectorXi> TranscribedAggregate::kkt_claim_rows() const {
    return this->host_->kkt_claim_rows();
}

Eigen::Ref<const Eigen::VectorXi> TranscribedAggregate::kkt_claim_cols() const {
    return this->host_->kkt_claim_cols();
}

hven::solvers::ClaimBlock TranscribedAggregate::hessian_claims() const {
    return this->host_->hessian_claims();
}

hven::solvers::ClaimBlock TranscribedAggregate::equality_jacobian_claims() const {
    return this->host_->equality_jacobian_claims();
}

hven::solvers::ClaimBlock TranscribedAggregate::inequality_jacobian_claims() const {
    return this->host_->inequality_jacobian_claims();
}

Eigen::Ref<const Eigen::VectorXi> TranscribedAggregate::objective_gradient_claim_rows() const {
    return this->host_->objective_gradient_claim_rows();
}

Eigen::Ref<const Eigen::VectorXi> TranscribedAggregate::hessian_claim_partition_offsets() const {
    return this->host_->hessian_claim_partition_offsets();
}

Eigen::Ref<const Eigen::VectorXi>
TranscribedAggregate::equality_jacobian_claim_partition_offsets() const {
    return this->host_->equality_jacobian_claim_partition_offsets();
}

Eigen::Ref<const Eigen::VectorXi>
TranscribedAggregate::inequality_jacobian_claim_partition_offsets() const {
    return this->host_->inequality_jacobian_claim_partition_offsets();
}

void TranscribedAggregate::assemble_impl(const hven::solvers::CandidatePoint &point,
                                         hven::solvers::EvalRequest request,
                                         hven::solvers::KktScatterView kkt,
                                         hven::solvers::RhsScatterView rhs) {
    static_cast<void>(point);
    static_cast<void>(kkt);
    static_cast<void>(rhs);
    throw std::invalid_argument(fmt::format(
        "TranscribedAggregate: an assembly of shape {0} was asked for against a destination the "
        "caller laid, and this view cannot fill one: the program behind it binds the KKT value "
        "array its location tables address, so a fill can only land there. Assemble through that "
        "program, or consume its claim stream and wait on the engine-side path that fills a "
        "foreign destination",
        request_shape_name(request)));
}

void TranscribedAggregate::evaluate_candidate_values_impl(
    const hven::solvers::CandidatePoint &point, hven::solvers::CandidateValues out) {
    this->host_->evaluate_candidate_values(point, out);
}

void TranscribedAggregate::evaluate_candidate_first_order_impl(
    const hven::solvers::CandidatePoint &point, hven::solvers::CandidateFirstOrder out) {
    this->host_->evaluate_candidate_first_order(point, out);
}

} // namespace tycho::solvers
