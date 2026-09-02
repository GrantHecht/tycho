// =============================================================================
// Tycho (Copyright 2026-present Grant R. Hecht, Apache 2.0 — see LICENSE.txt)
// =============================================================================
//
// The transcribed problem, published as a claim-stream-bearing model provider.
//
// A transcription declares pieces and lays them out on the solver program that
// runs them. That program lays its claim slots, restates them into the claim
// convention -- the square assembled space, n + me + mi on a side, laid
// [primal | equality rows | inequality rows], with the Lagrangian Hessian on
// the upper triangle, an equality Jacobian claim at (n + r, c) and an
// inequality Jacobian claim at (n + me + r, c), no slack block -- and publishes
// views of the result. This class is that program seen through the provider
// interface: it forwards the views, the declaration, the epochs and the
// candidate evaluations, and adds nothing of its own beyond the assembled
// dimension and the per-domain partition offsets.
//
// WHY IT WRAPS THE PROGRAM RATHER THAN REPLACING IT. The interior-point engine
// consumes the transcribed problem through that program, and the program binds
// the KKT destination its location tables address. Widening the engine to
// consume a foreign aggregate is separate work; until it lands, the program is
// the host the engine evaluates through, and this class is the structural view
// beside it.

#pragma once

#include <memory>

#include <Eigen/Core>

#include <hven/model/claim_stream_source.h>
#include <hven/model/non_linear_program.h>

#include "tycho/detail/hven_namespaces.h"

namespace tycho::solvers {

/// @brief The claim stream of a transcribed problem, over the program that
///        lays it.
///
/// STREAM SHAPE. The program claims serially, one partition at a time in
/// partition-index order, and never from a worker thread. The published stream
/// keeps that order and groups it: the Lagrangian Hessian's slots first, then
/// the equality Jacobian's, then the inequality Jacobian's, each one contiguous
/// run, partition-major within a run. The stream is therefore a pure function
/// of the declaration and the adopted partition count, and a consumer may
/// address it as three runs.
///
/// WHAT A SLOT MEANS. One slot per stored matrix element one piece will sum
/// into -- not one slot per distinct coordinate. Two pieces contributing to one
/// coordinate hold two slots naming that coordinate, which is how a transcribed
/// problem's overlapping pieces compose. A consumer laying a destination from
/// this stream therefore maps slots onto coordinates rather than assuming the
/// map is injective.
///
/// VIEW VALIDITY. Every array returned here is the program's own storage, and
/// it is valid until the program's claim-stream epoch moves. That epoch moves
/// when the stream is rebuilt or dropped, and NOT on a re-lay that leaves the
/// declared claim structure standing: a fixed-variable treatment that
/// eliminates variables re-lays the program in a narrower space, and the
/// program keeps the declaration-space stream it published before, so a view
/// held across that re-lay stays valid. On a rebuild the storage a stale view
/// points at is superseded; on a DROP it is RELEASED, so the epoch read is
/// mandatory, not advisory, across any operation that can drop. A program
/// whose stream has been dropped -- re-laid while reduced AND with its
/// declared claim structure changed -- refuses from every stream accessor, in
/// its own words, until the next lay it can describe in declaration space
/// (a treatment that eliminates nothing, for instance) republishes it. A
/// program nothing has laid yet publishes nothing, and refuses the same way
/// until a lay happens. A program whose FIRST lay was refused while restating
/// its slots publishes nothing either, and refuses the same way until a lay
/// succeeds; a later re-lay that is refused the same way leaves the earlier
/// stream published under its unmoved epoch. The assembled dimension is
/// computed from the program's counts and never refuses. It is read from the
/// program's current declaration, so after a refused re-lay that changed the
/// declared dimensions it describes the new declaration while the retained
/// stream still describes the old one; the program reports that re-lay as not
/// having happened, and the next step is a lay that succeeds.
///
/// CONCURRENCY. The contract's posture applies unchanged -- one operation at a
/// time, structural mutation included -- and this view adds no thread safety of
/// its own.
class TranscribedAggregate final : public hven::solvers::ClaimStreamSource {
  public:
    /// @brief Builds the view over a program.
    /// @param host the program the transcription laid; must be non-null.
    /// @throws std::invalid_argument if @p host is null.
    explicit TranscribedAggregate(std::shared_ptr<NonLinearProgram> host);

    /// @brief The program this view publishes.
    const NonLinearProgram &host() const { return *this->host_; }

    /// @brief The declaration the program's structures were laid from.
    const hven::solvers::AggregateDeclaration &declaration() const override {
        return this->host_->declaration();
    }

    /// @brief Asks the program to adopt a partition count and returns what it
    ///        adopted.
    ///
    /// Adopting a count RE-LAYS the program, which resets the location table
    /// every scatter addresses; the claim stream is republished when the
    /// adopted count changes the declared claim structure, and retained when
    /// it does not. A consumer bound to the program's KKT destination is
    /// re-analysed against the new layout on its next solve.
    ///
    /// @param requested the partition count the caller wants.
    /// @return the adopted count.
    /// @throws std::invalid_argument if @p requested is below 1, or if the
    ///         program's fixed-variable treatment has eliminated variables --
    ///         re-laying a reduced program into a different claim structure
    ///         would leave it with no declaration-space stream to publish, so
    ///         the refusal is raised before the host is touched. Negotiate
    ///         partitions before configuring a fixed-variable treatment, or
    ///         switch to a treatment that eliminates nothing first. The
    ///         forwarded re-lay may itself refuse: std::invalid_argument when
    ///         the laid slots cannot be restated into the claim convention, a
    ///         piece's total claim count not being additive in its Jacobian
    ///         and Hessian flags included; std::logic_error when a domain's
    ///         laid claims overrun or fall short of its declared count.
    int negotiate_partition_count(int requested) override;

    /// @brief The program's evaluation thread budget.
    int evaluation_threads() const override { return this->host_->evaluation_threads(); }

    /// @brief Sets the program's evaluation thread budget.
    ///
    /// Threads and partitions carry no numeric relationship: a thread may serve
    /// several partitions, and the answer is the same at every reported count.
    /// The partition count decides the layout and the structural key; the
    /// thread budget decides only how many workers walk it.
    ///
    /// @param n the requested thread count.
    void set_evaluation_threads(int n) override { this->host_->set_evaluation_threads(n); }

    /// @brief The program's structural key.
    hven::solvers::ModelStructureKey model_structure_key() const override {
        return this->host_->model_structure_key();
    }

    /// @brief The program's structure epoch, which every re-lay that succeeds moves.
    hven::solvers::StructureEpoch structure_epoch() const override {
        return this->host_->structure_epoch();
    }

    /// @brief The program's claim-stream epoch, which only a rebuild or a drop
    ///        of the published stream moves.
    hven::solvers::StructureEpoch claim_stream_epoch() const override {
        return this->host_->claim_stream_epoch();
    }

    /// @brief The program's capabilities, unchanged: this view adds no
    ///        evaluation path of its own.
    hven::solvers::AggregateCapability capabilities() const override {
        return this->host_->capabilities();
    }

    /// @brief The program's identity probe at @p x.
    /// @param x the point to probe, in declaration space.
    hven::solvers::IdentityProbe probe_identity(hven::ConstVecRef x) override {
        return this->host_->probe_identity(x);
    }

    /// @brief Edge dimension of the assembled space the claims are stated in:
    ///        n + me + mi.
    int kkt_dimension() const;

    /// @brief Claim slot to assembled KKT row, in claim order.
    Eigen::Ref<const Eigen::VectorXi> kkt_claim_rows() const override;

    /// @brief Claim slot to assembled KKT column, in claim order.
    Eigen::Ref<const Eigen::VectorXi> kkt_claim_cols() const override;

    /// @brief The KKT claim slots the Lagrangian Hessian scatters through.
    hven::solvers::ClaimBlock hessian_claims() const override;

    /// @brief The KKT claim slots the equality Jacobian scatters through.
    hven::solvers::ClaimBlock equality_jacobian_claims() const override;

    /// @brief The KKT claim slots the inequality Jacobian scatters through.
    hven::solvers::ClaimBlock inequality_jacobian_claims() const override;

    /// @brief Claim slot to row of the objective-gradient arena.
    Eigen::Ref<const Eigen::VectorXi> objective_gradient_claim_rows() const override;

    /// @brief Where each partition's run sits inside the Hessian claim block:
    ///        entries [p] .. [p + 1], relative to the block's start, one more
    ///        entry than there are partitions.
    ///
    /// Not part of the claim-stream contract. Published because each domain's
    /// run is partition-major, so this table is the whole per-slot partition
    /// attribution in O(partitions) rather than O(slots), and a consumer that
    /// walks partitions can read it.
    Eigen::Ref<const Eigen::VectorXi> hessian_claim_partition_offsets() const;

    /// @brief The same table for the equality Jacobian claim block.
    Eigen::Ref<const Eigen::VectorXi> equality_jacobian_claim_partition_offsets() const;

    /// @brief The same table for the inequality Jacobian claim block.
    Eigen::Ref<const Eigen::VectorXi> inequality_jacobian_claim_partition_offsets() const;

  protected:
    /// @brief Refuses an assembly against a caller's own destination.
    ///
    /// The program behind this view binds the KKT value array its location
    /// tables address, so a fill can only land in that array; a destination the
    /// caller laid is not one this view can scatter into. Publishing the claim
    /// stream is what lets a consumer lay such a destination, and filling it
    /// waits on the engine-side work that consumes a foreign aggregate
    /// directly.
    ///
    /// @param point   the point, ignored.
    /// @param request the evaluation shape, named in the refusal.
    /// @param kkt     the KKT destination, ignored.
    /// @param rhs     the right-hand-side destinations, ignored.
    /// @throws std::invalid_argument always.
    void assemble_impl(const hven::solvers::CandidatePoint &point,
                       hven::solvers::EvalRequest request, hven::solvers::KktScatterView kkt,
                       hven::solvers::RhsScatterView rhs) override;

    /// @brief The program's own candidate values at @p point.
    ///
    /// Caller-owned storage indexed by declared identities, which is a space
    /// this view shares with the program: the call forwards unchanged.
    void evaluate_candidate_values_impl(const hven::solvers::CandidatePoint &point,
                                        hven::solvers::CandidateValues out) override;

    /// @brief The program's own first-order candidate evaluation at @p point.
    void evaluate_candidate_first_order_impl(const hven::solvers::CandidatePoint &point,
                                             hven::solvers::CandidateFirstOrder out) override;

  private:
    std::shared_ptr<NonLinearProgram> host_;
};

} // namespace tycho::solvers
