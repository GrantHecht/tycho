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

#include "tycho/detail/optimal_control/phase/optimal_control_problem.h"

#include "tycho/detail/solvers_vf/transcribed_problem.h"

#include "tycho/detail/vf/scaling/auto_scaling_utils.h"

#include <array>
#include <string>

using tycho::solvers::ConstraintFunction;
using tycho::solvers::ObjectiveFunction;
using tycho::vf::IOScaled;

Eigen::VectorXd tycho::oc::OptimalControlProblemBase::get_input_scale(
    LinkFlags lflag, Eigen::Vector<PhaseRegionFlags, -1> regs, std::vector<VectorXi> phases_to_link,
    std::vector<VectorXi> XtUVars, std::vector<VectorXi> OPVars, std::vector<VectorXi> SPVars,
    std::vector<VectorXi> LVars) const {

    // Input scales of one application of the link function.
    auto application_scale = [&](std::size_t appl) {
        std::vector<double> scales;
        if (appl < phases_to_link.size()) {
            for (int i = 0; i < phases_to_link[appl].size(); i++) {
                int pnum = phases_to_link[appl][i];
                VectorXd scale =
                    this->phases[pnum]->get_input_scale(regs[i], XtUVars[i], OPVars[i], SPVars[i]);
                scales.insert(scales.end(), scale.data(), scale.data() + scale.size());
            }
        }
        if (appl < LVars.size()) {
            bool scale_link_params = this->auto_scaling_ && this->lp_units_.size() > 0;
            for (int i = 0; i < LVars[appl].size(); i++) {
                scales.push_back(scale_link_params ? this->lp_units_[LVars[appl][i]] : 1.0);
            }
        }
        return scales;
    };

    std::vector<double> first = application_scale(0);
    // The function is wrapped once for all its applications, so they must share their scales.
    std::size_t num_appl = std::max(phases_to_link.size(), LVars.size());
    for (std::size_t appl = 1; appl < num_appl; appl++) {
        if (application_scale(appl) != first) {
            throw std::invalid_argument(fmt::format(
                "Automatic scaling: application {} of a link function has other units than its "
                "first application. Add one link function for each set of units.",
                appl));
        }
    }

    return Eigen::Map<const VectorXd>(first.data(), Eigen::Index(first.size()));
}

std::vector<Eigen::VectorXd> tycho::oc::OptimalControlProblemBase::get_test_inputs(
    LinkFlags lflag, Eigen::Vector<PhaseRegionFlags, -1> regs, std::vector<VectorXi> phases_to_link,
    std::vector<VectorXi> XtUVars, std::vector<VectorXi> OPVars, std::vector<VectorXi> SPVars,
    std::vector<VectorXi> LVars) {

    int nappl = std::max(phases_to_link.size(), LVars.size());

    std::vector<Eigen::VectorXd> test_inputs;

    for (int j = 0; j < nappl; j++) {
        int size = 0;

        std::vector<VectorXd> inputs;

        for (int i = 0; i < phases_to_link[j].size(); i++) {

            int pnum = phases_to_link[j][i];
            auto flag = regs[i];
            auto XtUV = XtUVars[i];
            auto OPV = OPVars[i];
            auto SPV = SPVars[i];

            this->phases[pnum]->check_trajectory(pnum);
            VectorXd input = this->phases[pnum]->get_test_inputs(flag, XtUV, OPV, SPV)[0];
            inputs.push_back(input);
            size += input.size();
        }

        VectorXd linput(LVars[j].size());
        bool scale_link_params = this->auto_scaling_ && this->lp_units_.size() > 0;
        for (int i = 0; i < LVars[j].size(); i++) {
            double value = this->active_link_params_[LVars[j][i]];
            linput[i] = scale_link_params ? value / this->lp_units_[LVars[j][i]] : value;
            size++;
        }
        inputs.push_back(linput);

        VectorXd test_input(size);

        int start = 0;

        for (int i = 0; i < inputs.size(); i++) {
            size = inputs[i].size();
            test_input.segment(start, size) = inputs[i];
            start += size;
        }

        test_inputs.push_back(test_input);
    }

    return test_inputs;
}

void tycho::oc::OptimalControlProblemBase::transcribe_phases(
    tycho::solvers::TranscriptionDeclaration &declaration) {

    for (int i = 0; i < this->phases.size(); i++) {
        this->phases[i]->check_trajectory(i);
    }

    if (this->phases.size() > 0) {

        this->num_phase_vars_.resize(this->phases.size());
        this->num_phase_eq_cons_.resize(this->phases.size());
        this->num_phase_iq_cons_.resize(this->phases.size());

        for (int i = 0; i < this->phases.size(); i++) {
            this->phases[i]->num_partitions_ = this->num_partitions_;
            this->phases[i]->init_indexing();
            this->num_phase_vars_[i] = this->phases[i]->indexer_.num_phase_vars_;
        }

        this->phases[0]->transcribe_phase(0, 0, 0, declaration, 0);
        this->num_phase_eq_cons_[0] = this->phases[0]->indexer_.num_phase_eq_cons_;
        this->num_phase_iq_cons_[0] = this->phases[0]->indexer_.num_phase_iq_cons_;

        for (int i = 1; i < this->phases.size(); i++) {
            int Vstart = this->num_phase_vars_.segment(0, i).sum();
            int Estart = this->num_phase_eq_cons_.segment(0, i).sum();
            int Istart = this->num_phase_iq_cons_.segment(0, i).sum();

            this->phases[i]->transcribe_phase(Vstart, Estart, Istart, declaration, i);
            this->num_phase_eq_cons_[i] = this->phases[i]->indexer_.num_phase_eq_cons_;
            this->num_phase_iq_cons_[i] = this->phases[i]->indexer_.num_phase_iq_cons_;
        }

    } else {

        this->num_phase_vars_.resize(1);
        this->num_phase_eq_cons_.resize(1);
        this->num_phase_iq_cons_.resize(1);

        this->num_phase_vars_[0] = 0;
        this->num_phase_eq_cons_[0] = 0;
        this->num_phase_iq_cons_[0] = 0;
    }
}

void tycho::oc::OptimalControlProblemBase::check_functions() {
    /*
    Loops through all user defined functions and checks that they do not
    reference non-existent variables. Should be run prior to any transcribing any
    problem functions. First checks each phase, then all link functions.
    */

    for (int i = 0; i < this->phases.size(); i++) {
        this->phases[i]->check_functions(i);
    }

    auto CheckFunc = [&](std::string type, auto &func) {
        for (int i = 0; i < func.phases_to_link_.size(); i++) {
            for (int j = 0; j < func.phases_to_link_[i].size(); j++) {
                int pnum = func.phases_to_link_[i][j];
                if (pnum >= this->phases.size() || pnum < 0) {
                    throw std::invalid_argument(
                        fmt::format("Transcription Error!!!\n"
                                    "{0:} references non-existant phase:{1:}\n"
                                    " Function Storage Index:{2:}\n"
                                    " Function Name:{3:}\n",
                                    type, pnum, func.storage_index_, func.func_.name()));
                }

                if (func.xtu_vars_[j].size() > 0) {
                    if (func.xtu_vars_[j].maxCoeff() >= this->phase(pnum)->xtu_p_vars() ||
                        func.xtu_vars_[j].minCoeff() < 0) {

                        throw std::invalid_argument(fmt::format(
                            "Transcription Error!!!\n"
                            "{0:} function state variable indices out of bounds in phase:{1:}\n"
                            " Function Storage Index:{2:}\n"
                            " Function Name:{3:}\n",
                            type, pnum, func.storage_index_, func.func_.name()));
                    }
                }
                if (func.op_vars_[j].size() > 0) {
                    if (func.op_vars_[j].maxCoeff() >= this->phase(pnum)->p_vars() ||
                        func.op_vars_[j].minCoeff() < 0) {

                        throw std::invalid_argument(fmt::format(
                            "Transcription Error!!!\n"
                            "{0:} function ODE Param variable indices out of bounds in phase:{1:}\n"
                            " Function Storage Index:{2:}\n"
                            " Function Name:{3:}\n",
                            type, pnum, func.storage_index_, func.func_.name()));
                    }
                }
                if (func.sp_vars_[j].size() > 0) {
                    if (func.sp_vars_[j].maxCoeff() >= this->phase(pnum)->num_stat_params_ ||
                        func.sp_vars_[j].minCoeff() < 0) {
                        throw std::invalid_argument(fmt::format(
                            "Transcription Error!!!\n"
                            "{0:} function Static Param variable indices out of bounds in "
                            "phase:{1:}\n"
                            " Function Storage Index:{2:}\n"
                            " Function Name:{3:}\n",
                            type, pnum, func.storage_index_, func.func_.name()));
                    }
                }
            }
        }

        for (int i = 0; i < func.link_params_.size(); i++) {
            if (func.link_params_[i].size() > 0) {

                if (func.link_params_[i].maxCoeff() >= this->num_link_params_ ||
                    func.link_params_[i].minCoeff() < 0) {

                    throw std::invalid_argument(
                        fmt::format("Transcription Error!!!\n"
                                    "{0:} function link parameter variable indices out of bounds\n"
                                    " Function Storage Index:{1:}\n"
                                    " Function Name:{2:}\n",
                                    type, func.storage_index_, func.func_.name()));
                }
            }
        }
    };

    std::string eq = "Link Equality constraint";
    std::string iq = "Link Inequality constraint";
    std::string obj = "Link Objective";

    for (auto &[key, f] : this->link_equalities_)
        CheckFunc(eq, f);
    for (auto &[key, f] : this->link_inequalities_)
        CheckFunc(iq, f);
    for (auto &[key, f] : this->link_objectives_)
        CheckFunc(obj, f);
}

void tycho::oc::OptimalControlProblemBase::transcribe_links(
    tycho::solvers::TranscriptionDeclaration &declaration) {

    int NextEq = this->num_phase_eq_cons_.sum();
    int NextIq = this->num_phase_iq_cons_.sum();

    int LinkVarStart = this->num_phase_vars_.sum();
    this->link_param_locs_.resize(this->num_link_params_);
    for (int i = 0; i < this->num_link_params_; i++) {
        this->link_param_locs_[i] = LinkVarStart + i;
    }

    this->start_obj_ = declaration.objective_count();
    this->start_eq_ = declaration.equality_count();
    this->start_iq_ = declaration.inequality_count();
    this->num_eq_funs_ = 0;
    this->num_iq_funs_ = 0;
    this->num_obj_funs_ = 0;
    for (auto &[key, Eq] : this->link_equalities_) {
        auto VC = this->make_link_Vindex_Cindex(
            Eq.link_flag_, Eq.phase_reg_flags_, Eq.phases_to_link_, Eq.xtu_vars_, Eq.op_vars_,
            Eq.sp_vars_, Eq.link_params_, Eq.func_.output_rows(), NextEq);

        auto Func = this->scaled_link_function(Eq);

        Eq.global_index_ = declaration.add_equality(ConstraintFunction(Func, VC[0], VC[1]),
                                                    ThreadingFlags::kByApplication);
        this->num_eq_funs_++;
    }
    for (auto &[key, Iq] : this->link_inequalities_) {
        auto VC = this->make_link_Vindex_Cindex(
            Iq.link_flag_, Iq.phase_reg_flags_, Iq.phases_to_link_, Iq.xtu_vars_, Iq.op_vars_,
            Iq.sp_vars_, Iq.link_params_, Iq.func_.output_rows(), NextIq);

        auto Func = this->scaled_link_function(Iq);

        Iq.global_index_ = declaration.add_inequality(ConstraintFunction(Func, VC[0], VC[1]),
                                                      ThreadingFlags::kByApplication);
        this->num_iq_funs_++;
    }
    for (auto &[key, Ob] : this->link_objectives_) {
        int dummy = 0;
        auto VC = this->make_link_Vindex_Cindex(
            Ob.link_flag_, Ob.phase_reg_flags_, Ob.phases_to_link_, Ob.xtu_vars_, Ob.op_vars_,
            Ob.sp_vars_, Ob.link_params_, Ob.func_.output_rows(), dummy);

        auto Func = this->scaled_link_function(Ob);

        Ob.global_index_ = declaration.add_objective(ObjectiveFunction(Func, VC[0]),
                                                     ThreadingFlags::kByApplication);

        this->num_obj_funs_++;
    }

    this->num_link_eq_cons_ = NextEq - this->num_phase_eq_cons_.sum();
    this->num_link_iq_cons_ = NextIq - this->num_phase_iq_cons_.sum();
}

void tycho::oc::OptimalControlProblemBase::calc_auto_scales() {
    for (int i = 0; i < this->phases.size(); i++) {
        this->phases[i]->check_trajectory(i);
    }
    for (int i = 0; i < this->phases.size(); i++) {
        if (this->phases[i]->auto_scaling_) {
            this->phases[i]->calc_auto_scales();
        }
    }

    auto calc_impl = [&](auto &funcmap) {
        if (!this->auto_scaling_) {
            return;
        }
        for (auto &[key, func] : funcmap) {
            if (func.scale_mode_ == ScaleModes::AUTO) {
                VectorXd input_scales = this->get_input_scale(
                    func.link_flag_, func.phase_reg_flags_, func.phases_to_link_, func.xtu_vars_,
                    func.op_vars_, func.sp_vars_, func.link_params_);
                std::vector<VectorXd> test_inputs = this->get_test_inputs(
                    func.link_flag_, func.phase_reg_flags_, func.phases_to_link_, func.xtu_vars_,
                    func.op_vars_, func.sp_vars_, func.link_params_);
                VectorXd output_scales =
                    calc_jacobian_row_scales(func.func_, input_scales, test_inputs);
                func.output_scales_ = output_scales;
            } else {
            }
        }
    };

    calc_impl(this->link_equalities_);
    calc_impl(this->link_inequalities_);
    calc_impl(this->link_objectives_);
}

std::vector<double> tycho::oc::OptimalControlProblemBase::get_objective_scales() {
    std::vector<double> scales;
    if (this->auto_scaling_) {
        for (auto &[key, obj] : this->link_objectives_) {
            if (obj.scale_mode_ == ScaleModes::AUTO) {
                scales.push_back(obj.output_scales_[0]);
            }
        }
    }
    for (auto phase : this->phases) {
        if (!phase->auto_scaling_) {
            continue;
        }
        auto pscales = phase->get_objective_scales();

        for (auto s : pscales) {
            scales.push_back(s);
        }
    }
    return scales;
}

void tycho::oc::OptimalControlProblemBase::update_objective_scales(double scale) {
    if (this->auto_scaling_) {
        for (auto &[key, obj] : this->link_objectives_) {
            if (obj.scale_mode_ == ScaleModes::AUTO) {
                obj.output_scales_[0] = scale;
            }
        }
    }
    for (auto phase : this->phases) {
        if (phase->auto_scaling_) {
            phase->update_objective_scales(scale);
        }
    }
}

double tycho::oc::OptimalControlProblemBase::objective_in_caller_scale(
    double solver_value, const Eigen::VectorXd &x, std::string *error_note) const {
    if (this->problem_ == nullptr) {
        return solver_value;
    }
    const hven::AssemblyDeclaration &declaration = this->problem_->declaration();
    std::vector<double> piece_scales(declaration.objectives.size(), 1.0);
    auto record = [&](int global_index, double scale) {
        if (global_index >= 0 && global_index < static_cast<int>(piece_scales.size())) {
            piece_scales[global_index] = scale;
        }
    };
    for (const auto &[key, obj] : this->link_objectives_) {
        record(obj.global_index_, this->link_output_scales(obj)[0]);
    }
    for (const auto &phase : this->phases) {
        phase->fill_objective_piece_scales(piece_scales);
    }
    return BackendProblemBase::rescale_objective(solver_value, x, declaration, piece_scales,
                                                 error_note);
}

void tycho::oc::OptimalControlProblemBase::transcribe(bool showstats, bool showfuns) {

    for (int i = 0; i < this->phases.size(); i++) {
        this->phases[i]->check_trajectory(i);
    }

    // The new problem is committed only after the whole transcription succeeds.
    // Because transcribe_phases rewrites the per-phase row counts in place, the
    // stored constraint values and multipliers are invalidated before it runs:
    // a refusal part-way must not leave them readable under a new layout.
    check_functions();
    bool any_phase_auto_scaling = false;
    for (auto &phase : this->phases) {
        if (phase->auto_scaling_) {
            any_phase_auto_scaling = true;
            break;
        }
    }
    if (this->auto_scaling_ || any_phase_auto_scaling) {
        this->calc_auto_scales();
        if (this->sync_objective_scales_) {
            // One factor for every automatically scaled objective of the problem, so their
            // weights against each other stay as given: the mean of the separate factors.
            // Objectives of a phase, or links of a problem, whose flag is off are not
            // scaled; with such an objective in AUTO mode the common factor is 1.
            bool unscaled_objective = false;
            if (!this->auto_scaling_) {
                for (auto &[key, obj] : this->link_objectives_) {
                    unscaled_objective |= obj.scale_mode_ == ScaleModes::AUTO;
                }
            }
            for (auto &phase : this->phases) {
                // Lists the phase's objectives in AUTO mode, whatever its flag is.
                unscaled_objective |=
                    !phase->auto_scaling_ && !phase->get_objective_scales().empty();
            }
            auto objscales = this->get_objective_scales();
            if (objscales.size() > 0) {
                double common_scale = 1.0;
                if (!unscaled_objective) {
                    common_scale = std::accumulate(objscales.begin(), objscales.end(), 0.0) /
                                   double(objscales.size());
                }
                this->update_objective_scales(common_scale);
            }
        }
    }

    TranscriptionDeclaration declaration(this->num_partitions_);
    // Both this problem's view of the declaration and every phase indexer's are
    // cleared however this call ends: the declaration is a local, and a refusal
    // below must not leave either naming storage that is gone.
    tycho::solvers::DeclarationBinding binding(this->declaration_, declaration);
    struct PhaseIndexerRelease {
        std::vector<std::shared_ptr<ODEPhaseBase>> *phases_;
        ~PhaseIndexerRelease() {
            for (auto &phase : *this->phases_) {
                phase->indexer_.end_indexing();
            }
        }
    } release{&this->phases};

    this->invalidate_post_opt_info();
    for (auto &phase : this->phases) {
        phase->invalidate_post_opt_info();
    }
    this->transcribe_phases(declaration);
    this->transcribe_links(declaration);

    this->num_prob_vars_ = this->num_phase_vars_.sum() + this->num_link_params_;
    this->num_prob_eq_cons_ = this->num_phase_eq_cons_.sum() + this->num_link_eq_cons_;
    this->num_prob_iq_cons_ = this->num_phase_iq_cons_.sum() + this->num_link_iq_cons_;
    if (showstats)
        this->print_stats(showfuns);
    auto problem =
        declaration.lay(this->num_prob_vars_, this->num_prob_eq_cons_, this->num_prob_iq_cons_);
    for (auto &phase : this->phases) {
        phase->indexer_.problem_ = problem;
    }
    this->problem_ = std::move(problem);

    //////DO NOT GET RID OF THIS!!!!!!//
    this->do_transcription_ = false;
}

tycho::solvers::AmrLoopOutcome
tycho::oc::OptimalControlProblemBase::run_adaptive_mesh(EngineRef engine, Mode mode,
                                                        SolveResult &r) {
    this->init_meshs();
    // The mesh-loop mechanics (stage bookkeeping, the re-transcription gate,
    // warm seeding, the banner/timer) live once in
    // BackendProblemBase::run_amr_loop(); only the mesh-representation-
    // specific pieces are supplied here.
    BackendProblemBase::AmrLoopHooks hooks;
    hooks.init_mesh = [this]() { this->init_meshs(); };
    hooks.mesh_converged = [this](int) { return this->check_meshs(this->print_mesh_info_); };
    hooks.update_mesh = [this]() { this->update_meshs(this->print_mesh_info_); };
    hooks.print_iteration = [this](int iter) { this->print_meshs(iter); };
    hooks.converged_message = "All Meshes Converged";
    hooks.not_converged_message = "All Meshes Not Converged";

    return this->run_amr_loop(engine, mode, r, this->mesh_abort_status_, this->max_mesh_iters_,
                              this->solve_only_first_, this->print_mesh_info_, hooks);
}

void tycho::oc::OptimalControlProblemBase::print_stats(bool showfuns) {
    using std::cout;
    using std::endl;
    cout << "Problem Statistics" << endl << endl;

    cout << "# Variables:    " << num_prob_vars_ << endl;
    cout << "# equal_cons_:    " << num_prob_eq_cons_ << endl;
    cout << "# InEqualCons:  " << num_prob_iq_cons_ << endl;
    cout << "# Phases:       " << this->phases.size() << endl << endl;

    for (int i = 0; i < this->phases.size(); i++) {
        cout << "____________________________________________________________" << endl << endl;
        cout << "Phase: " << i << " Statistics" << endl << endl;
        this->phases[i]->indexer_.print_stats(showfuns);
        cout << "____________________________________________________________" << endl << endl;
    }

    cout << "____________________________________________________________" << endl << endl;
    cout << "Link Statistics" << endl << endl;
    cout << "# Link Params:    " << num_link_params_ << endl;
    cout << "# Link equal_cons_:    " << num_link_eq_cons_ << endl;
    cout << "# Link InEqualCons:  " << num_link_iq_cons_ << endl;

    cout << "____________________________________________________________" << endl << endl;

    if (showfuns) {
        cout << "Objective Functions" << endl << endl;
        cout << "____________________________________________________________" << endl << endl;
        for (int i = 0; i < this->num_obj_funs_; i++) {
            cout << "************************************************************" << endl << endl;
            const int index = this->start_obj_ + i;
            if (this->declaration_ != nullptr) {
                tycho::solvers::print_piece(this->declaration_->objective(index));
            } else if (this->problem_ != nullptr &&
                       index < int(this->problem_->declaration().objectives.size())) {
                tycho::solvers::print_piece(this->problem_->declaration().objectives[index]);
            }
        }
        cout << "Equality Constraints" << endl << endl;
        cout << "____________________________________________________________" << endl << endl;
        for (int i = 0; i < this->num_eq_funs_; i++) {
            cout << "************************************************************" << endl << endl;
            const int index = this->start_eq_ + i;
            if (this->declaration_ != nullptr) {
                tycho::solvers::print_piece(this->declaration_->equality(index));
            } else if (this->problem_ != nullptr &&
                       index < int(this->problem_->declaration().equality_constraints.size())) {
                tycho::solvers::print_piece(
                    this->problem_->declaration().equality_constraints[index]);
            }
        }
        cout << "Inequality Constraints" << endl << endl;
        cout << "____________________________________________________________" << endl << endl;
        for (int i = 0; i < this->num_iq_funs_; i++) {
            cout << "************************************************************" << endl << endl;
            const int index = this->start_iq_ + i;
            if (this->declaration_ != nullptr) {
                tycho::solvers::print_piece(this->declaration_->inequality(index));
            } else if (this->problem_ != nullptr &&
                       index < int(this->problem_->declaration().inequality_constraints.size())) {
                tycho::solvers::print_piece(
                    this->problem_->declaration().inequality_constraints[index]);
            }
        }
    }
}

std::array<Eigen::MatrixXi, 2> tycho::oc::OptimalControlProblemBase::make_link_Vindex_Cindex(
    LinkFlags Reg, const Eigen::Matrix<PhaseRegionFlags, -1, 1> &PhaseRegs,
    const std::vector<Eigen::VectorXi> &PTL, const std::vector<Eigen::VectorXi> &xtv,
    const std::vector<Eigen::VectorXi> &opv, const std::vector<Eigen::VectorXi> &spv,
    const std::vector<Eigen::VectorXi> &lv, int orows, int &NextCLoc) const {
    using std::cout;
    using std::endl;
    MatrixXi v_index_;
    MatrixXi c_index_;

    switch (Reg) {
    case LinkFlags::PathToPath: {

        int cols = 0;
        std::vector<MatrixXi> vtemps(PTL.size());
        std::vector<MatrixXi> vtemps2(PhaseRegs.size());

        int irows = 0;
        int lprows = 0;
        for (int i = 0; i < PTL.size(); i++) {
            int sz = 0;
            irows = 0;

            for (int j = 0; j < PhaseRegs.size(); j++) {
                auto VinTemp = this->phases[PTL[i][j]]->indexer_.make_Vindex_Cindex(
                    PhaseRegs[j], xtv[j], opv[j], spv[j], 1)[0];
                vtemps2[j] = VinTemp;
                irows += VinTemp.rows();
                if (j == 0)
                    sz = VinTemp.cols();
                else {
                    if (sz != VinTemp.cols()) {
                        throw std::invalid_argument("Phases cannot be linked path to path");
                    }
                }
            }
            cols += sz;

            // Append this application's link-param rows (dropped pre-fix — see OC
            // review §1.10b): every column (path node) of a PathToPath application
            // shares the same link-param rows, since link params are global NLP
            // variables, not per-node ones.
            lprows = (lv.size() > size_t(i)) ? int(lv[i].size()) : 0;
            vtemps[i].resize(irows + lprows, sz);

            int start = 0;
            for (int j = 0; j < PhaseRegs.size(); j++) {
                vtemps[i].middleRows(start, vtemps2[j].rows()) = vtemps2[j];
                start += vtemps2[j].rows();
            }
            for (int k = 0; k < lprows; k++) {
                vtemps[i].row(start).setConstant(this->link_param_locs_[lv[i][k]]);
                start++;
            }
        }

        v_index_.resize(irows + lprows, cols);

        int start = 0;
        for (int i = 0; i < PTL.size(); i++) {
            v_index_.middleCols(start, vtemps[i].cols()) = vtemps[i];
            start += vtemps[i].cols();
        }

        c_index_.resize(orows, cols);
        for (int i = 0; i < cols; i++) {
            for (int j = 0; j < orows; j++) {
                c_index_(j, i) = NextCLoc;
                NextCLoc++;
            }
        }

        break;
    }
    case LinkFlags::ReadRegions: {
    }
    default: {
        int cols = std::max(PTL.size(), lv.size());
        c_index_.resize(orows, cols);

        for (int i = 0; i < cols; i++) {
            for (int j = 0; j < orows; j++) {
                c_index_(j, i) = NextCLoc;
                NextCLoc++;
            }
        }
        int irows = lv[0].size();
        for (int i = 0; i < PhaseRegs.size(); i++) {
            irows += xtv[i].size() + opv[i].size() + spv[i].size();
        }
        v_index_.resize(irows, cols);
        for (int i = 0; i < cols; i++) {
            int start = 0;
            for (int j = 0; j < PhaseRegs.size(); j++) {

                auto VinTemp = this->phases[PTL[i][j]]->indexer_.make_Vindex_Cindex(
                    PhaseRegs[j], xtv[j], opv[j], spv[j], 1)[0];
                v_index_.col(i).segment(start, VinTemp.rows()) = VinTemp;
                start += VinTemp.rows();
            }
            for (int j = 0; j < lv[i].size(); j++) {
                v_index_(start, i) = this->link_param_locs_[lv[i][j]];
                start++;
            }
        }
        break;
    }
    }

    return std::array<Eigen::MatrixXi, 2>{v_index_, c_index_};
}
