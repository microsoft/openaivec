import Std

namespace OpenAIVec.Workflow

/-- The immutable configuration under which materialized results may be reused. -/
structure Configuration where
  provider : String
  model : String
  instructions : String
  responseSchema : String
  requestOptions : String
  deriving DecidableEq

def reuseAllowed (stored requested : Configuration) : Bool :=
  decide (stored = requested)

theorem reuse_iff_same_configuration (stored requested : Configuration) :
    reuseAllowed stored requested = true ↔ stored = requested := by
  simp [reuseAllowed]

theorem changed_model_forbids_reuse (stored requested : Configuration)
    (changed : stored.model ≠ requested.model) :
    reuseAllowed stored requested = false := by
  simp only [reuseAllowed, decide_eq_false_iff_not]
  intro equal
  exact changed (congrArg Configuration.model equal)

/-- Phase and approvals reflect the Skill's decisions in one live session. -/
inductive Phase where
  | staged | pilotReady | complete
  deriving DecidableEq

inductive Action where
  | pilot | run | inspect
  deriving DecidableEq

structure Approvals where
  pilot : Bool
  full : Bool
  deriving DecidableEq

def transition (phase : Phase) (action : Action) (approval : Approvals)
    (emptyWork : Bool) : Option Phase :=
  match action with
  | .pilot =>
    if approval.pilot then some (if phase == .complete then .complete else .pilotReady) else none
  | .run =>
    if approval.full && (emptyWork || phase != .staged) then some .complete else none
  | .inspect => if phase == .complete then some .complete else none

theorem pilot_requires_approval (phase : Phase) (approval : Approvals) (empty : Bool)
    (denied : approval.pilot = false) :
    transition phase .pilot approval empty = none := by
  simp [transition, denied]

theorem full_run_requires_approval (phase : Phase) (approval : Approvals) (empty : Bool)
    (denied : approval.full = false) :
    transition phase .run approval empty = none := by
  simp [transition, denied]

theorem nonempty_run_requires_pilot (approval : Approvals) :
    transition .staged .run approval false = none := by
  simp [transition]

theorem approved_empty_run_finishes (approval : Approvals) (approved : approval.full = true) :
    transition .staged .run approval true = some .complete := by
  simp [transition, approved]

theorem final_output_requires_completion (phase : Phase) (approval : Approvals) (empty : Bool) :
    transition phase .inspect approval empty = some .complete ↔ phase = .complete := by
  cases phase <;> simp [transition]

/-- Committed IDs include NULL results, independently of whether a value is available. -/
def pending (work committed : List Nat) : List Nat :=
  work.filter fun id => !committed.contains id

theorem pending_excludes_committed (id : Nat) (work committed : List Nat) :
    id ∈ pending work committed ↔ id ∈ work ∧ id ∉ committed := by
  simp [pending]

theorem pending_after_completion_is_empty (work committed : List Nat)
    (complete : ∀ id ∈ work, id ∈ committed) :
    pending work committed = [] := by
  cases h : pending work committed with
  | nil => rfl
  | cons id tail =>
    have member : id ∈ pending work committed := by simp [h]
    obtain ⟨inWork, notCommitted⟩ := (pending_excludes_committed id work committed).mp member
    exact False.elim (notCommitted (complete id inWork))

/-- One lookup per staged row, with a functional mapping from non-NULL inputs. -/
def restore (mapping : String → Option α) (staged : List (Nat × Option String)) :
    List (Nat × Option α) :=
  staged.map fun (id, value) => (id, value.bind mapping)

theorem restore_preserves_keys_and_order (mapping : String → Option α)
    (staged : List (Nat × Option String)) :
    (restore mapping staged).map Prod.fst = staged.map Prod.fst := by
  simp [restore, List.map_map, Function.comp_def]

theorem restore_preserves_row_count (mapping : String → Option α)
    (staged : List (Nat × Option String)) :
    (restore mapping staged).length = staged.length := by
  simp [restore]

theorem null_row_has_no_result (mapping : String → Option α) (id : Nat) :
    restore mapping [(id, none)] = [(id, none)] := by rfl

inductive OutputOperation where
  | openSource | temporary | create | append | update | replace | delete | install
  deriving DecidableEq

structure Grant where
  operation : OutputOperation
  target : String
  scopeConfirmed : Bool
  deriving DecidableEq

def targetAllowed (operation : OutputOperation) (target : String) (grant : Grant) :
    Bool :=
  decide (grant.operation = operation ∧ grant.target = target) &&
    (operation != .delete || grant.scopeConfirmed)

theorem permission_only_for_same_operation_and_target
    (operation : OutputOperation) (target : String) (grant : Grant)
    (approved : targetAllowed operation target grant = true) :
    grant.operation = operation ∧ grant.target = target := by
  exact of_decide_eq_true (Bool.and_eq_true_iff.mp approved).1

theorem create_does_not_allow_replace (target : String) (confirmed : Bool) :
    targetAllowed .replace target ⟨.create, target, confirmed⟩ = false := rfl

theorem deletion_requires_scope_confirmation (target : String) (grant : Grant)
    (approved : targetAllowed .delete target grant = true) :
    grant.scopeConfirmed = true := by
  simpa using (Bool.and_eq_true_iff.mp approved).2

def installExcel (installed approved : Bool) : Bool :=
  !installed && approved

theorem excel_install_needs_consent (installed : Bool) :
    installExcel installed false = false := by simp [installExcel]

theorem installed_excel_needs_no_download (approved : Bool) :
    installExcel true approved = false := by simp [installExcel]

/-- A published release can be selected only when its tag is stable and it is not a draft. -/
def stableRelease (stableTag draft prerelease : Bool) : Bool :=
  stableTag && !draft && !prerelease

theorem stable_selection_rejects_previews (stableTag draft prerelease : Bool)
    (eligible : stableRelease stableTag draft prerelease = true) :
    stableTag = true ∧ draft = false ∧ prerelease = false := by
  simp [stableRelease] at eligible
  exact ⟨eligible.1.1, eligible.1.2, eligible.2⟩

/-- Candidate examples exclude all rows reserved for evaluation. -/
def examplePool (candidates holdout : List Nat) : List Nat :=
  candidates.filter fun id => !holdout.contains id

theorem holdout_is_excluded (candidates holdout : List Nat) (id : Nat)
    (member : id ∈ examplePool candidates holdout) : id ∉ holdout := by
  exact (pending_excludes_committed id candidates holdout).mp member |>.2

def observedRate (numer denominator : Nat) : Option (Nat × Nat) :=
  if denominator = 0 then none else some (numer, denominator)

theorem rate_is_absent_for_zero_denominator (numer : Nat) :
    observedRate numer 0 = none := rfl

structure Prompt where
  purpose : String
  cautions : List String
  examples : List (String × String)
  deriving DecidableEq

def Prompt.valid (prompt : Prompt) : Bool :=
  !prompt.purpose.isEmpty && !prompt.examples.isEmpty

/-- An absent response keeps the original prompt. An invalid revision is rejected. -/
def acceptRevision (original : Prompt) (candidate : Option Prompt) : Except Prompt Prompt :=
  match candidate with
  | none => .ok original
  | some proposed => if proposed.valid then .ok proposed else .error original

theorem accepted_prompt_has_required_content (prompt : Prompt) :
    prompt.valid = true ↔ prompt.purpose ≠ "" ∧ prompt.examples ≠ [] := by
  simp [Prompt.valid]

theorem absent_revision_keeps_original (original : Prompt) :
    acceptRevision original none = .ok original := rfl

theorem invalid_revision_retains_original (original candidate : Prompt)
    (invalid : candidate.valid = false) :
    acceptRevision original (some candidate) = .error original := by
  simp [acceptRevision, invalid]

end OpenAIVec.Workflow
