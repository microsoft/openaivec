import Lean
import OpenAIVec.Execution

open Lean Elab Command

namespace Required

/-- Check a public theorem in its defining module against an independently
written, closed statement. The returned name can be used in the audit report. -/
def checkTheorem (moduleName name : Name) (statement : Term) : CommandElabM Name := do
  let env ← getEnv
  let some info := env.find? name
    | throwError "Missing required theorem {name}"
  let .thmInfo decl := info
    | throwError "Required declaration {name} is not a theorem"
  if name.isInternal || isPrivateName name then
    throwError "Required theorem {name} must be public"
  let some index := env.getModuleIdxFor? name
    | throwError "Required theorem {name} must come from an imported module"
  unless env.allImportedModuleNames[index.toNat]! == moduleName do
    throwError "Required theorem {name} must be defined in {moduleName}"
  liftTermElabM do
    let expected ← Term.elabType statement
    Term.synthesizeSyntheticMVarsNoPostponing
    let expected ← instantiateMVars expected
    if expected.hasMVar || expected.hasFVar then
      throwError "Expected type for {name} must be closed"
    unless ← Meta.isDefEq decl.type expected do
      throwError "Unexpected type for required theorem {name}\nexpected: {expected}\nactual: {decl.type}"
  return name

open OpenAIVec.Execution

/-- Test the auditor against declarations that must not satisfy a requirement. -/
private def negativeControls : CommandElabM Unit := do
  let reject := fun (owner name : Name) (t : Term) (reason : String) => do
    let failure ← try
      discard <| checkTheorem owner name t
      pure ""
    catch e =>
      e.toMessageData.toString
    unless failure.startsWith reason do
      throwError "Unexpected audit result for {name}. Expected {reason}, got {failure}"
  let owner := `OpenAIVec.Execution
  let target := `OpenAIVec.Execution.failed_owner_releases_key
  let statement ← `(∀ token : Nat, releasedOwner (some token) token = none)
  reject owner target (← `(True)) "Unexpected type for required theorem"
  reject owner `OpenAIVec.Execution.releasedOwner (← `(Option Nat → Nat → Option Nat))
    "Required declaration"
  reject `OpenAIVec.Other target statement "Required theorem"
  reject owner `OpenAIVec.Execution.nonexistentRequirement statement "Missing required theorem"

/-- Pin the execution contracts independently of the source-to-proof inventory. -/
def check : CommandElabM (Array Name) := do
  negativeControls
  let pin := checkTheorem `OpenAIVec.Execution
  return #[
    ← pin `OpenAIVec.Execution.failed_owner_releases_key
      (← `(∀ token : Nat, releasedOwner (some token) token = none)),
    ← pin `OpenAIVec.Execution.recovery_wait_without_owned
      (← `(∀ {Key : Type} {reclaimed blocked : List Key} {key : Key},
        recoveryDecision reclaimed blocked = .wait key → reclaimed = [])),
    ← pin `OpenAIVec.Execution.stale_event_preserves_new_owner
      (← `(∀ old current : Nat, old ≠ current → releasedOwner (some current) old = some current)),
    ← pin `OpenAIVec.Execution.semaphore_bound
      (← `(∀ {limit running : Nat}, running ≤ limit → admitBatch limit running ≤ limit)),
    ← pin `OpenAIVec.Execution.persistent_boolean_and_integer_keys_differ
      (← `(∀ (flag : Bool) (number : Int), PersistentKey.boolean flag ≠ PersistentKey.integer number)),
    ← pin `OpenAIVec.Execution.restoreOrder_alignment
      (← `(∀ {Key Value : Type} (lookup : Key → Value) (inputs : List Key) (index : Nat),
        (restoreOrder lookup inputs)[index]? = inputs[index]?.map lookup)),
    ← pin `OpenAIVec.Execution.cachePairs_rejects_length_mismatch
      (← `(∀ {Key Value : Type} {keys : List Key} {results : List Value},
        keys.length ≠ results.length → cachePairs keys results = none)),
    ← pin `OpenAIVec.Execution.exact_ids_from_equal_length_and_set
      (← `(∀ {expected received : List Nat}, expected.Nodup → received.length = expected.length →
        (∀ id, id ∈ expected ↔ id ∈ received) → received.Perm expected)),
    ← pin `OpenAIVec.Execution.parsed_result_follows_request_order
      (← `(∀ {Value : Type} (ids : List Nat) (rows : Option (List (Nat × Value))) (index : Nat),
        (alignParsed ids rows)[index]? = ids[index]?.map (fun id => (rows.getD []).lookup id))),
    ← pin `OpenAIVec.Execution.pack_preserves_order
      (← `(∀ {Item : Type} (fits : List Item → Bool) (current inputs : List Item)
        {requests : List (List Item)}, pack fits current inputs = some requests →
        requests.flatten = current ++ inputs)),
    ← pin `OpenAIVec.Execution.embedding_requests_respect_limits
      (← `(∀ (limits : EmbeddingBudget) (tokens : List Nat) {requests : List (List Nat)},
        pack (embeddingFits limits) [] tokens = some requests →
        ∀ request ∈ requests, request ≠ [] ∧ request.length ≤ limits.maxInputs ∧
          (∀ count ∈ request, 0 < count ∧ count ≤ limits.maxInputTokens) ∧
          request.sum ≤ limits.maxRequestTokens)),
    ← pin `OpenAIVec.Execution.responses_respect_estimate
      (← `(∀ {Item : Type} (limits : ResponseBudget) (mayCorrect : Bool)
        (instructionTokens schemaTokens maxOutput : Nat) (envelope : List Item → Nat)
        (inputs : List Item) {requests : List (List Item)},
        pack (responseFits limits mayCorrect instructionTokens schemaTokens maxOutput envelope)
          [] inputs = some requests →
        ∀ request ∈ requests, request.length ≤ limits.maxInputs ∧
          responseCost limits mayCorrect instructionTokens schemaTokens (envelope request)
            request.length maxOutput ≤ limits.maxRequestTokens)),
    ← pin `OpenAIVec.Execution.retry_wait_strictly_before_deadline
      (← `(∀ {f : TransportFailure} {remaining : Nat} {server : Option Nat}
        {attemptsLeft maxDelay jitter delay : Nat},
        retryDecision f (some remaining) attemptsLeft maxDelay jitter server = .wait delay →
        delay < remaining)),
    ← pin `OpenAIVec.Execution.response_http_attempt_bound
      (← `(∀ {attempts : List Nat} (corrections perRequest : Nat),
        attempts.length ≤ corrections + 1 → (∀ n ∈ attempts, n ≤ perRequest) →
        attempts.sum ≤ (corrections + 1) * perRequest)),
    ← pin `OpenAIVec.Execution.file_snapshot_rejects_changed_digest
      (← `(∀ {Path Digest : Type} [DecidableEq Path] [DecidableEq Digest]
        (path : Path) (before after : Digest), before ≠ after →
        fileSnapshotMatches (path, before) (path, after) = false))
  ]

end Required

run_cmd discard Required.check
