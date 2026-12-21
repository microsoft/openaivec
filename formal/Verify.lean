import Lean
import Required
import OpenAIVec.Rows
import OpenAIVec.Similarity
import OpenAIVec.TypedKeys
import OpenAIVec.FileIdentity
import OpenAIVec.SparkSchema
import OpenAIVec.Drain
import OpenAIVec.Admission
import OpenAIVec.Ownership
import OpenAIVec.Payload
import OpenAIVec.Alignment
import OpenAIVec.RetryBudget
import OpenAIVec.Uploads
import OpenAIVec.Execution
import OpenAIVec.Integrations
import OpenAIVec.SchemaTasks
import OpenAIVec.Workflow

open Lean Elab Command System

private partial def modelModules (dir : FilePath) (parent : Name) : IO (Array Name) := do
  let mut modules := #[]
  for entry in ← dir.readDir do
    if ← entry.path.isDir then
      modules := modules ++ (← modelModules entry.path (.str parent entry.fileName))
    else if entry.path.extension == some "lean" then
      if let some stem := entry.path.fileStem then
        modules := modules.push (.str parent stem)
  return modules

open OpenAIVec.Rows in
private def checkRows : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Rows
  return #[
    ← pin `OpenAIVec.Rows.isolated_read
      (← `(∀ (s : Store) (i : Nat) (frame : Frame) (steps : List Action),
        s i = none → (∀ a ∈ steps, a.owner ≠ i) →
        read (run (step s (.bind i frame)) steps) i = some frame)),
    ← pin `OpenAIVec.Rows.release_preserves_others
      (← `(∀ (s : Store) (i j : Nat), j ≠ i → read (step s (.release i)) j = read s j)),
    ← pin `OpenAIVec.Rows.encode_preserves_columns
      (← `(∀ fields : Fields, encode fields = fields))
  ]

open OpenAIVec.Similarity in
private def checkSimilarity : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Similarity
  return #[
    ← pin `OpenAIVec.Similarity.candidate_provenance
      (← `(∀ {Query Target : Type} (k : Nat) (queries : List Query)
        (targets : List Target) (score : Query → Target → Int) (id : Nat) (query : Query)
        (rows : List (Target × Int)) (target : Target) (value : Int),
        (id, query, rows) ∈ rank k queries targets score → (target, value) ∈ rows →
        query ∈ queries ∧ target ∈ targets ∧ value = score query target))
  ]

open OpenAIVec.TypedKeys in
private def checkTypedKeys : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.TypedKeys
  return #[
    ← pin `OpenAIVec.TypedKeys.work_membership
      (← `(∀ {Key Identity : Type} [DecidableEq Identity] (encode : Key → Identity),
        Function.Injective encode → ∀ (blocked inputs : List Key) (key : Key),
        encode key ∈ plan encode blocked inputs ↔ key ∈ inputs ∧ key ∉ blocked)),
    ← pin `OpenAIVec.TypedKeys.restore_alignment
      (← `(∀ {Key Identity Value : Type} (encode : Key → Identity) (lookup : Identity → Value)
        (inputs : List Key) (index : Nat),
        (restore encode lookup inputs)[index]? = inputs[index]?.map (fun key => lookup (encode key))))
  ]

open OpenAIVec.FileIdentity in
private def checkFileIdentity : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.FileIdentity
  return #[
    ← pin `OpenAIVec.FileIdentity.resolve_preserves_identity
      (← `(∀ (key : Identity) (observed : Option String) (published : Identity),
        resolve key observed = some published → published = key)),
    ← pin `OpenAIVec.FileIdentity.file_requires_matching_version
      (← `(∀ (path version : String) (observed : Option String),
        resolve (.file path version) observed = some (.file path version) ↔ observed = some version))
  ]

open OpenAIVec.SparkSchema in
private def checkSparkSchema : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.SparkSchema
  return #[
    ← pin `OpenAIVec.SparkSchema.acceptance_preserved
      (← `(∀ input : Sentiment, workerAccepts input = true ↔ valid input)),
    ← pin `OpenAIVec.SparkSchema.columns_preserved
      (← `(∀ (codes : List String) (output : Option (String → String)),
        (render codes output).map Prod.fst = codes.map OpenAIVec.SchemaTasks.pythonTranslationAttribute))
  ]

open OpenAIVec.Drain in
private def checkDrain : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Drain
  return #[
    ← pin `OpenAIVec.Drain.leave_preserves_tasks
      (← `(∀ (limit : Nat) (s : Pool), (step limit s .leave).calls.sum = s.calls.sum)),
    ← pin `OpenAIVec.Drain.active_preserves_keys
      (← `(∀ (limit : Nat) (s : Pool),
        (step limit s .leave).calls ≠ [] → (step limit s .leave).keys = s.keys)),
    ← pin `OpenAIVec.Drain.quiescent_bound
      (← `(∀ (limit : Nat) (trace : List Action), (run limit trace).calls = [] →
        (run limit trace).calls.sum = 0 ∧ (run limit trace).keys.length ≤ limit))
  ]

open OpenAIVec.Admission in
private def checkAdmission : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Admission
  return #[
    ← pin `OpenAIVec.Admission.reachable_bound
      (← `(∀ (limit : Nat) (events : List Event), (run limit events).total ≤ limit)),
    ← pin `OpenAIVec.Admission.release_frees_slot
      (← `(∀ (limit : Nat) (s : OpenAIVec.Admission.State) (kind : Kind) (outcome : Outcome),
        0 < s.count kind → (step limit s (.release kind outcome)).total + 1 = s.total))
  ]

open OpenAIVec.Ownership in
private def checkOwnership : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Ownership
  return #[
    ← pin `OpenAIVec.Ownership.reachable_safe
      (← `(∀ trace : List Action, Safe (run trace))),
    ← pin `OpenAIVec.Ownership.rescue_after_failure
      (← `(∀ (s : Slot) (token : Nat) (result : Outcome), s.owners = [token] → result ≠ .success →
        token ∈ (step s (.finish token result)).notified ∧
        (step (step s (.finish token result)) .acquire).owners = [s.next])),
    ← pin `OpenAIVec.Ownership.stale_preserves_slot
      (← `(∀ (s : Slot) (token : Nat) (result : Outcome),
        token ∉ s.owners → step s (.finish token result) = s))
  ]

open OpenAIVec.Payload in
private def checkPayload : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Payload
  return #[
    ← pin `OpenAIVec.Payload.protected_preserved
      (← `(∀ (endpoint : Endpoint) (planned extra effective : Body), merge endpoint planned extra = some effective →
        ∀ key : String, key ∈ protectedFields endpoint → effective key = planned key)),
    ← pin `OpenAIVec.Payload.extension_preserved
      (← `(∀ (endpoint : Endpoint) (planned extra effective : Body), merge endpoint planned extra = some effective →
        ∀ key value : String, extra key = some value → effective key = some value))
  ]

open OpenAIVec.Alignment in
private def checkAlignment : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Alignment
  return #[
    ← pin `OpenAIVec.Alignment.key_and_value_at
      (← `(∀ (r : Request) (i : Nat),
        (align r)[i]? = r.sent[i]?.map (fun p => (p.1, (r.parsed.getD []).lookup p.2)))),
    ← pin `OpenAIVec.Alignment.rejected_chunk_preserves_earlier
      (← `(∀ (old : Entries) (requests : List Request) (r : Request), r ∈ requests → accepts r = false →
        commit old requests = old)),
    ← pin `OpenAIVec.Alignment.accepted_keys
      (← `(∀ (old : Entries) (requests : List Request), requests.all accepts = true →
        (commit old requests).map Prod.fst = old.map Prod.fst ++ (requests.flatMap Request.sent).map Prod.fst))
  ]

open OpenAIVec.RetryBudget in
private def checkRetryBudget : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.RetryBudget
  return #[
    ← pin `OpenAIVec.RetryBudget.attempt_bound
      (← `(∀ (p : Policy) (trace : List Event),
        (run p trace).attempts ≤ p.maxAttempts * (p.maxValidationRetries + 1))),
    ← pin `OpenAIVec.RetryBudget.starts_before_deadline
      (← `(∀ (p : Policy) (trace : List Event) (deadline : Nat), p.deadline = some deadline →
        ∀ t ∈ (run p trace).starts, t < deadline)),
    ← pin `OpenAIVec.RetryBudget.terminal_stops
      (← `(∀ (p : Policy) (s : Budget) (e : Event), s.result ≠ none → step p s e = s)),
    ← pin `OpenAIVec.RetryBudget.elapsed_accounting
      (← `(∀ (p : Policy) (s : Budget) (e : Event), (step p s e).elapsed =
        s.elapsed + (if s.attempts < (step p s e).attempts then e.duration else 0) +
        ((step p s e).waits.sum - s.waits.sum)))
  ]

open OpenAIVec.Uploads in
private def checkUploads : CommandElabM (Array Name) := do
  let pin := Required.checkTheorem `OpenAIVec.Uploads
  return #[
    ← pin `OpenAIVec.Uploads.issued_file_gets_one_delete
      (← `(∀ (fileId : String) (result : Prediction) (failed : Bool),
        (run (some fileId) result failed).deletes = [fileId])),
    ← pin `OpenAIVec.Uploads.cleanup_failure_is_terminal
      (← `(∀ (fileId : String) (result : Prediction), (run (some fileId) result true).outcome = .deleteFailed ∧
        splittable (run (some fileId) result true).outcome = false)),
    ← pin `OpenAIVec.Uploads.only_prediction_size_may_split
      (← `(∀ (issued : Option String) (result : Prediction) (failed : Bool),
        splittable (run issued result failed).outcome = true ↔
        issued.isSome = true ∧ result = .sizeError ∧ failed = false))
  ]

-- Audit every model module and export verified theorem names for the documentation.
run_cmd do
  let env ← getEnv
  let modules := env.allImportedModuleNames
  let source := FilePath.mk (← getFileName)
  let dir := source.parent.getD "." / "OpenAIVec"
  for model in ← liftIO (modelModules dir `OpenAIVec) do
    unless modules.contains model do
      throwError "Import {model} into Verify.lean"

  let mut required ← Required.check
  required := required ++ (← checkRows)
  required := required ++ (← checkSimilarity)
  required := required ++ (← checkTypedKeys)
  required := required ++ (← checkFileIdentity)
  required := required ++ (← checkSparkSchema)
  required := required ++ (← checkDrain)
  required := required ++ (← checkAdmission)
  required := required ++ (← checkOwnership)
  required := required ++ (← checkPayload)
  required := required ++ (← checkAlignment)
  required := required ++ (← checkRetryBudget)
  required := required ++ (← checkUploads)
  let allowed := #[`propext, `Classical.choice, `Quot.sound]
  let mut theorems : Array Json := #[]
  for (name, info) in env.constants.toList do
    if let some index := env.getModuleIdxFor? name then
      let moduleName := modules[index.toNat]!
      if Name.isPrefixOf `OpenAIVec moduleName then
        if let .axiomInfo _ := info then
          throwError "Unexpected axiom: {name}"
        if let .thmInfo _ := info then
          for dependency in ← Lean.collectAxioms name do
            unless allowed.contains dependency do
              throwError "Theorem {name} depends on unexpected axiom {dependency}"
          if !name.isInternal && !isPrivateName name then
            theorems := theorems.push (Json.mkObj [
              ("theorem", toJson name.toString),
              ("required", toJson (required.contains name)),
              ("module", toJson moduleName.toString)])
  unless theorems.size > 0 do
    throwError "No public proof declarations found"
  if let some path ← liftIO (IO.getEnv "OPENAIVEC_THEOREM_REPORT") then
    liftIO (IO.FS.writeFile path (Json.arr theorems).compress)
  for (envName, conformance) in [
      ("OPENAIVEC_CONTRACT_CASES", Json.mkObj [
        ("ROWS", OpenAIVec.Rows.cases),
        ("SIMILARITY", OpenAIVec.Similarity.cases),
        ("KEYS", OpenAIVec.TypedKeys.cases),
        ("FILE", OpenAIVec.FileIdentity.cases),
        ("SPARK", OpenAIVec.SparkSchema.cases),
        ("DRAIN", OpenAIVec.Drain.cases),
        ("ASYNC", OpenAIVec.Admission.cases),
        ("OWNERS", OpenAIVec.Ownership.cases),
        ("PLAN", OpenAIVec.Payload.cases),
        ("ALIGN", OpenAIVec.Alignment.cases),
        ("RETRY", OpenAIVec.RetryBudget.cases),
        ("UPLOADS", OpenAIVec.Uploads.cases)]),
      ("OPENAIVEC_TASK_CONFORMANCE", OpenAIVec.SchemaTasks.taskConformance),
      ("OPENAIVEC_EXECUTION_CONFORMANCE", OpenAIVec.Execution.conformanceJson),
      ("OPENAIVEC_INTEGRATIONS_CONFORMANCE", OpenAIVec.Integrations.conformanceJson)] do
    if let some path ← liftIO (IO.getEnv envName) then
      liftIO (IO.FS.writeFile path conformance.compress)
  logInfo m!"Audited {theorems.size} public theorems from OpenAIVec."
