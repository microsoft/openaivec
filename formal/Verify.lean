import Lean
import Required
import OpenAIVec.Rows
import OpenAIVec.Similarity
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
        ("SIMILARITY", OpenAIVec.Similarity.cases)]),
      ("OPENAIVEC_TASK_CONFORMANCE", OpenAIVec.SchemaTasks.taskConformance),
      ("OPENAIVEC_EXECUTION_CONFORMANCE", OpenAIVec.Execution.conformanceJson),
      ("OPENAIVEC_INTEGRATIONS_CONFORMANCE", OpenAIVec.Integrations.conformanceJson)] do
    if let some path ← liftIO (IO.getEnv envName) then
      liftIO (IO.FS.writeFile path conformance.compress)
  logInfo m!"Audited {theorems.size} public theorems from OpenAIVec."
