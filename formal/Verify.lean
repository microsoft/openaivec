import Lean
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

-- Audit every model module and export verified theorem names for the documentation.
run_cmd do
  let env ← getEnv
  let modules := env.allImportedModuleNames
  let source := FilePath.mk (← getFileName)
  let dir := source.parent.getD "." / "OpenAIVec"
  for model in ← liftIO (modelModules dir `OpenAIVec) do
    unless modules.contains model do
      throwError "Import {model} into Verify.lean"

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
              ("module", toJson moduleName.toString)])
  unless theorems.size > 0 do
    throwError "No public proof declarations found"
  if let some path ← liftIO (IO.getEnv "OPENAIVEC_THEOREM_REPORT") then
    liftIO (IO.FS.writeFile path (Json.arr theorems).compress)
  for (envName, conformance) in [
      ("OPENAIVEC_TASK_CONFORMANCE", OpenAIVec.SchemaTasks.taskConformance),
      ("OPENAIVEC_EXECUTION_CONFORMANCE", OpenAIVec.Execution.conformanceJson),
      ("OPENAIVEC_INTEGRATIONS_CONFORMANCE", OpenAIVec.Integrations.conformanceJson)] do
    if let some path ← liftIO (IO.getEnv envName) then
      liftIO (IO.FS.writeFile path conformance.compress)
  logInfo m!"Audited {theorems.size} public theorems from OpenAIVec."
