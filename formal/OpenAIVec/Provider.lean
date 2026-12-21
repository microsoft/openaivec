import OpenAIVec.Execution
import OpenAIVec.Integrations

namespace OpenAIVec.Provider

open OpenAIVec.Execution
open OpenAIVec.Integrations.Spark

inductive Setup where
  | openai | azure | entra | principal | fabric
  deriving DecidableEq

/-- Ambient means a complete identity supplied independently of Spark setup.
The transition assumes successful configuration and fresh UDF registration. -/
structure State where
  ambient : Bool
  principal : Bool
  keys : Credential → Bool
  source : ExplicitClient
  cached : Option AuthRoute
  fabricWorker : Bool

def setup (s : State) (choice : Setup) : State :=
  let keys := match choice with
    | .openai => workerOverride .openai s.keys
    | .azure => workerOverride .azureKey s.keys
    | .entra | .principal => workerOverride .azureEntra s.keys
    | .fabric => s.keys
  { s with
    keys := keys
    principal := decide (choice = .principal) || s.ambient
    source := if choice = .fabric then .fabric else .environment
    cached := none
    fabricWorker := decide (choice = .fabric) }

def select (s : State) (source : ExplicitClient) : Except AuthError AuthRoute :=
  selectAuth source (s.keys .openaiKey) (s.keys .azureUrl) (s.keys .azureKey)
    (if s.principal then .found else .unset) s.principal s.principal

def driver (s : State) : Except AuthError AuthRoute :=
  match s.cached with
  | some route => .ok route
  | none => select s s.source

def worker (s : State) : Except AuthError AuthRoute :=
  select s (if s.fabricWorker then .fabric else .environment)

def expected (choice : Setup) (ambient : Bool) : AuthRoute :=
  match choice with
  | .openai => .openAIKey
  | .azure => .azureKey
  | .entra => if ambient then .servicePrincipal else .defaultAzureCredential
  | .principal => .servicePrincipal
  | .fabric => .fabric

def cleanup (s : State) (used : Bool) : Bool :=
  shouldClose (if s.fabricWorker then .fabricPartition else .configured) used

theorem setup_routes (s : State) (choice : Setup) :
    driver (setup s choice) = .ok (expected choice s.ambient) ∧
    worker (setup s choice) = .ok (expected choice s.ambient) := by
  cases choice <;> cases h : s.ambient <;>
    simp [driver, worker, setup, expected, select, h, workerOverride, routeCredentials, selectAuth, chooseEntra]

theorem cleanup_owned (s : State) (choice : Setup) (used : Bool) :
    cleanup (setup s choice) used = true ↔ choice = .fabric ∧ used = true := by
  cases choice <;> simp [cleanup, setup, shouldClose]

private def routeName : Except AuthError AuthRoute → String
  | .ok .openAIKey => "openai"
  | .ok .azureKey => "azure"
  | .ok .defaultAzureCredential => "entra"
  | .ok .servicePrincipal => "principal"
  | .ok .fabric => "fabric"
  | .ok .customClient => "custom"
  | .error _ => "error"

private def fixture (id before : String) (choice : Setup) (ambient := false) (used := true) : Lean.Json :=
  let inherited : State := {
    ambient, principal := ambient, keys := fun _ => true, source := .client
    cached := some .customClient, fabricWorker := false }
  let initial := match before with
    | "openai" => setup inherited .openai
    | "azure" => setup inherited .azure
    | "principal" => setup inherited .principal
    | "fabric" => setup inherited .fabric
    | "local-fabric" => { inherited with source := .fabric, cached := none }
    | _ => inherited
  let prior := { initial with cached := (driver initial).toOption }
  let next := setup prior choice
  let action := match choice with
    | .openai => "openai"
    | .azure => "azure"
    | .entra => "entra"
    | .principal => "principal"
    | .fabric => "fabric"
  Lean.Json.mkObj [("id", Lean.toJson id), ("before", Lean.toJson before),
    ("setup", Lean.toJson action), ("ambient", Lean.toJson ambient),
    ("driver", Lean.toJson (routeName (driver next))), ("worker", Lean.toJson (routeName (worker next))),
    ("used", Lean.toJson used), ("close", Lean.toJson (cleanup next used))]

def cases : Lean.Json := Lean.toJson [
  fixture "custom-openai" "custom" .openai,
  fixture "custom-azure" "custom" .azure,
  fixture "local-fabric-entra" "local-fabric" .entra,
  fixture "fabric-openai" "fabric" .openai,
  fixture "openai-azure" "openai" .azure,
  fixture "azure-principal" "azure" .principal,
  fixture "principal-entra" "principal" .entra,
  fixture "principal-ambient" "principal" .entra true,
  fixture "azure-fabric" "azure" .fabric,
  fixture "fabric-unused" "openai" .fabric false false]

end OpenAIVec.Provider
