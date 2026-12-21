import Lean

namespace OpenAIVec.FileIdentity

/-- Versions stand for content digests. File stability and hashing are external. -/
inductive Identity where
  | literal (text : String)
  | url (value : String)
  | file (path version : String)
deriving DecidableEq

def select (input : String) (remote : Bool) (initial : Option String) : Identity :=
  if remote then .url input else
    match initial with
    | none => .literal input
    | some version => .file input version

/-- Resolve a miss immediately before dispatch. Only a versioned key can read
local bytes. No result is published if the selected snapshot cannot be read. -/
def resolve (key : Identity) (observed : Option String) : Option Identity :=
  match key with
  | .literal text => some (.literal text)
  | .url value => some (.url value)
  | .file path version => observed.bind fun actual =>
      if actual = version then some (.file path actual) else none

theorem resolve_preserves_identity (key : Identity) (observed : Option String) (published : Identity)
    (success : resolve key observed = some published) : published = key := by
  cases key with
  | literal | url => simp_all [resolve]
  | file path version =>
    cases observed with
    | none => simp [resolve] at success
    | some actual =>
      by_cases same : actual = version <;> simp_all [resolve]

theorem file_requires_matching_version (path version : String) (observed : Option String) :
    resolve (.file path version) observed = some (.file path version) ↔ observed = some version := by
  cases observed with
  | none => simp [resolve]
  | some actual => by_cases same : actual = version <;> simp [resolve, same]

theorem new_file_cannot_replace_literal (input : String) (version : String) :
    resolve (select input false none) (some version) = some (.literal input) := rfl

private def outcome : Identity → String
  | .literal _ => "literal"
  | .url value => value
  | .file _ version => version

/-- Select a key, let the filesystem change while queued, then look up the
same input again. Only a successfully published matching entry can be reused. -/
private def fixture (id input : String) (initial observed final : Option String)
    (remote : Bool := false) : Lean.Json :=
  let first := resolve (select input remote initial) observed
  let next := select input remote final
  let hit := first = some next
  let second := if hit then first else resolve next final
  let calls := (if first.isSome then 1 else 0) + (if hit then 0 else 1)
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("input", Lean.toJson input), ("remote", Lean.toJson remote),
    ("initial", Lean.toJson initial), ("observed", Lean.toJson observed), ("final", Lean.toJson final),
    ("expected", Lean.toJson [first.map outcome, second.map outcome]), ("calls", Lean.toJson calls)]

def cases : Lean.Json := Lean.toJson [
  fixture "file-appears-text" "doc.txt" none (some "new") none,
  fixture "file-appears-image" "doc.png" none (some "new") none,
  fixture "file-appears-pdf" "doc.pdf" none (some "new") none,
  fixture "file-changed" "doc.txt" (some "old") (some "new") (some "new"),
  fixture "file-removed" "doc.pdf" (some "old") none (some "old"),
  fixture "file-stable" "doc.txt" (some "old") (some "old") (some "old"),
  fixture "file-url" "https://example.invalid/doc.pdf?sig=1" none none none true]

end OpenAIVec.FileIdentity
