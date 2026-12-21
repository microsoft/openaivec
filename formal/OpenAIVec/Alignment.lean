import OpenAIVec.Execution

namespace OpenAIVec.Alignment

/-- ID scope is a provider request. Each request carries its own binding from
the actual keys to the IDs sent on the wire. Embeddings use local offsets. -/
structure Request where
  sent : List (String × Nat)
  parsed : Option (List (Nat × String))

abbrev Entries := List (String × Option String)

def accepts (r : Request) : Bool :=
  match r.parsed with
  | none => true
  | some rows => decide ((rows.map Prod.fst).Perm (r.sent.map Prod.snd))

def align (r : Request) : Entries :=
  r.sent.map fun pair => (pair.1, (r.parsed.getD []).lookup pair.2)

/-- Only publish after all provider requests in a mapper invocation have
succeeded. The earlier cache entries are disjoint from the missing keys. -/
def commit (earlier : Entries) (requests : List Request) : Entries :=
  if requests.all accepts then earlier ++ requests.flatMap align else earlier

theorem key_and_value_at (r : Request) (i : Nat) :
    (align r)[i]? = r.sent[i]?.map (fun p => (p.1, (r.parsed.getD []).lookup p.2)) := by
  simp [align]

theorem rejected_chunk_preserves_earlier (old : Entries) (requests : List Request)
    (r : Request) (member : r ∈ requests) (bad : accepts r = false) :
    commit old requests = old := by
  have h : requests.all accepts ≠ true := by
    intro all
    exact Bool.false_ne_true (bad.symm.trans (List.all_eq_true.mp all r member))
  simp [commit, h]

theorem accepted_keys (old : Entries) (requests : List Request)
    (ok : requests.all accepts = true) :
    (commit old requests).map Prod.fst =
      old.map Prod.fst ++ (requests.flatMap Request.sent).map Prod.fst := by
  have projection : (requests.flatMap align).map Prod.fst =
      (requests.flatMap Request.sent).map Prod.fst := by
    clear ok
    induction requests with
    | nil => rfl
    | cons r rest ih =>
      have e : (align r).map Prod.fst = r.sent.map Prod.fst := by simp [align, Function.comp_def]
      simp only [List.flatMap_cons, List.map_append, e, ih]
  simp [commit, ok, projection]

theorem no_output_is_cached (sent : List (String × Nat)) :
    commit [] [⟨sent, none⟩] = sent.map (fun p => (p.1, none)) := by
  simp [commit, accepts, align]

private def fixture (id : String) (reply : Option (List (Nat × String))) : Lean.Json :=
  let old : Entries := [("a", some "1"), ("b", some "2"), ("c", some "3"), ("d", some "4")]
  let left : Request := ⟨[("e",0),("f",1)], some [(1,"6"), (0,"5")]⟩
  let right : Request := ⟨[("g",2),("h",3)], reply⟩
  let committed := commit old [left, right]
  let inputs := ["a","b","a","c","d","e","f","g","h","g","a"]
  Lean.Json.mkObj [
    ("id", Lean.toJson id), ("inputs", Lean.toJson inputs), ("reply", Lean.toJson reply),
    ("ok", Lean.toJson (accepts right)), ("cached", Lean.toJson committed),
    ("output", Lean.toJson (inputs.map (fun key => (committed.lookup key).join)))]

def cases : Lean.Json := Lean.toJson [
  fixture "align-permuted" (some [(3,"8"),(2,"7")]), fixture "align-absent" none,
  fixture "align-duplicate" (some [(3,"8"),(3,"8")]),
  fixture "align-missing" (some [(2,"7")]), fixture "align-unknown" (some [(2,"7"),(4,"9")])]

end OpenAIVec.Alignment
